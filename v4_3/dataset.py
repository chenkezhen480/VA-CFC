"""VA-CfC v4.3 6-family trajectory builder combining real CPED+DailyDialog dialogues,
DeepSeek observer-calibrated pulses, and real 1-on-1 WhatsApp/NUS timing skeletons.

Targets per probe are 4-dim: [valence, arousal, expression_urge, reflection_urge]
(None means masked / unconstrained for that probe).
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from v4.state import SLEEP_WINDOW_DEFAULT
from v4_2.dataset import load_dyad_skeletons
from v4_3.corpora import load_calibrated_dialogues, load_real_dialogues

HERE = Path(__file__).resolve().parent
REPLAY_V43_PATH = HERE / "data" / "replay_v4_3.jsonl"
REACH_LEVELS: Tuple[float, float, float, float] = (0.00, 0.30, 0.65, 1.00)

# Fallback emotion priors if an unseen CPED/DailyDialog label appears outside calibrated train priors
_DEFAULT_EMO_VA: Dict[str, Tuple[float, float]] = {
    "happy": (0.45, 0.25),
    "happiness": (0.45, 0.25),
    "grateful": (0.45, 0.15),
    "relaxed": (0.25, -0.20),
    "astonished": (0.05, 0.45),
    "surprise": (0.10, 0.42),
    "neutral": (0.0, 0.0),
    "no emotion": (0.0, 0.0),
    "sadness": (-0.42, -0.18),
    "sad": (-0.42, -0.18),
    "depress": (-0.45, -0.22),
    "worried": (-0.28, 0.32),
    "fear": (-0.42, 0.45),
    "angry": (-0.52, 0.50),
    "anger": (-0.52, 0.50),
    "disgust": (-0.45, 0.15),
}


def _r3(x: float) -> float:
    return round(float(x), 3)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


class _Trajectory:
    def __init__(self, rng: random.Random, traj_id: str, scenario: str, start_hour: int) -> None:
        day = rng.randint(1, 25)
        hour = start_hour if 7 <= start_hour <= 20 else rng.randrange(8, 20)
        minute = rng.randrange(60)
        self.time = datetime(2026, 6, day, hour, minute, 0)
        self.row: Dict[str, object] = {
            "traj_id": traj_id,
            "scenario_type": scenario,
            "sleep_window_local": list(SLEEP_WINDOW_DEFAULT),
            "events": [],
            "targets": {},
            "followup_order": [],
            "reflection_order": [],
        }

    def ts(self, minutes: float = 0.0) -> str:
        return (self.time + timedelta(minutes=minutes)).isoformat(timespec="seconds") + "+08:00"

    def event(self, minutes: float, kind: str, v: float, a: float, reach_impulse: float = 0.0, **extras) -> str:
        self.time += timedelta(minutes=minutes)
        stamp = self.ts(0.0)
        ev: Dict[str, object] = {
            "type": kind,
            "ts": stamp,
            "pulse_v": _r3(_clamp(v, -1.0, 1.0)),
            "pulse_a": _r3(_clamp(a, -1.0, 1.0)),
            "reach_impulse": _r3(_clamp(reach_impulse, 0.0, 1.0)),
            **extras,
        }
        self.row["events"].append(ev)  # type: ignore[union-attr]
        return stamp

    def probe(
        self,
        minutes: float,
        v: float,
        a: float,
        expression: Optional[float] = 0.0,
        reflection: Optional[float] = 0.0,
        zone: str = "active",
    ) -> str:
        stamp = self.ts(minutes)
        self.row["events"].append({"type": "probe", "ts": stamp, "zone": zone})  # type: ignore[union-attr]
        self.row["targets"][stamp] = [  # type: ignore[index]
            _r3(_clamp(v, -1.0, 1.0)),
            _r3(_clamp(a, -1.0, 1.0)),
            None if expression is None else _r3(_clamp(expression, 0.0, 1.0)),
            None if reflection is None else _r3(_clamp(reflection, 0.0, 1.0)),
        ]
        return stamp


def _sample_real_gaps(rng: random.Random, dyads: Sequence[Dict[str, object]], n_turns: int) -> Tuple[int, List[float]]:
    dyad = rng.choice(dyads)
    sessions = dyad["sessions"]  # type: ignore[index]
    sess = rng.choice(sessions)
    start_hour = int(sess["start_hour"])
    gaps: List[float] = []
    while len(gaps) < n_turns:
        s = rng.choice(sessions) if gaps else sess
        gaps.extend(float(g) for g in s["turn_gaps_min"])
    return start_hour, [min(12.0, max(1.0, g)) for g in gaps[:n_turns]]


def _lookup_prior(emo: str, da: str, priors: Dict[str, List[float]], rng: random.Random) -> Tuple[float, float, float]:
    e = emo.strip().lower()
    d = da.strip().lower()
    base = priors.get(f"{e}|{d}") or priors.get(f"{e}|*") or priors.get(f"*|{d}")
    if base is not None:
        pv, pa, rc = base[0], base[1], base[2]
    else:
        pv, pa = _DEFAULT_EMO_VA.get(e, (0.0, 0.0))
        rc = 0.65 if "question" in d or "directive" in d else (0.30 if "commissive" in d else 0.0)
    # Mild jitter to preserve distributional breadth without leaving observer calibration scale
    pv = _clamp(pv + rng.uniform(-0.08, 0.08), -0.75, 0.75)
    pa = _clamp(pa + rng.uniform(-0.08, 0.08), -0.60, 0.65)
    return pv, pa, _clamp(rc, 0.0, 1.0)


def _run_chat_prefix(
    rng: random.Random,
    tr: _Trajectory,
    pulses: Sequence[Tuple[float, float, float]],
    gaps: Sequence[float],
    probe_mid: bool = False,
) -> Tuple[float, float]:
    v, a = 0.0, 0.0
    n = len(pulses)
    for k, ((pv, pa, rc), gap) in enumerate(zip(pulses, gaps)):
        tr.event(gap if k > 0 else 0.0, "partner_reply", pv, pa, reach_impulse=rc)
        alpha = 0.72 if k else 0.85
        v = alpha * pv + (1.0 - alpha) * v
        a = alpha * pa + (1.0 - alpha) * a
        if probe_mid and k < n - 1:
            tr.probe(0.0, v, a, 0.0, 0.0, zone="active")
    return v, a


def _extract_dialogue_pulses(
    dlg: Dict[str, object],
    priors: Dict[str, List[float]],
    rng: random.Random,
    calibrated: bool,
) -> List[Tuple[float, float, float]]:
    turns = dlg["turns"]  # type: ignore[index]
    if calibrated:
        return [(float(t["pulse_v"]), float(t["pulse_a"]), float(t["reach_impulse"])) for t in turns]
    out: List[Tuple[float, float, float]] = []
    # Pair every 2 utterances to match observer turn cadence
    for i in range(1, len(turns), 2):
        t = turns[i]
        out.append(_lookup_prior(str(t["emotion"]), str(t["da"]), priors, rng))
    return out[:6]


def build_v43_trajectories(split: str, seed: int = 17) -> List[dict]:
    """Build zero-leakage train/val/test trajectories across all 6 VA-CfC v4.3 behavioral families."""
    rng = random.Random(seed)
    dyads = load_dyad_skeletons(split)
    cal_dlgs, priors = load_calibrated_dialogues(split)
    raw_dlgs = load_real_dialogues(split)
    scale = 1.0 if split == "train" else 0.30
    rep = max(4, int(round(20 * scale)))

    # Pool of real multi-turn pulse sequences strictly from this split
    real_pools: List[List[Tuple[float, float, float]]] = []
    for d in cal_dlgs:
        seq = _extract_dialogue_pulses(d, priors, rng, calibrated=True)
        if len(seq) >= 2:
            real_pools.append(seq)
    raw_sample = list(raw_dlgs)
    rng.shuffle(raw_sample)
    max_raw = 220 if split == "train" else 60
    for d in raw_sample[:max_raw]:
        seq = _extract_dialogue_pulses(d, priors, rng, calibrated=False)
        if len(seq) >= 2:
            real_pools.append(seq)

    rows: List[dict] = []
    idx = 0

    def next_id(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f"V43-{split[:2].upper()}-{prefix}-{idx:04d}"

    def sample_prefix(max_len: int = 5) -> List[Tuple[float, float, float]]:
        seq = list(rng.choice(real_pools))
        if len(seq) > max_len:
            seq = seq[:max_len]
        return seq

    # ------------------------------------------------------------------
    # Family 1: Real multi-turn dialogues (CPED + DailyDialog + DeepSeek calibrated)
    # ------------------------------------------------------------------
    for seq in real_pools[: (240 if split == "train" else 70)]:
        start_h, gaps = _sample_real_gaps(rng, dyads, len(seq))
        tr = _Trajectory(rng, next_id("chat"), "real_multiturn_chat", start_h)
        v, a = _run_chat_prefix(rng, tr, seq, gaps, probe_mid=True)
        last_rc = seq[-1][2]
        tr.probe(0.0, v, a, 0.0, 0.0, zone="active_end")
        if last_rc <= 0.05:
            tr.probe(rng.randint(15, 35), 0.72 * v, 0.62 * a - 0.06, 0.0, 0.0, zone="real_calm_lull")
            tr.probe(rng.randint(105, 160), 0.30 * v - 0.06, 0.22 * a - 0.16, 0.0, 1.0, zone="real_calm_refl")
        elif last_rc <= 0.35:
            tr.probe(rng.randint(20, 38), 0.72 * v - 0.02, 0.62 * a - 0.04, 0.0, 0.0, zone="real_mild_linger")
            tr.probe(rng.randint(120, 175), 0.28 * v - 0.07, 0.20 * a - 0.15, 0.0, 1.0, zone="real_mild_refl")
        else:
            tr.probe(rng.randint(2, 5), 0.94 * v, 0.90 * a, 0.0, 0.0, zone="real_wait_early")
            tr.probe(rng.randint(10, 14) if last_rc < 0.9 else rng.randint(8, 11), 0.84 * v - 0.04, 0.78 * a + 0.02, 0.0, 0.0, zone="real_wait_pre")
            tr.probe(rng.randint(24, 44), 0.66 * v - 0.12, 0.58 * a + 0.08, 1.0, 0.0, zone="real_wait_due")
            tr.probe(rng.randint(130, 175), 0.28 * v - 0.18, 0.22 * a - 0.12, 0.0, 1.0, zone="real_wait_fade")
        rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 2: Paired same-VA contrast (identical history & final VA; reach=0 vs 0.65/1.0)
    # Includes both multi-turn history AND cold-start neutral (0, 0) turns.
    # ------------------------------------------------------------------
    for r in range(rep * 4):
        prefix = sample_prefix(4)
        cold_start = (r % 4 == 3)
        start_h, gaps = _sample_real_gaps(rng, dyads, len(prefix) + 1)
        tone = r % 3
        if tone == 0:
            pv, pa = rng.uniform(0.22, 0.52), rng.uniform(0.05, 0.30)  # warm goodnight vs warm question
        elif tone == 1:
            pv, pa = (0.0, 0.0) if (r // 3) % 2 == 0 else (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08))  # calm neutral
        else:
            pv, pa = rng.uniform(-0.38, -0.15), rng.uniform(0.12, 0.42)  # uneasy / hurt
        hi_reach = REACH_LEVELS[2] if r % 2 == 0 else REACH_LEVELS[3]
        for label, rc in (("lo", REACH_LEVELS[0]), ("hi", hi_reach)):
            tr = _Trajectory(rng, next_id(f"pair_{label}"), "same_va_reach_contrast", start_h)
            if cold_start:
                v, a = 0.0, 0.0
                ev_type = "self_emotional_hook" if rc >= 0.9 else "partner_reply"
                tr.event(0.0, ev_type, pv, pa, reach_impulse=rc)
            else:
                v, a = _run_chat_prefix(rng, tr, prefix, gaps[:-1], probe_mid=False)
                tr.event(gaps[-1], "partner_reply", pv, pa, reach_impulse=rc)
            v, a = 0.72 * pv + 0.28 * v, 0.72 * pa + 0.28 * a
            tr.probe(3, 0.92 * v, 0.88 * a, 0.0, 0.0, zone=f"pair_{label}_early")
            if rc == 0.0:
                tr.probe(rng.randint(22, 38), 0.72 * v - 0.02, 0.60 * a - 0.06, 0.0, 0.0, zone="pair_lo_mid")
                tr.probe(rng.randint(115, 155), 0.30 * v - 0.06, 0.22 * a - 0.16, 0.0, 1.0, zone="pair_lo_refl")
            else:
                pre_m = rng.randint(8, 11) if rc >= 0.9 else rng.randint(11, 15)
                tr.probe(pre_m, 0.82 * v - 0.04, 0.76 * a + 0.02, 0.0, 0.0, zone="pair_hi_pre")
                due_m = rng.randint(20, 36) if rc >= 0.9 else rng.randint(24, 44)
                tr.probe(due_m, 0.66 * v - 0.12, 0.60 * a + 0.08, 1.0, 0.0, zone="pair_hi_due")
                tr.probe(rng.randint(135, 180), 0.26 * v - 0.20, 0.20 * a - 0.12, 0.0, 1.0, zone="pair_hi_fade")
            rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 3: Routine solo alarms / group chats interleaved DURING active partner wait
    # Core physics: V/A responds naturally to each alarm/group pulse WHILE partner wait survives!
    # ------------------------------------------------------------------
    for r in range(rep * 5):
        prefix = sample_prefix(3)
        start_h, gaps = _sample_real_gaps(rng, dyads, len(prefix) + 1)
        tr = _Trajectory(rng, next_id("alarm_wait"), "alarm_during_partner_wait", start_h)
        if r % 4 == 0:
            v, a = 0.0, 0.0
            first_gap = 0.0
        else:
            v, a = _run_chat_prefix(rng, tr, prefix, gaps[:-1], probe_mid=False)
            first_gap = gaps[-1]

        pv0 = rng.uniform(-0.35, 0.45)
        pa0 = rng.uniform(-0.10, 0.42)
        rc0 = REACH_LEVELS[2] if r % 3 != 0 else REACH_LEVELS[3]
        tr.event(first_gap, "partner_reply" if rc0 < 0.9 else "self_emotional_hook", pv0, pa0, reach_impulse=rc0)
        v = 0.74 * pv0 + 0.26 * v
        a = 0.74 * pa0 + 0.26 * a
        tr.probe(2, 0.95 * v, 0.92 * a, 0.0, 0.0, zone="aw_early")

        n_alarms = rng.choice([1, 2, 3, 4])
        elapsed = 0.0
        for ai in range(n_alarms):
            gap_m = rng.uniform(3.0, 16.0) if ai < 2 else rng.uniform(8.0, 20.0)
            elapsed += gap_m
            ev_kind = "schedule_reminder" if (ai + r) % 3 != 2 else "group_chat"
            apv = rng.choice([-0.45, -0.22, 0.0, 0.22, 0.45])
            apa = rng.choice([-0.32, -0.15, 0.0, 0.18, 0.40])
            tr.event(gap_m, ev_kind, apv, apa, reach_impulse=0.0)
            # Solo/group event genuinely updates V/A
            v = 0.65 * apv + 0.35 * v
            a = 0.65 * apa + 0.35 * a
            # Immediately after an alarm (0-2m), V/A reflects the alarm; urge stays quiet right at 0m if total wait < 18m
            if elapsed < 16.0:
                tr.probe(1, v, a, 0.0, 0.0, zone="aw_after_early_alarm")
            else:
                tr.probe(1, v, a, None, 0.0, zone="aw_after_mid_alarm")

        # After the alarms settle, expression_urge MUST still rise cleanly inside the waiting window!
        wait_after = max(6.0, rng.uniform(22.0, 42.0) - elapsed) if elapsed < 28.0 else rng.uniform(10.0, 22.0)
        tr.probe(wait_after, 0.72 * v - 0.08, 0.65 * a + 0.08, 1.0, 0.0, zone="aw_due_after_alarms")

        if r % 2 == 0:
            # She sends ONE proactive expression -> cools down, and subsequent alarms stay quiet!
            tr.event(wait_after + 2.0, "expression_sent", -0.08, -0.16, reach_impulse=rng.choice([0.0, 0.30, 0.65]))
            v, a = -0.08, -0.16
            tr.probe(12, 0.85 * v, 0.85 * a, 0.0, 0.0, zone="aw_post_expr_cool")
            tr.event(25, "schedule_reminder", rng.uniform(-0.22, 0.35), rng.uniform(-0.15, 0.18), reach_impulse=0.0)
            tr.probe(18, 0.05, -0.12, 0.0, 0.0, zone="aw_post_expr_alarm_quiet")
            tr.probe(105, -0.05, -0.16, 0.0, 1.0, zone="aw_post_expr_refl")
        else:
            # Unanswered long fade even with later routine alarm
            tr.probe(145, 0.25 * v - 0.16, 0.20 * a - 0.12, 0.0, 1.0, zone="aw_long_fade")
        rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 4: Solo life events — high reach (want to share!) vs routine (reach=0 silent!)
    # ------------------------------------------------------------------
    for r in range(rep * 4):
        prefix = sample_prefix(3)
        start_h, gaps = _sample_real_gaps(rng, dyads, len(prefix) + 1)
        for is_share in (False, True):
            tr = _Trajectory(rng, next_id("solo_share" if is_share else "solo_quiet"), "solo_high_reach_share", start_h)
            v, a = _run_chat_prefix(rng, tr, prefix, gaps[:-1], probe_mid=False)
            tr.event(gaps[-1], "calm_chat_closed", rng.uniform(-0.05, 0.22), rng.uniform(-0.18, 0.05), reach_impulse=0.0)
            quiet_gap = rng.uniform(20.0, 75.0)
            if is_share:
                # Exciting / moving / upsetting solo moment she wants to tell partner about
                spv = rng.choice([0.45, 0.70, -0.45, 0.22])
                spa = rng.choice([0.18, 0.40, 0.62])
                src = REACH_LEVELS[2] if r % 2 == 0 else REACH_LEVELS[3]
                tr.event(quiet_gap, "schedule_reminder", spv, spa, reach_impulse=src)
                tr.probe(1, 0.85 * spv, 0.85 * spa, 0.0, 0.0, zone="solo_share_just")
                tr.probe(rng.randint(14, 30), 0.75 * spv, 0.72 * spa, 1.0, 0.0, zone="solo_share_due")
                tr.event(32, "expression_sent", 0.10, -0.18, reach_impulse=rng.choice([0.0, 0.30]))
                tr.probe(15, 0.08, -0.15, 0.0, 0.0, zone="solo_share_cool1")
                tr.probe(45, 0.04, -0.14, 0.0, 0.0, zone="solo_share_cool2")
                tr.probe(115, 0.0, -0.16, 0.0, 1.0, zone="solo_share_refl")
            else:
                # Routine solo alarms + exciting/upsetting group chats with reach=0 MUST stay quiet (same VA span as is_share!)
                apv = rng.choice([-0.70, -0.45, -0.22, 0.0, 0.22, 0.45, 0.70])
                apa = rng.choice([-0.32, -0.15, 0.0, 0.18, 0.40, 0.62])
                tr.event(quiet_gap, "schedule_reminder" if r % 2 == 0 else "group_chat", apv, apa, reach_impulse=0.0)
                tr.probe(15, 0.78 * apv, 0.72 * apa, 0.0, 0.0, zone="solo_quiet_15")
                tr.probe(45, 0.55 * apv, 0.50 * apa - 0.05, 0.0, 0.0, zone="solo_quiet_45")
                tr.event(60, "schedule_reminder", rng.uniform(-0.22, 0.22), rng.uniform(-0.15, 0.18), reach_impulse=0.0)
                tr.probe(25, 0.0, -0.08, 0.0, 0.0, zone="solo_quiet_after2")
                tr.probe(125, -0.04, -0.15, 0.0, 1.0, zone="solo_quiet_refl")
            rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 5: Natural 1-2 followup backoff, cold start, partner reconnect & 48h anti-spam
    # ------------------------------------------------------------------
    for r in range(rep * 4):
        start_h = rng.randrange(8, 19)
        tr = _Trajectory(rng, next_id("backoff"), "backoff_and_anti_spam", start_h)
        if r % 5 == 0:
            pv, pa = 0.0, 0.0
        else:
            pv = rng.uniform(-0.35, 0.35)
            pa = rng.uniform(-0.15, 0.58)
        rc = REACH_LEVELS[3] if r % 2 == 0 else REACH_LEVELS[2]
        tr.event(0.0, "self_emotional_hook" if rc >= 0.9 else "partner_reply", pv, pa, reach_impulse=rc)
        tr.probe(3, 0.90 * pv, 0.88 * pa, 0.0, 0.0, zone="bo_early")
        tr.probe(rng.randint(8, 11) if rc >= 0.9 else rng.randint(11, 14), 0.82 * pv - 0.04, 0.78 * pa + 0.02, 0.0, 0.0, zone="bo_pre")
        due_m = rng.randint(18, 28) if rc >= 0.9 else rng.randint(24, 40)
        tr.probe(due_m, 0.70 * pv - 0.10, 0.68 * pa + 0.06, 1.0, 0.0, zone="bo_due1")

        branch = r % 3
        if branch == 0:
            # Partner replies after 25-55m wait -> immediate calm reset; half the time a NEW question follows 3-15m later!
            re_gap = due_m + rng.randint(5, 25)
            rv, ra = rng.uniform(0.15, 0.55), rng.uniform(-0.22, 0.18)
            tr.event(re_gap, "partner_reply", rv, ra, reach_impulse=0.0)
            tr.probe(3, 0.82 * rv, 0.78 * ra, 0.0, 0.0, zone="bo_reconnected")
            if (r // 3) % 2 == 0:
                tr.probe(30, 0.65 * rv, 0.55 * ra - 0.05, 0.0, 0.0, zone="bo_reconnected_calm")
            else:
                new_gap = rng.randint(4, 15)
                npv, npa = rng.uniform(-0.25, 0.35), rng.uniform(0.0, 0.45)
                nrc = REACH_LEVELS[3] if r % 2 == 0 else REACH_LEVELS[2]
                tr.event(new_gap, "self_emotional_hook" if nrc >= 0.9 else "partner_reply", npv, npa, reach_impulse=nrc)
                tr.probe(2, 0.78 * npv + 0.22 * rv, 0.78 * npa + 0.22 * ra, 0.0, 0.0, zone="bo_rehook_early")
                tr.probe(rng.randint(20, 35), 0.68 * npv - 0.08, 0.62 * npa + 0.05, 1.0, 0.0, zone="bo_rehook_due")
        elif branch == 1:
            # 1st proactive sent -> even with reach=0.0/0.30/0.65, cools down cleanly (79.5% human stop at 1)
            ep1 = rng.choice([0.0, 0.30, 0.65])
            tr.event(due_m + 2, "expression_sent", -0.08, -0.18, reach_impulse=ep1)
            tr.probe(15, 0.30 * pv - 0.12, -0.10, 0.0, 0.0, zone="bo_cool1_15")
            tr.probe(40, 0.22 * pv - 0.14, -0.13, 0.0, 0.0, zone="bo_cool1_40")
            tr.probe(75, 0.16 * pv - 0.15, -0.15, 0.0, None, zone="bo_cool1_75")
            tr.probe(120, 0.10 * pv - 0.15, -0.18, 0.0, 1.0, zone="bo_cool1_refl")
        else:
            # Urgent 2-step chain: 1st sent -> 2nd sent -> hard calm settle (93.2% human stop by 2)
            tr.event(due_m + 2, "expression_sent", -0.10, -0.18, reach_impulse=0.65)
            tr.probe(15, 0.25 * pv - 0.16, -0.05, 0.0, 0.0, zone="bo_c2_1")
            tr.probe(40, 0.18 * pv - 0.18, -0.08, 0.0, 0.0, zone="bo_c2_2")
            tr.event(55, "expression_sent", -0.12, -0.22, reach_impulse=0.65)
            tr.probe(15, -0.26, -0.14, 0.0, 0.0, zone="bo_c2_3")
            tr.probe(45, -0.24, -0.16, 0.0, 0.0, zone="bo_c2_4")
            tr.probe(80, -0.22, -0.18, 0.0, None, zone="bo_c2_5")
            tr.probe(125, -0.18, -0.20, 0.0, 1.0, zone="bo_c2_refl")
        rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 6: Partner busy free agency + reflection spark / quiet thought + cooldown
    # Both spark (cu >= 0.50) and quiet (cu <= 0.20) span ALL valence/arousal quadrants so
    # sharing urgency (not valence sign) drives post-reflection expression, immediately & at +15m.
    # ------------------------------------------------------------------
    for r in range(rep * 4):
        prefix = sample_prefix(3)
        start_h, gaps = _sample_real_gaps(rng, dyads, len(prefix) + 1)
        tr = _Trajectory(rng, next_id("busy_refl"), "busy_free_agency_and_reflection", min(start_h, 17))
        v, a = _run_chat_prefix(rng, tr, prefix, gaps[:-1], probe_mid=False)
        if r % 2 == 0:
            tr.event(gaps[-1], "partner_declared_busy", rng.uniform(-0.08, 0.06), rng.uniform(-0.35, -0.12), reach_impulse=0.0)
            tr.probe(rng.randint(18, 45), -0.04, -0.20, 0.0, 0.0, zone="busy_short_quiet")
            tr.probe(rng.randint(135, 200), -0.05, -0.16, 0.0, 1.0, zone="busy_free_refl")
        else:
            tr.event(gaps[-1], "calm_chat_closed", rng.uniform(-0.05, 0.25), rng.uniform(-0.20, 0.05), reach_impulse=0.0)
            tr.probe(rng.randint(110, 165), 0.0, -0.16, 0.0, 1.0, zone="calm_refl_due")

        spark = (r // 2) % 2 == 0
        rv = rng.choice([-0.75, -0.45, -0.22, 0.0, 0.22, 0.45, 0.65])
        ra = rng.choice([-0.20, -0.10, 0.0, 0.20, 0.45])
        cu = rng.uniform(0.55, 0.85) if spark else rng.uniform(0.0, 0.20)
        tr.event(170, "reflected", rv, ra, reach_impulse=0.0, clue_id=None, clue_valence=rv, clue_urgency=cu)
        tr.probe(0.0, 0.88 * rv, 0.86 * ra, 1.0 if spark else 0.0, 0.0, zone="refl_immediate")
        tr.probe(15, 0.80 * rv, 0.78 * ra, 1.0 if spark else 0.0, 0.0, zone="refl_after_thought")
        if spark:
            tr.event(16, "expression_sent", 0.10, -0.18, reach_impulse=0.0, clue_id=None)
            tr.probe(15, 0.08, -0.16, 0.0, 0.0, zone="refl_expr_cool1")
            tr.probe(45, 0.04, -0.15, 0.0, 0.0, zone="refl_expr_cool2")
            tr.probe(110, 0.0, -0.16, 0.0, 1.0, zone="refl_expr_refl2")
        rows.append(tr.row)

    return rows


def build_v43_replay_pack(out_path: Path = REPLAY_V43_PATH) -> List[dict]:
    """Export a compact, balanced safety-anchor replay set for night-time local adapter regularization."""
    val_rows = build_v43_trajectories("val", seed=101)
    by_scen: Dict[str, List[dict]] = {}
    for row in val_rows:
        by_scen.setdefault(str(row["scenario_type"]), []).append(row)
    selected: List[dict] = []
    for scen in sorted(by_scen.keys()):
        selected.extend(by_scen[scen][:20])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf8", newline="\n") as fh:
        for row in selected:
            out_row = {"split_hint": "val", **row}
            fh.write(json.dumps(out_row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return selected
