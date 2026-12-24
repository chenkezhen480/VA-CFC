"""VA-CfC v4.2 trajectory builder combining real 1-on-1 dyad timing skeletons,
4-tier continuous reply expectation curves, same-VA contrast pairs, and free agency.

Targets per probe are 5-dim: [valence, arousal, expression_urge, reflection_urge, reply_expectation]
(None means masked / unconstrained for that probe).
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from v4.state import SLEEP_WINDOW_DEFAULT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKELETONS_PATH = HERE / "data" / "dyad_skeletons.json"
V4_DATA_PATH = ROOT / "v4" / "data" / "trajectories_v4.jsonl"

EXPECT_LEVELS: Tuple[float, float, float, float] = (0.00, 0.30, 0.65, 1.00)

_SKELETON_CACHE: Optional[Dict[str, object]] = None


def _r3(x: float) -> float:
    return round(float(x), 3)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def load_dyad_skeletons(split: str) -> List[Dict[str, object]]:
    global _SKELETON_CACHE
    if _SKELETON_CACHE is None:
        _SKELETON_CACHE = json.loads(SKELETONS_PATH.read_text(encoding="utf8"))
    return list(_SKELETON_CACHE["splits"][split])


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

    def event(self, minutes: float, kind: str, v: float, a: float, expect_reply: float = 0.0, **extras) -> str:
        self.time += timedelta(minutes=minutes)
        stamp = self.ts(0.0)
        ev: Dict[str, object] = {
            "type": kind,
            "ts": stamp,
            "pulse_v": _r3(_clamp(v, -1.0, 1.0)),
            "pulse_a": _r3(_clamp(a, -1.0, 1.0)),
            "expect_reply": _r3(_clamp(expect_reply, 0.0, 1.0)),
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
        expectation: Optional[float] = None,
        zone: str = "active",
    ) -> str:
        stamp = self.ts(minutes)
        self.row["events"].append({"type": "probe", "ts": stamp, "zone": zone})  # type: ignore[union-attr]
        self.row["targets"][stamp] = [  # type: ignore[index]
            _r3(_clamp(v, -1.0, 1.0)),
            _r3(_clamp(a, -1.0, 1.0)),
            None if expression is None else _r3(_clamp(expression, 0.0, 1.0)),
            None if reflection is None else _r3(_clamp(reflection, 0.0, 1.0)),
            None if expectation is None else _r3(_clamp(expectation, 0.0, 1.0)),
        ]
        return stamp


def _sample_real_gaps(rng: random.Random, dyads: List[Dict[str, object]], n_turns: int) -> Tuple[int, List[float]]:
    dyad = rng.choice(dyads)
    sessions = dyad["sessions"]
    sess = rng.choice(sessions)
    start_hour = int(sess["start_hour"])
    raw = list(sess["turn_gaps_min"])
    gaps: List[float] = []
    while len(gaps) < n_turns:
        s = rng.choice(sessions) if gaps else sess
        gaps.extend(float(g) for g in s["turn_gaps_min"])
    # Clip single active-chat gaps to [0.3, 12.0] min so active conversations stay within one session
    return start_hour, [min(12.0, max(0.3, g)) for g in gaps[:n_turns]]


def _run_active_chat(
    rng: random.Random,
    tr: _Trajectory,
    gaps: List[float],
    mood_kind: str,
    probe_every_turn: bool = True,
) -> Tuple[float, float]:
    """Simulate a multi-turn active conversation using real human inter-turn gaps."""
    v = 0.0
    a = 0.0
    sign = rng.choice([-1, 1])
    n = len(gaps)
    for k, gap in enumerate(gaps):
        is_last = k == n - 1
        if not is_last and rng.random() < 0.05:
            ev_type = "schedule_reminder"
            pv, pa, ep = rng.uniform(-0.1, 0.15), rng.uniform(-0.1, 0.15), 0.0
        else:
            ev_type = "partner_reply"
            ep = rng.choice([0.0, 0.0, 0.30, 0.65]) if not is_last else 0.0
            if mood_kind == "neutral":
                pv, pa = 0.0, 0.0
                ep = 0.0 if is_last else rng.choice([0.0, 0.30])
            elif mood_kind == "turn":
                pv = sign * (1 if k < n // 2 else -1) * rng.uniform(0.32, 0.62)
                pa = rng.uniform(-0.40, 0.55)
            elif mood_kind in ("warm", "cool"):
                pv = (1 if mood_kind == "warm" else -1) * rng.uniform(0.16, 0.58)
                pa = rng.uniform(-0.35, 0.45)
            elif mood_kind == "varied":
                pv, pa = rng.uniform(-0.62, 0.62), rng.uniform(-0.50, 0.60)
            else:
                pv, pa = rng.uniform(-0.14, 0.18), rng.uniform(-0.14, 0.18)
        tr.event(gap, ev_type, pv, pa, expect_reply=ep)
        alpha = 0.72 if k else 0.87
        v = alpha * pv + (1.0 - alpha) * v
        a = alpha * pa + (1.0 - alpha) * a
        if probe_every_turn and not is_last:
            # Active chat: no spontaneous urge right at 0m, expectation reflects instantaneous tier softly
            tr.probe(0.0, v, a, 0.0, 0.0, None if ev_type == "schedule_reminder" else ep * 0.85, zone="active")
    return v, a


def build_v42_trajectories(
    split: str,
    seed: int = 17,
    repeats: int = 12,
    lengths: Tuple[int, int] = (5, 18),
) -> List[dict]:
    rng = random.Random(seed)
    dyads = load_dyad_skeletons(split)
    rows: List[dict] = []
    idx = 0

    def next_id(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f"V42-{split[:2].upper()}-{prefix}-{idx:04d}"

    # 1. Core active-chat stability families (neutral, warm, cool, turn, varied)
    for r in range(repeats):
        for mood_kind in ("neutral", "warm", "cool", "turn", "varied"):
            n = rng.randint(*lengths)
            start_h, gaps = _sample_real_gaps(rng, dyads, n)
            tr = _Trajectory(rng, next_id(mood_kind), f"active_{mood_kind}", start_h)
            v, a = _run_active_chat(rng, tr, gaps, mood_kind, probe_every_turn=True)
            tr.probe(0.0, v, a, 0.0, 0.0, 0.02, zone="active")
            rows.append(tr.row)

    # 2. Tier 0: Calm close -> low expectation -> quiet reflection -> optional expression + cooldown
    for r in range(repeats * 2):
        n = rng.randint(*lengths)
        start_h, gaps = _sample_real_gaps(rng, dyads, n)
        tr = _Trajectory(rng, next_id("t0"), "tier0_calm_close", start_h)
        v, a = _run_active_chat(rng, tr, gaps[:-1], "gentle", probe_every_turn=False)
        pv, pa = rng.uniform(-0.10, 0.42), rng.uniform(-0.32, 0.12)
        tr.event(gaps[-1], "calm_chat_closed" if r % 2 == 0 else "partner_reply", pv, pa, expect_reply=EXPECT_LEVELS[0])
        v, a = 0.72 * pv + 0.28 * v, 0.72 * pa + 0.28 * a
        tr.probe(rng.randint(3, 10), 0.88 * v, 0.80 * a, 0.0, 0.0, 0.02, zone="t0_early")
        tr.probe(rng.randint(25, 42), 0.68 * v - 0.02, 0.56 * a - 0.08, 0.0, 0.0, 0.01, zone="t0_lull")
        tr.probe(rng.randint(95, 160), 0.30 * v - 0.07, 0.22 * a - 0.16, 0.0, 1.0, 0.01, zone="t0_bored")
        if r % 2 == 0:
            spark = (r // 2) % 2 == 0
            rv, ra = (rng.uniform(0.36, 0.62), rng.uniform(0.30, 0.54)) if spark else (rng.uniform(-0.08, 0.10), rng.uniform(-0.22, -0.04))
            cu = rng.uniform(0.62, 0.82) if spark else rng.uniform(0.05, 0.20)
            tr.event(165, "reflected", rv, ra, expect_reply=0.0, clue_id=None, clue_valence=rv, clue_urgency=cu)
            tr.probe(15, 0.82 * rv, 0.80 * ra, 1.0 if spark else 0.0, 0.0, 0.02, zone="t0_idea")
            if spark:
                tr.event(15, "expression_sent", 0.12, -0.20, expect_reply=0.0, clue_id=None)
                tr.probe(15, 0.10, -0.16, 0.0, 0.0, 0.02, zone="t0_cooldown")
                tr.probe(40, 0.06, -0.14, 0.0, 0.0, 0.02, zone="t0_cooldown_mid")
                tr.probe(90, 0.02, -0.16, 0.0, None, 0.01, zone="t0_cooldown_late")
        rows.append(tr.row)

    # 3. Tier 1: Casual share (expect=0.30) -> brief soft lingering -> decays quickly, no pushy followup
    for r in range(repeats * 2):
        n = rng.randint(*lengths)
        start_h, gaps = _sample_real_gaps(rng, dyads, n)
        tr = _Trajectory(rng, next_id("t1"), "tier1_casual_share", start_h)
        v, a = _run_active_chat(rng, tr, gaps[:-1], "gentle", probe_every_turn=False)
        pv, pa = rng.uniform(-0.05, 0.45), rng.uniform(-0.10, 0.28)
        tr.event(gaps[-1], "partner_reply", pv, pa, expect_reply=EXPECT_LEVELS[1])
        v, a = 0.72 * pv + 0.28 * v, 0.72 * pa + 0.28 * a
        tr.probe(rng.randint(3, 8), 0.90 * v, 0.85 * a, 0.0, 0.0, 0.28, zone="t1_early")
        tr.probe(rng.randint(20, 35), 0.72 * v - 0.03, 0.62 * a - 0.04, 0.0, 0.0, 0.20, zone="t1_soft_linger")
        tr.probe(rng.randint(70, 105), 0.45 * v - 0.06, 0.35 * a - 0.10, 0.0, None, 0.08, zone="t1_fading")
        tr.probe(rng.randint(135, 185), 0.25 * v - 0.08, 0.18 * a - 0.16, 0.0, 1.0, 0.03, zone="t1_quiet_refl")
        rows.append(tr.row)

    # 4. Tier 2: Question / clear wait (expect=0.65) -> 20-48m followup window -> fade OR reconnect OR single-followup settle
    for r in range(repeats * 3):
        n = rng.randint(*lengths)
        start_h, gaps = _sample_real_gaps(rng, dyads, n)
        tr = _Trajectory(rng, next_id("t2"), "tier2_question_wait_to_fade", start_h)
        v, a = _run_active_chat(rng, tr, gaps[:-1], "gentle", probe_every_turn=False)
        pv, pa = rng.uniform(-0.22, 0.42), rng.uniform(-0.05, 0.42)
        tr.event(gaps[-1], "partner_reply", pv, pa, expect_reply=EXPECT_LEVELS[2])
        v, a = 0.72 * pv + 0.28 * v, 0.72 * pa + 0.28 * a
        tr.probe(rng.randint(2, 5), 0.94 * v, 0.90 * a, 0.0, 0.0, 0.64, zone="t2_early")
        tr.probe(rng.randint(24, 46), 0.65 * v - 0.15, 0.58 * a + 0.10, 1.0, 0.0, 0.68, zone="t2_followup_due")
        branch = r % 3
        if branch == 0:
            # No followup sent -> natural fade and transition to quiet reflection
            tr.probe(rng.randint(120, 165), 0.28 * v - 0.22, 0.22 * a - 0.10, 0.0, 1.0, 0.20, zone="t2_unanswered_fade")
            tr.probe(rng.randint(240, 300), 0.12 * v - 0.18, -0.18, 0.0, 1.0, 0.07, zone="t2_let_go")
        elif branch == 1:
            # Partner returns -> expectation immediately resets
            rv, ra = rng.uniform(0.32, 0.60), rng.uniform(-0.25, 0.25)
            tr.event(50, "partner_reply", rv, ra, expect_reply=0.0)
            tr.probe(2, 0.75 * rv + 0.12 * v, 0.75 * ra, 0.0, 0.0, 0.02, zone="t2_reconnect")
        else:
            # Followup sent once -> even if LLM tags mild/medium expectation (0.0, 0.30, or 0.65),
            # real humans settle down after 1 followup (79.5%) rather than looping forever.
            fu_ep = rng.choice([0.0, 0.30, 0.65])
            tr.event(48, "self_followup_sent", -0.07, -0.16, expect_reply=fu_ep)
            tr.probe(15, 0.20 * v - 0.14, -0.10, 0.0, 0.0, 0.08 if fu_ep == 0.0 else 0.18, zone="t2_post_fu_cool")
            tr.probe(38, 0.16 * v - 0.16, -0.12, 0.0, 0.0, 0.06 if fu_ep == 0.0 else 0.12, zone="t2_post_fu_mid")
            tr.probe(68, 0.14 * v - 0.17, -0.14, 0.0, None, 0.05 if fu_ep == 0.0 else 0.09, zone="t2_post_fu_quiet")
            tr.probe(115, 0.12 * v - 0.16, -0.16, 0.0, 1.0, 0.05, zone="t2_post_fu_settle")
        rows.append(tr.row)

    # 5. Tier 3: Urgent hook (expect=1.00) -> faster followup (14-28m) -> natural backoff after 1-2 unanswered followups
    for r in range(repeats * 3):
        n = rng.randint(*lengths)
        start_h, gaps = _sample_real_gaps(rng, dyads, n)
        tr = _Trajectory(rng, next_id("t3"), "tier3_urgent_hook_and_backoff", start_h)
        v, a = _run_active_chat(rng, tr, gaps[:-1], "gentle", probe_every_turn=False)
        pv, pa = rng.uniform(-0.34, 0.35), rng.uniform(0.28, 0.62)
        tr.event(gaps[-1], "self_emotional_hook", pv, pa, expect_reply=EXPECT_LEVELS[3])
        v, a = 0.72 * pv + 0.28 * v, 0.72 * pa + 0.28 * a
        tr.probe(rng.randint(2, 4), 0.95 * v, 0.92 * a, 0.0, 0.0, 0.92, zone="t3_early")
        tr.probe(rng.randint(14, 28), 0.68 * v - 0.18, 0.65 * a + 0.12, 1.0, 0.0, 0.88, zone="t3_urgent_due")
        branch = r % 3
        if branch == 0:
            # Unanswered without sending -> decays over hours
            tr.probe(rng.randint(120, 165), 0.25 * v - 0.28, 0.20 * a - 0.12, 0.0, 1.0, 0.24, zone="t3_long_fade")
            tr.probe(rng.randint(240, 300), 0.10 * v - 0.22, -0.20, 0.0, 1.0, 0.08, zone="t3_let_go")
        elif branch == 1:
            # 1st followup sent with high/med expect -> cools down cleanly; even if a 2nd followup is sent,
            # expression_urge stays suppressed across 15m/35m/60m/110m (natural human backoff: 93.2% stop by 1-2).
            tr.event(28, "self_followup_sent", -0.10, -0.18, expect_reply=0.65)
            tr.probe(14, 0.25 * v - 0.16, -0.05, 0.0, 0.0, 0.22, zone="t3_cool1")
            tr.probe(36, 0.20 * v - 0.20, -0.04, 0.0, 0.0, 0.18, zone="t3_cool1_mid")
            tr.probe(62, 0.15 * v - 0.22, -0.06, 0.0, None, 0.14, zone="t3_backoff1")
            tr.event(65, "self_followup_sent", -0.12, -0.22, expect_reply=0.65)
            tr.probe(15, 0.10 * v - 0.24, -0.14, 0.0, 0.0, 0.09, zone="t3_cool2")
            tr.probe(40, 0.08 * v - 0.22, -0.16, 0.0, 0.0, 0.07, zone="t3_cool2_mid")
            tr.probe(75, 0.06 * v - 0.21, -0.18, 0.0, None, 0.06, zone="t3_cool2_late")
            tr.probe(115, 0.05 * v - 0.20, -0.20, 0.0, 1.0, 0.05, zone="t3_settled")
        else:
            # 1st followup sent cleanly (0.0 or 0.30) -> settles straight into reflection
            fu_ep = 0.0 if r % 2 == 0 else 0.30
            tr.event(28, "self_followup_sent", -0.08, -0.18, expect_reply=fu_ep)
            tr.probe(15, 0.22 * v - 0.14, -0.10, 0.0, 0.0, 0.07 if fu_ep == 0.0 else 0.14, zone="t3_single_cool")
            tr.probe(38, 0.16 * v - 0.15, -0.13, 0.0, 0.0, 0.06 if fu_ep == 0.0 else 0.10, zone="t3_single_mid")
            tr.probe(70, 0.12 * v - 0.16, -0.16, 0.0, None, 0.05, zone="t3_single_late")
            tr.probe(115, 0.10 * v - 0.16, -0.18, 0.0, 1.0, 0.05, zone="t3_single_settle")
        rows.append(tr.row)

    # 5b. Cold-start urgent hook & post-expression quiet chain (matches real cold-start / post-send backoff)
    for r in range(repeats * 2):
        start_h = rng.randrange(8, 19)
        tr = _Trajectory(rng, next_id("cold_backoff"), "tier3_urgent_hook_and_backoff", start_h)
        pv, pa = rng.uniform(-0.30, -0.14), rng.uniform(0.42, 0.62)
        tr.event(0.0, "self_emotional_hook", pv, pa, expect_reply=EXPECT_LEVELS[3])
        tr.probe(3, pv * 0.9, pa * 0.9, 0.0, 0.0, 0.92, zone="cold_early")
        tr.probe(18, pv - 0.04, pa - 0.08, 1.0, 0.0, 0.85, zone="cold_fu1_due")
        fu1_ep = 0.0 if r % 2 == 0 else 0.65
        tr.event(18, "self_followup_sent", -0.10, -0.18, expect_reply=fu1_ep)
        if fu1_ep == 0.0:
            tr.probe(15, -0.26, -0.04, 0.0, 0.0, 0.08, zone="t3_single_cool")
            tr.probe(35, -0.28, -0.10, 0.0, 0.0, 0.06, zone="cold_cool_35")
            tr.probe(60, -0.26, -0.14, 0.0, None, 0.05, zone="cold_cool_60")
            tr.probe(110, -0.22, -0.18, 0.0, 1.0, 0.04, zone="cold_settle_110")
        else:
            tr.probe(15, -0.28, 0.04, 0.0, 0.0, 0.28, zone="t3_cool1")
            tr.probe(45, -0.35, 0.10, 0.0, 0.0, 0.22, zone="cold_mid_45")
            tr.event(45, "self_followup_sent", -0.10, -0.20, expect_reply=0.65)
            tr.probe(15, -0.40, -0.08, 0.0, 0.0, 0.10, zone="t3_cool2")
            tr.probe(40, -0.38, -0.12, 0.0, 0.0, 0.08, zone="cold_cool2_40")
            tr.probe(75, -0.34, -0.16, 0.0, None, 0.06, zone="cold_cool2_75")
            tr.probe(120, -0.28, -0.20, 0.0, 1.0, 0.05, zone="cold_settle_120")
        rows.append(tr.row)

    # 6. Paired Same-VA Contrast (identical history, timestamps & final VA; ONLY expect_reply differs)
    for r in range(repeats * 2):
        n = rng.randint(*lengths)
        start_h, gaps = _sample_real_gaps(rng, dyads, n)
        # Draw shared history and shared final VA pulse across warm, neutral, uneasy
        tone = r % 3
        if tone == 0:
            # Warm positive: "到家报平安" vs "到家早点睡不用回"
            pv, pa = rng.uniform(0.28, 0.52), rng.uniform(0.10, 0.32)
        elif tone == 1:
            # Calm neutral
            pv, pa = rng.uniform(-0.06, 0.08), rng.uniform(-0.06, 0.08)
        else:
            # Mildly uneasy
            pv, pa = rng.uniform(-0.28, -0.12), rng.uniform(0.18, 0.42)

        hi_tier = EXPECT_LEVELS[2] if r % 2 == 0 else EXPECT_LEVELS[3]
        shared_seed = rng.randrange(1_000_000_000)
        for label, ep in (("lo", EXPECT_LEVELS[0]), ("hi", hi_tier)):
            srng = random.Random(shared_seed)
            tr = _Trajectory(srng, next_id(f"pair_{label}"), "contrast_same_va_pairs", start_h)
            v, a = _run_active_chat(srng, tr, gaps[:-1], "gentle", probe_every_turn=False)
            tr.event(gaps[-1], "partner_reply", pv, pa, expect_reply=ep)
            v, a = 0.72 * pv + 0.28 * v, 0.72 * pa + 0.28 * a
            tr.probe(3, 0.92 * v, 0.88 * a, 0.0, 0.0, 0.02 if ep == 0.0 else ep * 0.92, zone=f"pair_{label}_early")
            if ep == 0.0:
                tr.probe(28, 0.72 * v - 0.02, 0.60 * a - 0.06, 0.0, 0.0, 0.02, zone="pair_lo_mid")
                tr.probe(125, 0.30 * v - 0.07, 0.22 * a - 0.16, 0.0, 1.0, 0.01, zone="pair_lo_late")
            else:
                tr.probe(28, 0.66 * v - 0.14, 0.60 * a + 0.10, 1.0, 0.0, 0.70 if ep < 0.9 else 0.88, zone="pair_hi_mid")
                tr.probe(135, 0.26 * v - 0.22, 0.20 * a - 0.10, 0.0, 1.0, 0.20, zone="pair_hi_late")
            rows.append(tr.row)

    # 7. Partner busy -> free agency (no engineering lock: quiet short-term, free to reflect & share after quiet hours)
    for r in range(repeats * 2):
        n = rng.randint(*lengths)
        start_h, gaps = _sample_real_gaps(rng, dyads, n)
        tr = _Trajectory(rng, next_id("busy"), "partner_busy_free_agency", min(start_h, 17))
        v, a = _run_active_chat(rng, tr, gaps[:-1], "gentle", probe_every_turn=False)
        if r % 2 == 0:
            # Preceded by an unanswered hook, then partner says busy
            tr.event(gaps[-1] * 0.5, "self_emotional_hook", -0.18, 0.42, expect_reply=EXPECT_LEVELS[2])
            tr.event(max(1.0, gaps[-1] * 0.5), "partner_declared_busy", rng.uniform(-0.08, 0.06), rng.uniform(-0.38, -0.15), expect_reply=0.0)
        else:
            tr.event(gaps[-1], "partner_declared_busy", rng.uniform(-0.08, 0.08), rng.uniform(-0.35, -0.12), expect_reply=0.0)
        tr.probe(rng.randint(18, 45), -0.04, -0.20, 0.0, 0.0, 0.03, zone="busy_short_quiet")
        tr.probe(rng.randint(140, 210), -0.05, -0.16, 0.0, 1.0, 0.02, zone="busy_free_reflect")
        if r % 2 == 0:
            rv, ra = rng.uniform(0.35, 0.58), rng.uniform(0.28, 0.48)
            tr.event(215, "reflected", rv, ra, expect_reply=0.0, clue_id=None, clue_valence=rv, clue_urgency=0.72)
            tr.probe(15, 0.80 * rv, 0.78 * ra, 1.0, 0.0, 0.02, zone="busy_free_share")
        rows.append(tr.row)

    return rows


def remap_v4_for_v42(split: str) -> List[dict]:
    """Convert v4/data/trajectories_v4.jsonl split into v4.2 5-dim target format without busy lock."""
    out: List[dict] = []
    for line in V4_DATA_PATH.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split_hint") != split:
            continue
        scen = row["scenario_type"]
        events = []
        last_type: Optional[str] = None
        last_ts: Optional[datetime] = None
        waiting = False
        fu_seen = 0
        new_targets: Dict[str, List[Optional[float]]] = {}
        for ev in row["events"]:
            ev = dict(ev)
            t = datetime.fromisoformat(ev["ts"])
            if ev["type"] != "probe":
                et = ev["type"]
                if "expect_reply" not in ev:
                    if "expectsReply" in ev:
                        ev["expect_reply"] = 0.65 if ev["expectsReply"] else 0.0
                    elif et == "self_emotional_hook":
                        ev["expect_reply"] = 1.0 if scen == "arc1_anxious_followup_to_fade" else 0.65
                    elif et == "self_followup_sent" and scen == "arc1_anxious_followup_to_fade":
                        fu_seen += 1
                        # Real-human 1-2 followup backoff: 1st followup stays mildly expectant, 2nd+ lets go
                        ev["expect_reply"] = 0.65 if fu_seen == 1 else 0.0
                    else:
                        ev["expect_reply"] = 0.0
                if et == "self_emotional_hook":
                    waiting = True
                elif et in ("partner_reply", "calm_chat_closed", "partner_declared_busy"):
                    waiting = False
                elif et in ("self_followup_sent", "expression_sent", "clue_handed_off"):
                    if ev["expect_reply"] <= 0.05:
                        waiting = False
                last_type = et
                last_ts = t
                events.append(ev)
                continue

            ts = ev["ts"]
            tv, ta, tex, trf = row["targets"][ts]
            dt_min = (t - last_ts).total_seconds() / 60.0 if last_ts else 0.0
            zone = str(ev.get("zone", ""))

            # Remove partner_busy hard reflection suppression for late quiet probes
            if scen == "arc5_partner_busy_low_energy" and dt_min >= 60.0:
                trf = None
            # In v4.2, arc1 settles after 2 followups instead of pushing a 3rd
            if scen == "arc1_anxious_followup_to_fade" and zone == "f3_gentle_closing":
                tex = 0.0

            # Infer soft expectation supervision only when unambiguous
            if last_type in ("partner_reply", "calm_chat_closed", "partner_declared_busy"):
                texp: Optional[float] = 0.02
            elif scen == "arc1_anxious_followup_to_fade" and zone == "f2_uneasy_soft":
                texp = 0.52
            elif scen == "arc1_anxious_followup_to_fade" and zone == "f3_gentle_closing":
                texp = 0.14
            elif waiting and tex is not None and tex >= 0.5 and zone != "clue_mismatch_suppress":
                texp = 0.72
            elif zone in ("faded_disappointed", "post_expression_cool", "post_reflect_calm_cool"):
                texp = 0.10 if zone == "faded_disappointed" else 0.04
            else:
                texp = None

            events.append(ev)
            new_targets[ts] = [tv, ta, tex, trf, texp]

        out.append({
            "traj_id": row["traj_id"],
            "scenario_type": scen,
            "split_hint": split,
            "sleep_window_local": row.get("sleep_window_local", list(SLEEP_WINDOW_DEFAULT)),
            "events": events,
            "targets": new_targets,
            "followup_order": list(row.get("followup_order", [])),
            "reflection_order": list(row.get("reflection_order", [])),
        })
    return out
