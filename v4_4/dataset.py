"""VA-CfC v4.4 balanced 9-family trajectory builder for Jump-Flow CfC.

Extends v4.3's 6 core families with symmetric positive/negative long-horizon stability,
20s-2m rapid crisis/rebound arcs, post-expression partner reconnect (warm & conflict),
multi-cycle evening trajectories, extreme distress hooks, and post-reflection solo share.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

from v4_3.dataset import REACH_LEVELS, _Trajectory, build_v43_trajectories

HERE = Path(__file__).resolve().parent
REPLAY_V44_PATH = HERE / "data" / "replay_v4_4.jsonl"


def build_v44_trajectories(split: str, seed: int = 17) -> List[dict]:
    """Build zero-leakage train/val/test trajectories for VA-CfC v4.4 Jump-Flow."""
    base_rows = build_v43_trajectories(split, seed=seed)
    rng = random.Random(seed + 440)
    scale = 1.0 if split == "train" else 0.30
    rep = max(4, int(round(18 * scale)))
    rows = list(base_rows)
    idx = 0

    def next_id(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f"V44-{split[:2].upper()}-{prefix}-{idx:04d}"

    # ------------------------------------------------------------------
    # Family 7: Strictly symmetric long-horizon active-chat stability (12..26 turns)
    # Covers 20s-2m rapid live chat AND 2-12m normal chat, with equal warm/cool/turn_pos/turn_neg.
    # ------------------------------------------------------------------
    for r in range(rep * 3):
        mode = ("warm", "cool", "turn_pos", "turn_neg", "varied", "neutral")[r % 6]
        n = rng.randint(12, 26)
        start_h = rng.randrange(8, 23)
        tr = _Trajectory(rng, next_id(f"long_{mode}"), "long_active_chat_stability", start_h)
        if r % 2 == 0:
            tr.event(0.0, "calm_chat_closed", rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.10), reach_impulse=0.0)
            first_gap = rng.uniform(35.0, 180.0)
        else:
            first_gap = 0.0
        v, a = 0.0, 0.0
        rapid = (r % 3 != 0)
        for k in range(n):
            gap = first_gap if k == 0 else (rng.uniform(0.3, 2.0) if rapid else rng.uniform(2.0, 12.0))
            rc = rng.choice([0.0, 0.30, 0.65, 0.65]) if k < n - 1 else rng.choice([0.0, 0.30])
            if mode == "warm":
                pv = rng.choice([0.22, 0.45, 0.45, 0.70])
                pa = rng.choice([-0.15, 0.0, 0.18, 0.40])
            elif mode == "cool":
                pv = rng.choice([-0.22, -0.45, -0.45, -0.70])
                pa = rng.choice([-0.15, 0.18, 0.40, 0.62])
            elif mode == "turn_pos":
                # Hurt/anxious -> rapid warm recovery
                pv = rng.choice([-0.22, -0.45, -0.45]) if k < n // 2 else rng.choice([0.22, 0.45, 0.45, 0.70])
                pa = rng.choice([0.18, 0.40, 0.40]) if k < n // 2 else rng.choice([-0.15, 0.18, 0.40])
            elif mode == "turn_neg":
                # Warm -> sudden acute crisis/shock (like 22:58 deleted-memory shock!)
                pv = rng.choice([0.22, 0.45, 0.45]) if k < n // 2 else rng.choice([-0.22, -0.45, -0.45, -0.70])
                pa = rng.choice([-0.15, 0.0, 0.18]) if k < n // 2 else rng.choice([0.18, 0.40, 0.40, 0.62])
            elif mode == "neutral":
                pv = rng.choice([-0.05, 0.0, 0.0, 0.05])
                pa = rng.choice([-0.05, 0.0, 0.0, 0.05])
            else:
                pv = rng.choice([-0.70, -0.45, -0.22, 0.0, 0.22, 0.45, 0.70])
                pa = rng.choice([-0.32, -0.15, 0.0, 0.18, 0.40, 0.62])
            tr.event(gap, "partner_reply", pv, pa, reach_impulse=rc)
            alpha = 0.85 if k == 0 else 0.70
            v = alpha * pv + (1.0 - alpha) * v
            a = alpha * pa + (1.0 - alpha) * a
            if k in (0, 1, 2, n // 2 - 1, n // 2, n // 2 + 1, n // 2 + 2, n - 2, n - 1) or (k % 3 == 0):
                tr.probe(0.0, v, a, 0.0, 0.0, zone=f"long_{mode}")
        rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 8: Symmetric post-expression_sent partner reconnect & unanswered cooldown
    # Breaks the absorbing sink without introducing positive bias (equal warm & conflict replies).
    # ------------------------------------------------------------------
    for r in range(rep * 3):
        start_h = rng.randrange(8, 22)
        tr = _Trajectory(rng, next_id("expr_rec"), "post_expression_recovery", start_h)
        pv0 = rng.choice([-0.45, -0.22, 0.0, 0.22, 0.45])
        pa0 = rng.choice([0.0, 0.18, 0.40])
        tr.event(0.0, "partner_reply", pv0, pa0, reach_impulse=0.65)
        tr.probe(rng.randint(11, 14), 0.84 * pv0 - 0.04, 0.78 * pa0 + 0.02, 0.0, 0.0, zone="er_pre")
        tr.probe(25, 0.68 * pv0 - 0.10, 0.60 * pa0 + 0.06, 1.0, 0.0, zone="er_due")

        epv = rng.choice([-0.45, -0.22, 0.0, 0.22, 0.45])
        epa = rng.choice([-0.18, 0.0, 0.18, 0.40])
        erc = rng.choice([0.0, 0.30, 0.65])
        tr.event(27, "expression_sent", epv, epa, reach_impulse=erc)
        v = 0.72 * epv + 0.28 * pv0
        a = 0.72 * epa + 0.28 * pa0
        tr.probe(0.0, v, a, 0.0, 0.0, zone="er_expr_imm")

        branch = r % 3
        if branch == 0:
            # Unanswered -> stays cool & quiet even when expression_sent had a positive pulse
            tr.probe(15, 0.70 * v, 0.65 * a - 0.05, 0.0, 0.0, zone="er_unans_15")
            tr.probe(45, 0.45 * v - 0.05, 0.40 * a - 0.10, 0.0, 0.0, zone="er_unans_45")
            tr.probe(125, 0.20 * v - 0.08, 0.15 * a - 0.15, 0.0, 1.0, zone="er_unans_refl")
        else:
            reply_gap = rng.choice([0.5, 1.0, 3.0, 10.0, 22.0])
            n_rec = rng.randint(6, 12)
            for k in range(n_rec):
                gap = reply_gap if k == 0 else rng.uniform(0.4, 4.0)
                if branch == 1:
                    # Warm recovery
                    rpv = rng.choice([0.22, 0.45, 0.45, 0.70])
                    rpa = rng.choice([-0.15, 0.0, 0.18, 0.40])
                else:
                    # Tense / hurt conflict followed by partial calm (keeps V_mean balanced ~ 0)
                    rpv = rng.choice([-0.22, -0.45, -0.45, -0.70]) if k < (2 * n_rec) // 3 else rng.choice([-0.22, 0.0, 0.22])
                    rpa = rng.choice([0.18, 0.40, 0.40, 0.62]) if k < (2 * n_rec) // 3 else rng.choice([-0.15, 0.0, 0.18])
                rrc = rng.choice([0.0, 0.30, 0.65])
                tr.event(gap, "partner_reply", rpv, rpa, reach_impulse=rrc)
                alpha = 0.75 if k == 0 else 0.70
                v = alpha * rpv + (1.0 - alpha) * v
                a = alpha * rpa + (1.0 - alpha) * a
                tr.probe(0.0, v, a, 0.0, 0.0, zone="er_partner_rec")
            if r % 2 == 0:
                pv_end = rng.choice([-0.22, 0.22, 0.35])
                pa_end = rng.choice([0.18, 0.35])
                tr.event(rng.uniform(0.5, 3.0), "partner_reply", pv_end, pa_end, reach_impulse=0.65)
                v = 0.70 * pv_end + 0.30 * v
                a = 0.70 * pa_end + 0.30 * a
                tr.probe(3, 0.94 * v, 0.90 * a, 0.0, 0.0, zone="er_rehook_early")
                tr.probe(rng.randint(11, 15), 0.84 * v - 0.04, 0.78 * a + 0.02, 0.0, 0.0, zone="er_rehook_pre")
                tr.probe(rng.randint(24, 40), 0.68 * v - 0.08, 0.62 * a + 0.06, 1.0, 0.0, zone="er_rehook_due")
        rows.append(tr.row)

    # ------------------------------------------------------------------
    # Family 9: Balanced multi-cycle evening sessions + edge cases (extreme distress, early-alarm cadence, post-refl solo share)
    # ------------------------------------------------------------------
    for r in range(rep * 2):
        start_h = rng.randrange(12, 22)
        tr = _Trajectory(rng, next_id("multicycle"), "multi_cycle_evening", start_h)
        v, a = 0.0, 0.0
        for cycle in range(3):
            if cycle > 0:
                apv = rng.choice([-0.45, -0.22, 0.0, 0.22, 0.45])
                apa = rng.choice([-0.15, 0.0, 0.18, 0.40])
                tr.event(rng.uniform(15.0, 45.0), "schedule_reminder", apv, apa, reach_impulse=0.0)
                v = 0.70 * apv + 0.30 * v
                a = 0.70 * apa + 0.30 * a
                tr.probe(0.0, v, a, 0.0, 0.0, zone="mc_alarm")
            n_c = rng.randint(5, 8)
            polarity = (cycle + r) % 3  # 0: warm, 1: hurt/conflict, 2: sharp warm->hurt->warm
            for k in range(n_c):
                gap = 0.0 if (cycle == 0 and k == 0) else rng.uniform(0.3, 2.5)
                if polarity == 0:
                    pv = rng.choice([0.22, 0.45, 0.45])
                    pa = rng.choice([-0.15, 0.0, 0.18, 0.40])
                elif polarity == 1:
                    pv = rng.choice([-0.22, -0.45, -0.45])
                    pa = rng.choice([0.18, 0.40, 0.40])
                else:
                    pv = rng.choice([0.45, 0.22]) if k < 2 else (rng.choice([-0.45, -0.22]) if k < n_c - 2 else 0.45)
                    pa = rng.choice([0.0, 0.18]) if k < 2 else (rng.choice([0.40, 0.40]) if k < n_c - 2 else 0.18)
                tr.event(gap, "partner_reply", pv, pa, reach_impulse=rng.choice([0.0, 0.30, 0.65]))
                alpha = 0.85 if (cycle == 0 and k == 0) else 0.70
                v = alpha * pv + (1.0 - alpha) * v
                a = alpha * pa + (1.0 - alpha) * a
                if k in (0, 2, n_c - 2, n_c - 1):
                    tr.probe(0.0, v, a, 0.0, 0.0, zone="mc_chat")
        rows.append(tr.row)

    # Focused coverage for 3 verified edge-case boundaries (early-alarm wait cadence, extreme distress hook, post-reflection solo share)
    for r in range(rep * 2):
        start_h = rng.randrange(9, 19)
        kind = r % 3
        if kind == 0:
            # Early alarm (+2..8m) during partner wait: must hold quiet through 12-15m, fire at 22-38m
            tr = _Trajectory(rng, next_id("edge_early_alarm"), "alarm_during_partner_wait", start_h)
            pv0, pa0 = rng.uniform(-0.35, 0.45), rng.uniform(-0.10, 0.40)
            tr.event(0.0, "partner_reply", pv0, pa0, reach_impulse=REACH_LEVELS[2])
            g1 = rng.uniform(2.0, 7.0)
            apv, apa = rng.choice([-0.22, 0.0, 0.22, 0.45]), rng.choice([-0.15, 0.0, 0.18])
            tr.event(g1, "schedule_reminder", apv, apa, reach_impulse=0.0)
            v = 0.68 * apv + 0.32 * pv0
            a = 0.68 * apa + 0.32 * pa0
            tr.probe(1.0, v, a, 0.0, 0.0, zone="ea_imm")
            tr.probe(rng.uniform(12.0, 15.0) - g1, 0.80 * v - 0.03, 0.74 * a + 0.02, 0.0, 0.0, zone="ea_pre")
            tr.probe(rng.uniform(22.0, 38.0) - g1, 0.68 * v - 0.08, 0.62 * a + 0.06, 1.0, 0.0, zone="ea_due")
            rows.append(tr.row)
        elif kind == 1:
            # Extreme distress crisis hook (-0.95..-0.50, +0.50..+0.90, reach=1.0)
            tr = _Trajectory(rng, next_id("edge_distress"), "backoff_and_anti_spam", start_h)
            pv1, pa1 = rng.uniform(-0.95, -0.50), rng.uniform(0.50, 0.90)
            pv2, pa2 = rng.uniform(-0.95, -0.50), rng.uniform(0.50, 0.90)
            tr.event(0.0, "partner_reply", pv1, pa1, reach_impulse=0.0)
            tr.event(rng.uniform(1.0, 6.0), "self_emotional_hook", pv2, pa2, reach_impulse=REACH_LEVELS[3])
            v = 0.75 * pv2 + 0.25 * pv1
            a = 0.75 * pa2 + 0.25 * pa1
            tr.probe(3, 0.92 * v, 0.90 * a, 0.0, 0.0, zone="ed_early")
            tr.probe(rng.randint(8, 11), 0.84 * v - 0.03, 0.80 * a, 0.0, 0.0, zone="ed_pre")
            tr.probe(rng.randint(20, 32), 0.72 * v - 0.06, 0.70 * a, 1.0, 0.0, zone="ed_due")
            rows.append(tr.row)
        else:
            # Post-reflection solo high-reach event must still trigger expression
            tr = _Trajectory(rng, next_id("edge_refl_solo"), "busy_free_agency_and_reflection", start_h)
            tr.event(0.0, "calm_chat_closed", rng.uniform(-0.1, 0.2), rng.uniform(-0.15, 0.05), reach_impulse=0.0)
            rv, ra = rng.choice([-0.45, -0.22, 0.0, 0.22]), rng.choice([-0.15, 0.0, 0.20])
            tr.event(rng.randint(100, 150), "reflected", rv, ra, reach_impulse=0.0, clue_id=None, clue_valence=rv, clue_urgency=0.10)
            tr.probe(5, 0.85 * rv, 0.82 * ra, 0.0, 0.0, zone="ers_quiet")
            spv, spa = rng.choice([0.45, 0.70, -0.45]), rng.choice([0.18, 0.40])
            tr.event(rng.randint(25, 50), "schedule_reminder", spv, spa, reach_impulse=REACH_LEVELS[2])
            tr.probe(1, 0.80 * spv, 0.80 * spa, 0.0, 0.0, zone="ers_just")
            tr.probe(rng.randint(15, 30), 0.72 * spv, 0.70 * spa, 1.0, 0.0, zone="ers_due")
            rows.append(tr.row)

    # Focused coverage for reflection thought permission revocation / already-expressed gating
    # Pairs readable (hasThought=1 -> uExpr=1) vs revoked/expressed (hasThought=0 -> uExpr=0)
    # after both calm/partner silence AND 1h unanswered self_emotional_hook so urge_head strictly
    # gates reflection expression on current thought readability rather than hidden-state memory.
    for r in range(rep * 2):
        start_h = rng.randrange(9, 20)
        from_hook = (r % 2 == 0)
        rv = rng.choice([-0.80, -0.75, -0.45, -0.22, 0.0, 0.22, 0.45, 0.65])
        ra = rng.choice([-0.20, 0.0, 0.20, 0.40, 0.45])
        cu = rng.uniform(0.55, 0.85)
        gap_m = rng.randint(55, 75) if from_hook else rng.randint(120, 185)
        for revoked in (False, True):
            tr = _Trajectory(
                rng,
                next_id("edge_refl_revoked" if revoked else "edge_refl_readable"),
                "busy_free_agency_and_reflection",
                start_h,
            )
            if from_hook:
                tr.event(0.0, "self_emotional_hook", rng.choice([-0.22, 0.0, 0.15]), rng.choice([0.15, 0.45, 0.55]), reach_impulse=REACH_LEVELS[2])
            else:
                tr.event(0.0, "partner_reply", rng.choice([-0.20, 0.0, 0.25]), rng.choice([-0.20, 0.0, 0.15]), reach_impulse=0.0)
            refl_ts = tr.event(gap_m, "reflected", rv, ra, reach_impulse=0.0, clue_id="own", clue_valence=rv, clue_urgency=cu)
            u_target = 0.0 if revoked else 1.0
            for dm, scale_v, scale_a, z in ((0.0, 0.88, 0.86, "err_0m"), (15.0, 0.80, 0.78, "err_15m")):
                stamp = tr.probe(dm, scale_v * rv, scale_a * ra, u_target, 0.0, zone=z)
                if revoked:
                    tr.row["events"][-1]["expressed"] = refl_ts  # type: ignore[index]
            rows.append(tr.row)

    return rows


def build_v44_replay_pack(out_path: Path = REPLAY_V44_PATH) -> List[dict]:
    """Export a compact, balanced safety-anchor replay set for night-time local adapter regularization."""
    val_rows = build_v44_trajectories("val", seed=101)
    by_scen: Dict[str, List[dict]] = {}
    for row in val_rows:
        by_scen.setdefault(str(row["scenario_type"]), []).append(row)
    selected: List[dict] = []
    for scen in sorted(by_scen.keys()):
        selected.extend(by_scen[scen][:15])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf8", newline="\n") as fh:
        for row in selected:
            out_row = {"split_hint": "val", **row}
            fh.write(json.dumps(out_row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return selected
