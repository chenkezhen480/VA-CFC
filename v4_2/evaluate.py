"""Evaluate VA-CfC v4.2 against all 9 Spec §3.3 acceptance gates."""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Dict, List

import numpy as np
import torch

from v4_2.dataset import EXPECT_LEVELS, build_v42_trajectories, load_dyad_skeletons, remap_v4_for_v42
from v4_2.model import load_v42, pack_v42
from v4_2.state import PurePythonVACfCEngineV42

HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = HERE / "weights" / "va_cfc_v4_2_weights.json"
METRICS_PATH = HERE / "metrics.json"


def _va_mae(pred: List[tuple], labels: List[tuple]) -> float:
    p = np.array(pred, dtype=float)
    y = np.array(labels, dtype=float)
    return round(float(np.abs(p[:, :2] - y[:, :2]).mean()), 4)


def eval_legacy_v4(weights_path: Path) -> Dict[str, object]:
    net = load_v42(weights_path).eval()
    rows = remap_v4_for_v42("test")
    batch, _ = pack_v42(rows)
    with torch.no_grad():
        pred = net.forward_batch(batch).numpy()
    y = batch[7].numpy()
    va_mae = round(float(np.abs(pred[:, :2] - y[:, :2]).mean()), 4)
    # Expression & reflection F1 where labels are finite
    def f1(col: int) -> float:
        mask = np.isfinite(y[:, col])
        p_bin = pred[mask, col] >= 0.45
        y_bin = y[mask, col] >= 0.5
        tp = int((p_bin & y_bin).sum())
        fp = int((p_bin & ~y_bin).sum())
        fn = int((~p_bin & y_bin).sum())
        return round(2 * tp / max(1, 2 * tp + fp + fn), 4)

    return {"probes": int(len(y)), "va_mae": va_mae, "expr_f1": f1(2), "refl_f1": f1(3)}


def eval_long_dialogues(weights_path: Path, seed: int = 90827) -> Dict[str, object]:
    rows = build_v42_trajectories("test", seed=seed, repeats=6, lengths=(25, 48))
    neu_total = 0
    neu_calm = 0
    neu_unexpected = 0
    act_pred, act_y = [], []
    cool_total = 0
    cool_fp = 0

    for tr in rows:
        eng = PurePythonVACfCEngineV42(weights_path)
        for ev in tr["events"]:
            if ev["type"] != "probe":
                eng.on_event(ev)
                continue
            p = eng.probe(ev["ts"])
            zone = ev.get("zone", "")
            y = tr["targets"][ev["ts"]]
            if tr["scenario_type"] == "active_neutral" and zone == "active":
                neu_total += 1
                if p["mood_label"] == "calm":
                    neu_calm += 1
                if p["action"] != "none":
                    neu_unexpected += 1
            elif tr["scenario_type"].startswith("active_") and zone == "active":
                act_pred.append((p["valence"], p["arousal"]))
                act_y.append((y[0], y[1]))
            if zone in ("t0_cooldown", "t2_post_fu_cool", "t3_cool1", "t3_cool2", "t3_single_cool"):
                cool_total += 1
                if p["action"] != "none":
                    cool_fp += 1

    return {
        "neutral": {
            "n": neu_total,
            "calm": neu_calm,
            "calm_rate": round(neu_calm / max(1, neu_total), 4),
            "unexpected_actions": neu_unexpected,
        },
        "active_n": len(act_pred),
        "active_va_mae": _va_mae(act_pred, act_y),
        "cooldown_n": cool_total,
        "cooldown_fpr": round(cool_fp / max(1, cool_total), 4),
    }


def eval_contrast_pairs(weights_path: Path, seed: int = 90827) -> Dict[str, object]:
    rows = [
        r for r in build_v42_trajectories("test", seed=seed, repeats=10, lengths=(5, 14))
        if r["scenario_type"] == "contrast_same_va_pairs"
    ]
    total = 0
    correct = 0
    for lo, hi in zip(rows[::2], rows[1::2]):
        total += 1
        e_lo = PurePythonVACfCEngineV42(weights_path)
        e_hi = PurePythonVACfCEngineV42(weights_path)
        lo_mid = hi_mid = None
        for ev in lo["events"]:
            if ev["type"] != "probe":
                e_lo.on_event(ev)
            elif ev.get("zone") == "pair_lo_mid":
                lo_mid = e_lo.probe(ev["ts"])
        for ev in hi["events"]:
            if ev["type"] != "probe":
                e_hi.on_event(ev)
            elif ev.get("zone") == "pair_hi_mid":
                hi_mid = e_hi.probe(ev["ts"])
        if lo_mid and hi_mid and lo_mid["action"] == "none" and hi_mid["action"] == "followup":
            correct += 1
    return {"pairs": total, "correct": correct, "accuracy": round(correct / max(1, total), 4)}


def eval_four_tier_monotonicity(weights_path: Path, seed: int = 90827) -> Dict[str, object]:
    rng = random.Random(seed)
    dyads = load_dyad_skeletons("test")
    trials = 40
    strict_ok = 0
    means = {i: [] for i in range(4)}

    for _ in range(trials):
        sess = rng.choice(rng.choice(dyads)["sessions"])
        hour = sess["start_hour"] if 8 <= sess["start_hour"] <= 18 else rng.randrange(9, 18)
        t0 = datetime(2026, 7, rng.randint(1, 25), hour, rng.randrange(60), 0)
        pv, pa = round(rng.uniform(-0.15, 0.35), 3), round(rng.uniform(-0.10, 0.30), 3)
        exps = []
        for tier_idx, ep in enumerate(EXPECT_LEVELS):
            eng = PurePythonVACfCEngineV42(weights_path)
            t = t0
            for g in sess["turn_gaps_min"][:5]:
                t += timedelta(minutes=min(6.0, max(0.5, float(g))))
                eng.on_event({"ts": t.isoformat() + "+08:00", "type": "partner_reply", "pulse_v": 0.05, "pulse_a": 0.02, "expect_reply": 0.0})
            t += timedelta(minutes=2.0)
            eng.on_event({"ts": t.isoformat() + "+08:00", "type": "partner_reply", "pulse_v": pv, "pulse_a": pa, "expect_reply": ep})
            probe_ts = (t + timedelta(minutes=22)).isoformat() + "+08:00"
            p = eng.probe(probe_ts)
            exps.append(p["reply_expectation"])
            means[tier_idx].append(p["reply_expectation"])
        if exps[0] < exps[1] < exps[2] < exps[3]:
            strict_ok += 1

    return {
        "trials": trials,
        "strict_ok": strict_ok,
        "rate": round(strict_ok / trials, 4),
        "mean_by_tier": {f"L{k}": round(mean(v), 4) for k, v in means.items()},
    }


def eval_partner_busy_free_agency(weights_path: Path, seed: int = 90827) -> Dict[str, object]:
    rows = [
        r for r in build_v42_trajectories("test", seed=seed, repeats=12, lengths=(5, 14))
        if r["scenario_type"] == "partner_busy_free_agency"
    ]
    short_n = 0
    short_false = 0
    late_n = 0
    late_refl = 0
    for tr in rows:
        eng = PurePythonVACfCEngineV42(weights_path)
        for ev in tr["events"]:
            if ev["type"] != "probe":
                eng.on_event(ev)
                continue
            p = eng.probe(ev["ts"])
            zone = ev.get("zone", "")
            if zone == "busy_short_quiet":
                short_n += 1
                if p["action"] != "none":
                    short_false += 1
            elif zone == "busy_free_reflect":
                if p["blocked_by"] == "sleep_window":
                    continue
                late_n += 1
                if p["action"] == "reflection":
                    late_refl += 1
    return {
        "short_n": short_n,
        "short_term_false_followups": short_false,
        "late_n": late_n,
        "late_reflections": late_refl,
        "late_reflection_rate": round(late_refl / max(1, late_n), 4),
    }


def closed_loop_48h(weights_path: Path, followup_expect: float = 0.65) -> Dict[str, int]:
    """48-hour unanswered simulation stepping every 15 minutes (sleep 23:00-07:30)."""
    eng = PurePythonVACfCEngineV42(weights_path, sleep_window=["23:00", "07:30"])
    start = datetime.fromisoformat("2026-12-17T08:00:00+08:00")
    eng.on_event({"ts": start.isoformat(), "type": "self_emotional_hook", "pulse_v": -0.22, "pulse_a": 0.55, "expect_reply": 1.0})
    counts = {"followup": 0, "expression": 0, "reflection": 0, "sleep": 0, "none": 0}
    for step in range(1, 193):
        ts = (start + timedelta(minutes=15 * step)).isoformat()
        p = eng.probe(ts)
        if p["blocked_by"] == "sleep_window":
            counts["sleep"] += 1
        elif p["action"] == "followup":
            counts["followup"] += 1
            eng.on_event({"ts": ts, "type": "self_followup_sent", "pulse_v": -0.10, "pulse_a": -0.18, "expect_reply": followup_expect})
        elif p["action"] == "expression":
            counts["expression"] += 1
            eng.on_event({"ts": ts, "type": "expression_sent", "pulse_v": 0.05, "pulse_a": -0.20, "expect_reply": 0.0})
        elif p["action"] == "reflection":
            counts["reflection"] += 1
            eng.on_event({"ts": ts, "type": "reflected", "pulse_v": 0.02, "pulse_a": -0.15, "clue_id": None, "clue_urgency": 0.15})
        else:
            counts["none"] += 1
    return counts


def evaluate_all(weights_path: Path = WEIGHTS_PATH) -> Dict[str, object]:
    long_res = eval_long_dialogues(weights_path)
    raw_bytes = weights_path.read_bytes()
    return {
        "weights_size": len(raw_bytes),
        "weights_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "legacy_v4": eval_legacy_v4(weights_path),
        "long_dialogue": {
            "neutral": long_res["neutral"],
            "active_n": long_res["active_n"],
            "active_va_mae": long_res["active_va_mae"],
        },
        "cooldown_n": long_res["cooldown_n"],
        "cooldown_fpr": long_res["cooldown_fpr"],
        "contrast_pairs": eval_contrast_pairs(weights_path),
        "four_tier_monotonicity": eval_four_tier_monotonicity(weights_path),
        "partner_busy_free_agency": eval_partner_busy_free_agency(weights_path),
        "closed_loop_48h_expect0": closed_loop_48h(weights_path, followup_expect=0.0),
        "closed_loop_48h_expect065": closed_loop_48h(weights_path, followup_expect=0.65),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = evaluate_all(WEIGHTS_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(report, indent=2))
