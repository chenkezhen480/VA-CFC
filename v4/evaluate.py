"""Comprehensive held-out evaluation, transitional baseline comparison, and LOSO generalization for VA-CfC v4."""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "reference") not in sys.path:
    sys.path.insert(0, str(ROOT / "reference"))

from dsh_semantic_va_cfc_pure import PurePythonVACfCEngineV3
from v4.dataset import V4_DATA
from v4.model import V4Network, pack_v4
from v4.train import OUT_RESULTS, OUT_WEIGHTS, SEEDS, fit_one

NEW_ARCS = (
    "arc13_spontaneous_reflection_calm",
    "arc14_reflection_to_expression",
    "arc15_reflection_low_energy_silent",
    "arc16_hook_and_reflection_coexist",
    "arc17_cooldown_and_interrupt_suppress",
    "arc18_reflection_delayed_expression",
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _ece(probs: List[float], labels: List[float], bins: int = 10) -> float:
    if not probs:
        return 0.0
    total = len(probs)
    err = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        acc = sum(labels[i] for i in idx) / len(idx)
        conf = sum(probs[i] for i in idx) / len(idx)
        err += (len(idx) / total) * abs(acc - conf)
    return round(err, 4)


def _cls_metrics(pairs: List[Tuple[float, float]], thr: float = 0.45) -> dict:
    tp = fp = fn = tn = 0
    probs, labels = [], []
    for pred, true in pairs:
        if true is None or math.isnan(true):
            continue
        p = pred >= thr
        a = true >= 0.5
        tp += int(p and a)
        fp += int(p and not a)
        fn += int(not p and a)
        tn += int(not p and not a)
        probs.append(pred)
        labels.append(1.0 if a else 0.0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(f1, 4), "fpr": round(fpr, 4),
        "ece": _ece(probs, labels),
    }


def score_predictions(pred_map: Dict[Tuple[str, str], List[float]], test_trajs: List[dict], thr: float = 0.45) -> dict:
    v_errs, a_errs = [], []
    expr_all, refl_all = [], []
    sub_expr: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    zero_clue_refl: List[Tuple[float, float]] = []
    cooldown_refl: List[Tuple[float, float]] = []
    mono_ok = mono_tot = 0

    for tr in test_trajs:
        scen = tr["scenario_type"]
        tid = tr["traj_id"]
        has_clue = False
        for ev in tr["events"]:
            if ev["type"] != "probe":
                if ev["type"] in ("reflected", "clue_handed_off"):
                    has_clue = False
                elif ev.get("clue_id"):
                    has_clue = True
                continue
            ts = ev["ts"]
            tv, ta, te, trf = tr["targets"][ts]
            pv, pa, pe, pr = pred_map[(tid, ts)]
            v_errs.append(abs(pv - tv))
            a_errs.append(abs(pa - ta))
            expr_all.append((pe, te))
            if trf is not None and not math.isnan(trf):
                refl_all.append((pr, trf))
                if not has_clue and trf >= 0.5:
                    zero_clue_refl.append((pr, trf))
                if trf < 0.5 and ("cool" in str(ev.get("zone", "")) or ev.get("zone") in ("refl_triggers_expression", "low_energy_stays_silent")):
                    cooldown_refl.append((pr, trf))
            if scen == "arc1_anxious_followup_to_fade":
                sub_expr["followup_only"].append((pe, te))
            elif scen in ("arc14_reflection_to_expression", "arc15_reflection_low_energy_silent", "arc18_reflection_delayed_expression"):
                sub_expr["reflection_sharing"].append((pe, te))
            elif scen == "arc16_hook_and_reflection_coexist":
                sub_expr["coexist"].append((pe, te))
            elif scen in ("arc3_warm_excited_recall", "arc4_ambient_dusk_spark_recall", "arc10_clue_mood_matching"):
                sub_expr["clue_sharing"].append((pe, te))

        order = tr.get("followup_order", [])
        if len(order) == 4:
            mono_tot += 1
            us = [pred_map[(tid, t)][2] for t in order]
            ars = [pred_map[(tid, t)][1] for t in order]
            if us[0] > us[1] > us[2] >= thr and us[3] < thr and ars[0] > ars[1] > ars[2] > ars[3]:
                mono_ok += 1

    return {
        "v_mae": round(statistics.mean(v_errs), 4),
        "a_mae": round(statistics.mean(a_errs), 4),
        "va_mae": round((statistics.mean(v_errs) + statistics.mean(a_errs)) / 2, 4),
        "expression": _cls_metrics(expr_all, thr),
        "expression_subgroups": {k: _cls_metrics(v, thr) for k, v in sub_expr.items()},
        "reflection": _cls_metrics(refl_all, thr),
        "zero_clue_reflection_recall": round(
            sum(1 for p, _ in zero_clue_refl if p >= thr) / max(1, len(zero_clue_refl)), 4
        ),
        "zero_clue_reflection_n": len(zero_clue_refl),
        "post_reflection_cooldown_fpr": round(
            sum(1 for p, _ in cooldown_refl if p >= thr) / max(1, len(cooldown_refl)), 4
        ),
        "post_reflection_cooldown_n": len(cooldown_refl),
        "arc1_mono": f"{mono_ok}/{mono_tot}",
    }


def transitional_v32_predictions(test_trajs: List[dict]) -> Dict[Tuple[str, str], List[float]]:
    """Evaluate the old transitional v3.2 + hand-fitted motivation-v1 max-rule on the same v4 test split."""
    w_refl = [-7.62636865, 1.82936672, 0.96759442, 1.76342906, 2.38657612]
    w_expr = [-3.32275799, 1.88557439, 2.40975843, 2.01417717, 2.26878096, 2.16743046]
    preds: Dict[Tuple[str, str], List[float]] = {}
    for tr in test_trajs:
        eng = PurePythonVACfCEngineV3(ROOT / "data" / "factory.json", tr.get("sleep_window_local"))
        thought = None
        last_ts = None
        busy = False
        unanswered = False
        for ev in tr["events"]:
            if ev["type"] != "probe":
                et = ev["type"]
                last_ts = datetime.fromisoformat(ev["ts"])
                if et == "reflected":
                    thought = {
                        "ts": ev["ts"],
                        "pv": float(ev.get("pulse_v", 0.0)),
                        "pa": float(ev.get("pulse_a", 0.0)),
                        "urg": float(ev.get("clue_urgency", 0.0) or 0.0),
                    }
                    eng.on_event({"ts": ev["ts"], "type": "time_phase_shift", "pulse_v": thought["pv"], "pulse_a": thought["pa"]})
                elif et == "expression_sent":
                    thought = None
                    unanswered = bool(ev.get("expectsReply", False))
                    eng.on_event({"ts": ev["ts"], "type": "self_followup_sent", "pulse_v": ev.get("pulse_v", 0.0), "pulse_a": ev.get("pulse_a", -0.15), "expectsReply": unanswered})
                else:
                    if et == "partner_declared_busy":
                        busy = True
                        unanswered = False
                        thought = None
                    elif et in ("partner_reply", "calm_chat_closed"):
                        busy = False
                        unanswered = False
                        thought = None
                    elif et == "self_emotional_hook":
                        busy = False
                        unanswered = True
                        thought = None
                    eng.on_event(ev)
                continue
            p = eng.probe(ev["ts"], clue_expires_ts=ev.get("clue_expires_ts"), alarm_running=bool(ev.get("alarm_running", False)))
            cur_t = datetime.fromisoformat(ev["ts"])
            age = max(0.0, (cur_t - last_ts).total_seconds() / 60.0) if last_ts else 0.0
            v, a = p["valence"], p["arousal"]
            has_clue = bool(eng._clue_status(cur_t, ev.get("clue_expires_ts"))[0])
            u_refl = _sigmoid(w_refl[0] + w_refl[1] * math.log1p(age) + w_refl[2] * abs(v) + w_refl[3] * a + w_refl[4] * (p["recall_urge"] if has_clue else 0.0))
            if busy:
                u_refl = 0.0
            share = 0.0
            if not busy and thought and ev.get("expressed") != thought["ts"]:
                share = _sigmoid(w_expr[0] + w_expr[1] * abs(v) + w_expr[2] * a + w_expr[3] * abs(thought["pv"]) + w_expr[4] * thought["pa"] + w_expr[5] * thought["urg"])
            fu = p["followup_urge"] if (unanswered and not busy and ev.get("waiting") is not False) else 0.0
            clue_share = p["recall_urge"] if (has_clue and not busy) else 0.0
            u_expr = max(fu, share, clue_share)
            preds[(tr["traj_id"], ev["ts"])] = [v, a, u_expr, u_refl]
    return preds


def run_loso(all_trajs: List[dict], epochs: int = 220) -> dict:
    summary = {}
    for held in NEW_ARCS:
        tr_sub = [t for t in all_trajs if t["scenario_type"] != held and t["split_hint"] == "train"]
        va_sub = [t for t in all_trajs if t["scenario_type"] != held and t["split_hint"] == "val"]
        te_sub = [t for t in all_trajs if t["scenario_type"] == held and t["split_hint"] == "test"]
        batches = {"train": pack_v4(tr_sub)[0], "val": pack_v4(va_sub)[0], "test": pack_v4(te_sub)[0]}
        _, rows = pack_v4(te_sub)
        model, _ = fit_one("va_cfc", 42, batches, epochs)
        with torch.no_grad():
            vals = model(batches["test"]).tolist()
        pmap = {k: v for k, v in zip(rows, vals)}
        summary[held] = score_predictions(pmap, te_sub)
        print(f"LOSO held={held}: VA_MAE={summary[held]['va_mae']} expr_F1={summary[held]['expression']['f1']} refl_F1={summary[held]['reflection']['f1']}", flush=True)
    return summary


def main() -> None:
    all_trajs = [json.loads(s) for s in V4_DATA.read_text(encoding="utf-8").splitlines() if s.strip()]
    test_trajs = [t for t in all_trajs if t["split_hint"] == "test"]

    by_model: Dict[Tuple[str, str], Dict[Tuple[str, str], List[float]]] = defaultdict(dict)
    for path in (OUT_RESULTS / "learned_v4_predictions.csv", OUT_RESULTS / "ablation_v4_predictions.csv"):
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                by_model[(r["model"], str(r["seed"]))][(r["traj_id"], r["ts"])] = [
                    float(r["v"]), float(r["a"]), float(r["u_expr"]), float(r["u_refl"])
                ]
    with (OUT_RESULTS / "factory_v4_predictions.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by_model[("factory_v4", "na")][(r["traj_id"], r["ts"])] = [
                float(r["v"]), float(r["a"]), float(r["u_expr"]), float(r["u_refl"])
            ]
    by_model[("transitional_v3_2_motivation", "na")] = transitional_v32_predictions(test_trajs)

    per_run = {}
    for (m, s), pmap in sorted(by_model.items()):
        per_run[f"{m}:{s}"] = score_predictions(pmap, test_trajs)

    # Aggregate 3-seed mean for learned models
    agg = {}
    for m in ("va_cfc", "gru", "cfc"):
        runs = [per_run[f"{m}:{s}"] for s in SEEDS]
        agg[m] = {
            "va_mae_mean": round(statistics.mean(r["va_mae"] for r in runs), 4),
            "expr_f1_mean": round(statistics.mean(r["expression"]["f1"] for r in runs), 4),
            "refl_f1_mean": round(statistics.mean(r["reflection"]["f1"] for r in runs), 4),
            "zero_clue_refl_recall_mean": round(statistics.mean(r["zero_clue_reflection_recall"] for r in runs), 4),
            "cooldown_fpr_mean": round(statistics.mean(r["post_reflection_cooldown_fpr"] for r in runs), 4),
        }

    out = {"aggregate": agg, "runs": per_run}
    (OUT_RESULTS / "metrics_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== HELD-OUT TEST SUMMARY ===")
    print(json.dumps({"aggregate": agg, "factory_v4": per_run["factory_v4:na"], "zero_h": per_run["zero_h:na"], "transitional": per_run["transitional_v3_2_motivation:na"]}, indent=2))

    loso = run_loso(all_trajs)
    (OUT_RESULTS / "generalization_summary.json").write_text(json.dumps(loso, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
