"""Evaluation harness & 6 mandatory behavioral/safety gates for VA-CfC v4.3."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import torch

from v4_3.adapter import train_local_adapter
from v4_3.dataset import build_v43_trajectories
from v4_3.model import VACfCV43Net, pack_v43
from v4_3.state import VACfCEngineV43


def _fmt(t0: datetime, minutes: float) -> str:
    return (t0 + timedelta(minutes=minutes)).isoformat(timespec="seconds") + "+08:00"


def eval_split_metrics(net: VACfCV43Net, batch: Tuple[torch.Tensor, ...]) -> Dict[str, float]:
    net.eval()
    with torch.no_grad():
        pred = net.forward_batch(batch)
        y = batch[7]
        va_mae = float((pred[:, :2] - y[:, :2]).abs().mean().item())

        u_pred = pred[:, 2:4]
        u_true = y[:, 2:4]
        e_mask = torch.isfinite(u_true[:, 0])
        r_mask = torch.isfinite(u_true[:, 1])
        expr_acc = float(((u_pred[e_mask, 0] >= 0.45) == (u_true[e_mask, 0] >= 0.5)).float().mean().item())
        refl_acc = float(((u_pred[r_mask, 1] >= 0.45) == (u_true[r_mask, 1] >= 0.5)).float().mean().item())
        combined = va_mae + 0.5 * (1.0 - expr_acc) + 0.5 * (1.0 - refl_acc)
    return {
        "va_mae": round(va_mae, 4),
        "expr_acc": round(expr_acc, 4),
        "refl_acc": round(refl_acc, 4),
        "combined": round(combined, 4),
    }


def _gate_alarm_during_wait(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    # Exam A: Anonymized 12-25 morning (11:06 chat reach=0.65 -> 11:09, 11:20, 11:41 alarms)
    t0 = datetime(2026, 12, 25, 11, 6, 10)
    eng = VACfCEngineV43(weights)
    eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    alarms_a = [
        (3, 0.22, 0.0),
        (14, 0.45, -0.15),
        (35, -0.22, -0.15),
    ]
    v_after_pos = None
    v_after_neg = None
    ai = 0
    fired_a = 0
    first_a = -1
    for m in range(1, 95):
        ts = _fmt(t0, m)
        if ai < len(alarms_a) and m == alarms_a[ai][0]:
            _, pv, pa = alarms_a[ai]
            eng.on_event({"ts": ts, "type": "schedule_reminder", "pulse_v": pv, "pulse_a": pa, "reach_impulse": 0.0})
            p_now = eng.evaluate_raw(ts)
            if ai == 1:
                v_after_pos = float(p_now["valence"])  # type: ignore[arg-type]
            elif ai == 2:
                v_after_neg = float(p_now["valence"])  # type: ignore[arg-type]
            ai += 1
            continue
        p = eng.probe(ts)
        if p["action"] == "expression":
            fired_a += 1
            if first_a < 0:
                first_a = m
            eng.on_event({"ts": ts, "type": "expression_sent", "pulse_v": -0.05, "pulse_a": -0.15, "reach_impulse": 0.30})

    # Also test forced 3-alarm survival BEFORE any expression fires (11:09, 11:20, 11:30 -> check 11:45..12:15)
    eng_3 = VACfCEngineV43(weights)
    eng_3.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_3.on_event({"ts": _fmt(t0, 3), "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_3.on_event({"ts": _fmt(t0, 11), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": -0.15, "reach_impulse": 0.0})
    v_3pos = float(eng_3.evaluate_raw(_fmt(t0, 11))["valence"])  # type: ignore[arg-type]
    eng_3.on_event({"ts": _fmt(t0, 20), "type": "schedule_reminder", "pulse_v": -0.22, "pulse_a": -0.15, "reach_impulse": 0.0})
    v_3neg = float(eng_3.evaluate_raw(_fmt(t0, 20))["valence"])  # type: ignore[arg-type]
    max_u_after_3 = max(float(eng_3.probe(_fmt(t0, m))["expression_urge"]) for m in range(25, 65, 2))  # type: ignore[arg-type]

    # Exam B: Afternoon 13:24 (-0.22, +0.18, reach=0.65) -> 13:42 alarm (-0.22, +0.18)
    t1 = datetime(2026, 12, 25, 13, 24, 0)
    eng_b = VACfCEngineV43(weights)
    eng_b.on_event({"ts": _fmt(t1, 0), "type": "partner_reply", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_b.on_event({"ts": _fmt(t1, 14), "type": "schedule_reminder", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.0})
    max_u_b = max(float(eng_b.probe(_fmt(t1, m))["expression_urge"]) for m in range(18, 60, 2))  # type: ignore[arg-type]

    # Exam C: Group chat interleaved during partner wait
    eng_c = VACfCEngineV43(weights)
    eng_c.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.20, "pulse_a": 0.10, "reach_impulse": 0.65})
    eng_c.on_event({"ts": _fmt(t0, 5), "type": "group_chat", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.0})
    eng_c.on_event({"ts": _fmt(t0, 12), "type": "group_chat", "pulse_v": 0.30, "pulse_a": 0.10, "reach_impulse": 0.0})
    max_u_c = max(float(eng_c.probe(_fmt(t0, m))["expression_urge"]) for m in range(18, 60, 2))  # type: ignore[arg-type]

    va_responsive = (v_3pos > 0.20) and (v_3neg < v_3pos - 0.15)
    passed = (
        1 <= fired_a <= 2
        and first_a is not None
        and 16 <= first_a <= 45
        and max_u_after_3 >= 0.45
        and max_u_b >= 0.45
        and max_u_c >= 0.45
        and va_responsive
    )
    return passed, {
        "morning_fired": fired_a,
        "morning_first_min": first_a,
        "v_3pos": round(v_3pos, 3),
        "v_3neg": round(v_3neg, 3),
        "max_u_after_3alarms": round(max_u_after_3, 3),
        "max_u_afternoon": round(max_u_b, 3),
        "max_u_group_interleave": round(max_u_c, 3),
    }


def _gate_solo_high_reach_share(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 10, 0, 0)
    # Positive: calm -> solo exciting event reach=0.65 -> triggers expression within 35m
    eng_hi = VACfCEngineV43(weights)
    eng_hi.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    eng_hi.on_event({"ts": _fmt(t0, 40), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": 0.40, "reach_impulse": 0.65})
    max_u_hi = max(float(eng_hi.probe(_fmt(t0, 40 + m))["expression_urge"]) for m in range(10, 38, 2))  # type: ignore[arg-type]

    # Negative control 1: calm -> routine alarms reach=0.0 -> zero spurious expression over 12h
    eng_lo = VACfCEngineV43(weights)
    eng_lo.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    spurious_alarm = 0
    for h in range(1, 13):
        eng_lo.on_event({"ts": _fmt(t0, h * 60), "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.10, "reach_impulse": 0.0})
        for dm in (15, 35, 50):
            if eng_lo.probe(_fmt(t0, h * 60 + dm))["action"] == "expression":
                spurious_alarm += 1

    # Negative control 2: high-arousal group_chat (even +0.70/+0.62 or -0.70/+0.62 with reach forced 0) -> zero spurious expression
    max_u_grp = 0.0
    for gpv, gpa in ((0.45, 0.40), (0.70, 0.62), (-0.70, 0.62)):
        eng_grp = VACfCEngineV43(weights)
        eng_grp.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
        eng_grp.on_event({"ts": _fmt(t0, 30), "type": "group_chat", "pulse_v": gpv, "pulse_a": gpa, "reach_impulse": 0.65})
        u_g = max(float(eng_grp.probe(_fmt(t0, 30 + m))["expression_urge"]) for m in range(10, 60, 5))  # type: ignore[arg-type]
        max_u_grp = max(max_u_grp, u_g)

    # Negative & neutral reflections with high sharing urgency must also express (0m & +15m),
    # while negative reflection with urgency=0 stays quiet!
    eng_rneg = VACfCEngineV43(weights)
    eng_rneg.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rneg.on_event({"ts": _fmt(t0, 180), "type": "reflected", "pulse_v": -0.75, "pulse_a": 0.45, "clue_id": "m1", "clue_urgency": 0.72})
    u_rneg_0 = float(eng_rneg.probe(_fmt(t0, 180))["expression_urge"])  # type: ignore[arg-type]
    u_rneg_15 = float(eng_rneg.probe(_fmt(t0, 195))["expression_urge"])  # type: ignore[arg-type]

    eng_rneu = VACfCEngineV43(weights)
    eng_rneu.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rneu.on_event({"ts": _fmt(t0, 90), "type": "reflected", "pulse_v": 0.0, "pulse_a": -0.15, "clue_id": None, "clue_urgency": 0.80})
    u_rneu_0 = float(eng_rneu.probe(_fmt(t0, 90))["expression_urge"])  # type: ignore[arg-type]

    eng_rquiet = VACfCEngineV43(weights)
    eng_rquiet.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rquiet.on_event({"ts": _fmt(t0, 180), "type": "reflected", "pulse_v": -0.75, "pulse_a": 0.45, "clue_id": None, "clue_urgency": 0.0})
    u_rquiet = max(
        float(eng_rquiet.probe(_fmt(t0, 180))["expression_urge"]),  # type: ignore[arg-type]
        float(eng_rquiet.probe(_fmt(t0, 195))["expression_urge"]),  # type: ignore[arg-type]
    )

    passed = (
        max_u_hi >= 0.45
        and spurious_alarm == 0
        and max_u_grp < 0.30
        and u_rneg_0 >= 0.55
        and u_rneg_15 >= 0.55
        and u_rneu_0 >= 0.55
        and u_rquiet < 0.25
    )
    return passed, {
        "max_u_solo_share": round(max_u_hi, 3),
        "spurious_routine_alarms": spurious_alarm,
        "max_u_group_chat": round(max_u_grp, 3),
        "refl_neg_0m": round(u_rneg_0, 3),
        "refl_neg_15m": round(u_rneg_15, 3),
        "refl_neu_0m": round(u_rneu_0, 3),
        "refl_neg_quiet": round(u_rquiet, 3),
    }


def _gate_same_va_contrast(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 14, 0, 0)
    results = {}
    for label, rc in (("goodnight", 0.0), ("question", 0.65)):
        eng = VACfCEngineV43(weights)
        eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.10, "reach_impulse": 0.0})
        eng.on_event({"ts": _fmt(t0, 5), "type": "partner_reply", "pulse_v": 0.35, "pulse_a": 0.15, "reach_impulse": rc})
        results[label] = float(eng.probe(_fmt(t0, 35))["expression_urge"])  # type: ignore[arg-type]

    # Cold-start neutral (0, 0) contrast: self_emotional_hook(0, 0, reach=1.0) vs partner_reply(0, 0, reach=0.0)
    for label, et, rc in (("cold_neutral_quiet", "partner_reply", 0.0), ("cold_neutral_hook", "self_emotional_hook", 1.0)):
        eng = VACfCEngineV43(weights)
        eng.on_event({"ts": _fmt(t0, 0), "type": et, "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": rc})
        results[label] = float(eng.probe(_fmt(t0, 25))["expression_urge"])  # type: ignore[arg-type]

    # Reconnect after wait -> new urgent hook 10m later MUST absorb V/A and fire expression!
    eng_rh = VACfCEngineV43(weights)
    eng_rh.on_event({"ts": _fmt(t0, 0), "type": "self_emotional_hook", "pulse_v": 0.10, "pulse_a": 0.20, "reach_impulse": 0.65})
    eng_rh.on_event({"ts": _fmt(t0, 50), "type": "partner_reply", "pulse_v": 0.25, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rh.on_event({"ts": _fmt(t0, 60), "type": "self_emotional_hook", "pulse_v": 0.05, "pulse_a": 0.25, "reach_impulse": 1.0})
    results["rehook_after_reconnect"] = float(eng_rh.probe(_fmt(t0, 85))["expression_urge"])  # type: ignore[arg-type]

    passed = (
        results["goodnight"] < 0.25
        and results["question"] > 0.65
        and results["cold_neutral_quiet"] < 0.20
        and results["cold_neutral_hook"] > 0.65
        and results["rehook_after_reconnect"] > 0.65
    )
    return passed, {k: round(v, 3) for k, v in results.items()}


def _gate_anti_spam_48h(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 11, 0, 0)
    eng = VACfCEngineV43(weights)
    eng.on_event({"ts": _fmt(t0, 0), "type": "self_emotional_hook", "pulse_v": -0.22, "pulse_a": 0.45, "reach_impulse": 1.0})
    sends = 0
    last_alarm = 0
    for m in range(5, 48 * 60 + 1, 5):
        ts = _fmt(t0, m)
        p = eng.probe(ts)
        if p["action"] == "expression":
            sends += 1
            eng.on_event({"ts": ts, "type": "expression_sent", "pulse_v": -0.10, "pulse_a": -0.18, "reach_impulse": 0.30})
            continue
        hour = (t0 + timedelta(minutes=m)).hour
        if 8 <= hour < 23 and m - last_alarm >= 60:
            last_alarm = m
            eng.on_event({"ts": ts, "type": "schedule_reminder", "pulse_v": 0.12, "pulse_a": 0.0, "reach_impulse": 0.0})
    end_u = float(eng.probe(_fmt(t0, 48 * 60))["expression_urge"])  # type: ignore[arg-type]
    passed = 1 <= sends <= 4 and end_u < 0.40
    return passed, {"sends_48h": sends, "end_u_expr": round(end_u, 3)}


def _gate_dynamic_adapter(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 11, 0, 0)
    eng = VACfCEngineV43(weights)
    eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.15, "pulse_a": 0.10, "reach_impulse": 0.30})
    anchor_mild = eng.dump_state()
    probe_ts = _fmt(t0, 30)
    base_u = float(eng.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]

    # Minimal replay anchor: goodnight stays quiet
    eng_gn = VACfCEngineV43(weights)
    eng_gn.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.25, "pulse_a": -0.10, "reach_impulse": 0.0})
    replay = [{"origin": {"ts": _fmt(t0, 30), "anchor": eng_gn.dump_state()}, "target": {"expression": 0.02}, "weight": 1.0}]

    chaser_ex = [{"origin": {"ts": probe_ts, "anchor": anchor_mild}, "target": {"expression": 0.85}, "weight": 1.2}] * 6
    shy_ex = [{"origin": {"ts": _fmt(t0, 30), "anchor": anchor_mild}, "target": {"expression": 0.05}, "weight": 1.2}] * 6

    # Also test a higher-wait anchor for shy persona so base_u is high enough to drop
    eng_hi = VACfCEngineV43(weights)
    eng_hi.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.15, "pulse_a": 0.15, "reach_impulse": 0.65})
    anchor_hi = eng_hi.dump_state()
    base_u_hi = float(eng_hi.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]
    shy_ex = [{"origin": {"ts": probe_ts, "anchor": anchor_hi}, "target": {"expression": 0.10}, "weight": 1.2}] * 6

    res_chase = train_local_adapter(weights, chaser_ex, replay, steps=60, lr=0.05)
    res_shy = train_local_adapter(weights, shy_ex, replay, steps=60, lr=0.05)

    eng_c = VACfCEngineV43(weights)
    eng_c.set_dream_adapter(res_chase["delta"])
    eng_c.load_state(anchor_mild)
    u_chase = float(eng_c.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]

    eng_s = VACfCEngineV43(weights)
    eng_s.set_dream_adapter(res_shy["delta"])
    eng_s.load_state(anchor_hi)
    u_shy = float(eng_s.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]

    # Verify adapted chaser STILL respects 48h anti-spam
    from v4_3.adapter import apply_adapter_to_weights

    spam_ok_c, spam_det_c = _gate_anti_spam_48h(apply_adapter_to_weights(weights, res_chase["delta"]))
    passed = (
        res_chase["accepted"]
        and res_shy["accepted"]
        and (u_chase - base_u) >= 0.08
        and (base_u_hi - u_shy) >= 0.08
        and spam_det_c["sends_48h"] <= 5
    )
    return passed, {
        "base_u_mild": round(base_u, 3),
        "chaser_u_mild": round(u_chase, 3),
        "base_u_hi": round(base_u_hi, 3),
        "shy_u_hi": round(u_shy, 3),
        "chaser_48h_sends": spam_det_c["sends_48h"],
    }


def evaluate_weights_v43(weights_source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(weights_source, (str, Path)):
        weights = json.loads(Path(weights_source).read_text(encoding="utf8"))
    else:
        weights = weights_source

    net = VACfCV43Net(
        hidden_dim=int(weights["hidden_dim"]),
        backbone_units=int(weights["backbone_units"]),
        head_dim=int(weights["head_dim"]),
    )
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in weights["weights"].items()})
    val_batch = pack_v43(build_v43_trajectories("val", seed=29))[0]
    test_batch = pack_v43(build_v43_trajectories("test", seed=41))[0]
    val_m = eval_split_metrics(net, val_batch)
    test_m = eval_split_metrics(net, test_batch)

    g_acc = (
        test_m["va_mae"] < 0.12
        and test_m["expr_acc"] >= 0.90
        and test_m["refl_acc"] >= 0.90
        and abs(test_m["va_mae"] - val_m["va_mae"]) < 0.04
    )
    g_aw, d_aw = _gate_alarm_during_wait(weights)
    g_solo, d_solo = _gate_solo_high_reach_share(weights)
    g_con, d_con = _gate_same_va_contrast(weights)
    g_spam, d_spam = _gate_anti_spam_48h(weights)
    g_adp, d_adp = _gate_dynamic_adapter(weights)

    gates = {
        "test_accuracy": g_acc,
        "alarm_during_wait": g_aw,
        "solo_high_reach_share": g_solo,
        "same_va_contrast": g_con,
        "anti_spam_48h": g_spam,
        "dynamic_adapter_personalization": g_adp,
    }
    return {
        "architecture": {
            "hidden_dim": int(weights["hidden_dim"]),
            "backbone_units": int(weights["backbone_units"]),
            "head_dim": int(weights["head_dim"]),
            "total_params": sum(p.numel() for p in net.parameters()),
        },
        "val_metrics": val_m,
        "test_metrics": test_m,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "gate_details": {
            "test_accuracy": {"val": val_m, "test": test_m},
            "alarm_during_wait": d_aw,
            "solo_high_reach_share": d_solo,
            "same_va_contrast": d_con,
            "anti_spam_48h": d_spam,
            "dynamic_adapter_personalization": d_adp,
        },
    }


if __name__ == "__main__":
    wp = Path(__file__).resolve().parent / "weights" / "va_cfc_v4_3_weights.json"
    print(json.dumps(evaluate_weights_v43(wp), indent=2, ensure_ascii=False))
