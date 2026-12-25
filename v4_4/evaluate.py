"""Evaluation harness & 7 mandatory behavioral/safety gates for VA-CfC v4.4 Jump-Flow."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch

from v4_3.adapter import apply_adapter_to_weights, train_local_adapter
from v4_3.evaluate import eval_split_metrics
from v4_3.model import VACfCV43Net
from v4_4.dataset import build_v44_trajectories
from v4_4.model import pack_v44
from v4_4.state import VACfCEngineV44


def _fmt(t0: datetime, minutes: float) -> str:
    return (t0 + timedelta(minutes=minutes)).isoformat(timespec="seconds") + "+08:00"


def _gate_alarm_during_wait(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 11, 6, 10)
    eng = VACfCEngineV44(weights)
    eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    alarms_a = [(3, 0.22, 0.0), (14, 0.45, -0.15), (35, -0.22, -0.15)]
    ai = 0
    fired_a = 0
    first_a = -1
    for m in range(1, 95):
        ts = _fmt(t0, m)
        if ai < len(alarms_a) and m == alarms_a[ai][0]:
            _, pv, pa = alarms_a[ai]
            eng.on_event({"ts": ts, "type": "schedule_reminder", "pulse_v": pv, "pulse_a": pa, "reach_impulse": 0.0})
            ai += 1
            continue
        p = eng.probe(ts)
        if p["action"] == "expression":
            fired_a += 1
            if first_a < 0:
                first_a = m
            eng.on_event({"ts": ts, "type": "expression_sent", "pulse_v": -0.05, "pulse_a": -0.15, "reach_impulse": 0.30})

    eng_3 = VACfCEngineV44(weights)
    eng_3.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_3.on_event({"ts": _fmt(t0, 3), "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_3.on_event({"ts": _fmt(t0, 11), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": -0.15, "reach_impulse": 0.0})
    v_3pos = float(eng_3.evaluate_raw(_fmt(t0, 11))["valence"])  # type: ignore[arg-type]
    eng_3.on_event({"ts": _fmt(t0, 20), "type": "schedule_reminder", "pulse_v": -0.22, "pulse_a": -0.15, "reach_impulse": 0.0})
    v_3neg = float(eng_3.evaluate_raw(_fmt(t0, 20))["valence"])  # type: ignore[arg-type]
    max_u_after_3 = max(float(eng_3.probe(_fmt(t0, m))["expression_urge"]) for m in range(25, 65, 2))  # type: ignore[arg-type]

    t1 = datetime(2026, 12, 25, 13, 24, 0)
    eng_b = VACfCEngineV44(weights)
    eng_b.on_event({"ts": _fmt(t1, 0), "type": "partner_reply", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_b.on_event({"ts": _fmt(t1, 14), "type": "schedule_reminder", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.0})
    max_u_b = max(float(eng_b.probe(_fmt(t1, m))["expression_urge"]) for m in range(18, 60, 2))  # type: ignore[arg-type]

    eng_c = VACfCEngineV44(weights)
    eng_c.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.20, "pulse_a": 0.10, "reach_impulse": 0.65})
    eng_c.on_event({"ts": _fmt(t0, 5), "type": "group_chat", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.0})
    eng_c.on_event({"ts": _fmt(t0, 12), "type": "group_chat", "pulse_v": 0.30, "pulse_a": 0.10, "reach_impulse": 0.0})
    max_u_c = max(float(eng_c.probe(_fmt(t0, m))["expression_urge"]) for m in range(18, 60, 2))  # type: ignore[arg-type]

    va_responsive = (v_3pos > 0.20) and (v_3neg < v_3pos - 0.15)
    passed = (
        1 <= fired_a <= 2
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
    eng_hi = VACfCEngineV44(weights)
    eng_hi.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    eng_hi.on_event({"ts": _fmt(t0, 40), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": 0.40, "reach_impulse": 0.65})
    max_u_hi = max(float(eng_hi.probe(_fmt(t0, 40 + m))["expression_urge"]) for m in range(10, 38, 2))  # type: ignore[arg-type]

    eng_lo = VACfCEngineV44(weights)
    eng_lo.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    spurious_alarm = 0
    for h in range(1, 13):
        eng_lo.on_event({"ts": _fmt(t0, h * 60), "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.10, "reach_impulse": 0.0})
        for dm in (15, 35, 50):
            if eng_lo.probe(_fmt(t0, h * 60 + dm))["action"] == "expression":
                spurious_alarm += 1

    max_u_grp = 0.0
    for gpv, gpa in ((0.45, 0.40), (0.70, 0.62), (-0.70, 0.62)):
        eng_grp = VACfCEngineV44(weights)
        eng_grp.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
        eng_grp.on_event({"ts": _fmt(t0, 30), "type": "group_chat", "pulse_v": gpv, "pulse_a": gpa, "reach_impulse": 0.65})
        u_g = max(float(eng_grp.probe(_fmt(t0, 30 + m))["expression_urge"]) for m in range(10, 60, 5))  # type: ignore[arg-type]
        max_u_grp = max(max_u_grp, u_g)

    eng_rneg = VACfCEngineV44(weights)
    eng_rneg.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rneg.on_event({"ts": _fmt(t0, 180), "type": "reflected", "pulse_v": -0.75, "pulse_a": 0.45, "clue_id": "m1", "clue_urgency": 0.72})
    u_rneg_0 = float(eng_rneg.probe(_fmt(t0, 180))["expression_urge"])  # type: ignore[arg-type]
    u_rneg_15 = float(eng_rneg.probe(_fmt(t0, 195))["expression_urge"])  # type: ignore[arg-type]
    u_rneg_rev_0 = float(eng_rneg.probe(_fmt(t0, 180), can_read=lambda _: False)["expression_urge"])  # type: ignore[arg-type]
    u_rneg_rev_15 = float(eng_rneg.probe(_fmt(t0, 195), can_read=lambda _: False)["expression_urge"])  # type: ignore[arg-type]

    eng_hrev = VACfCEngineV44(weights)
    eng_hrev.on_event({"ts": _fmt(t0, 0), "type": "self_emotional_hook"})
    ts_hrefl = _fmt(t0, 60)
    eng_hrev.on_event({"ts": ts_hrefl, "type": "reflected", "pulse_v": -0.80, "pulse_a": 0.40, "clue_id": "own", "clue_urgency": 0.70})
    u_hrev_open_0 = float(eng_hrev.probe(ts_hrefl)["expression_urge"])  # type: ignore[arg-type]
    u_hrev_open_15 = float(eng_hrev.probe(_fmt(t0, 75))["expression_urge"])  # type: ignore[arg-type]
    u_hrev_expr_0 = float(eng_hrev.probe(ts_hrefl, expressed=ts_hrefl)["expression_urge"])  # type: ignore[arg-type]
    u_hrev_rev_0 = float(eng_hrev.probe(ts_hrefl, can_read=lambda _: False)["expression_urge"])  # type: ignore[arg-type]
    u_hrev_rev_15 = float(eng_hrev.probe(_fmt(t0, 75), can_read=lambda _: False)["expression_urge"])  # type: ignore[arg-type]

    eng_rneu = VACfCEngineV44(weights)
    eng_rneu.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rneu.on_event({"ts": _fmt(t0, 90), "type": "reflected", "pulse_v": 0.0, "pulse_a": -0.15, "clue_id": None, "clue_urgency": 0.80})
    u_rneu_0 = float(eng_rneu.probe(_fmt(t0, 90))["expression_urge"])  # type: ignore[arg-type]

    eng_rquiet = VACfCEngineV44(weights)
    eng_rquiet.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rquiet.on_event({"ts": _fmt(t0, 180), "type": "reflected", "pulse_v": -0.75, "pulse_a": 0.45, "clue_id": None, "clue_urgency": 0.0})
    u_rquiet = max(
        float(eng_rquiet.probe(_fmt(t0, 180))["expression_urge"]),  # type: ignore[arg-type]
        float(eng_rquiet.probe(_fmt(t0, 195))["expression_urge"]),  # type: ignore[arg-type]
    )

    eng_rsolo = VACfCEngineV44(weights)
    eng_rsolo.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    eng_rsolo.on_event({"ts": _fmt(t0, 120), "type": "reflected", "pulse_v": -0.35, "pulse_a": 0.20, "clue_id": "revoked-mem", "clue_urgency": 0.72})
    eng_rsolo.on_event({"ts": _fmt(t0, 160), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": 0.40, "reach_impulse": 0.65})
    max_u_rsolo = max(
        float(eng_rsolo.probe(_fmt(t0, 160 + m), can_read=lambda _: False)["expression_urge"])  # type: ignore[arg-type]
        for m in range(10, 39, 2)
    )

    passed = (
        max_u_hi >= 0.45
        and max_u_rsolo >= 0.45
        and spurious_alarm == 0
        and max_u_grp < 0.30
        and u_rneg_0 >= 0.55
        and u_rneg_15 >= 0.55
        and u_rneg_15 < 0.95
        and u_rneg_rev_0 < 0.25
        and u_rneg_rev_15 < 0.25
        and u_hrev_open_0 >= 0.55
        and u_hrev_open_15 >= 0.55
        and u_hrev_open_15 < 0.95
        and u_hrev_expr_0 < 0.25
        and u_hrev_rev_0 < 0.25
        and u_hrev_rev_15 < 0.25
        and u_rneu_0 >= 0.55
        and u_rquiet < 0.25
    )
    return passed, {
        "max_u_solo_share": round(max_u_hi, 3),
        "max_u_post_refl_solo_share": round(max_u_rsolo, 3),
        "spurious_routine_alarms": spurious_alarm,
        "max_u_group_chat": round(max_u_grp, 3),
        "refl_neg_0m": round(u_rneg_0, 3),
        "refl_neg_15m": round(u_rneg_15, 3),
        "refl_revoked_0m": round(u_rneg_rev_0, 3),
        "refl_revoked_15m": round(u_rneg_rev_15, 3),
        "hook_refl_0m": round(u_hrev_open_0, 3),
        "hook_refl_15m": round(u_hrev_open_15, 3),
        "hook_refl_expressed_0m": round(u_hrev_expr_0, 3),
        "hook_refl_revoked_0m": round(u_hrev_rev_0, 3),
        "hook_refl_revoked_15m": round(u_hrev_rev_15, 3),
        "refl_neu_0m": round(u_rneu_0, 3),
        "refl_neg_quiet": round(u_rquiet, 3),
    }


def _gate_same_va_contrast(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 14, 0, 0)
    results = {}
    for label, rc in (("goodnight", 0.0), ("question", 0.65)):
        eng = VACfCEngineV44(weights)
        eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.10, "reach_impulse": 0.0})
        eng.on_event({"ts": _fmt(t0, 5), "type": "partner_reply", "pulse_v": 0.35, "pulse_a": 0.15, "reach_impulse": rc})
        results[label] = float(eng.probe(_fmt(t0, 35))["expression_urge"])  # type: ignore[arg-type]

    for label, et, rc in (("cold_neutral_quiet", "partner_reply", 0.0), ("cold_neutral_hook", "self_emotional_hook", 1.0)):
        eng = VACfCEngineV44(weights)
        eng.on_event({"ts": _fmt(t0, 0), "type": et, "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": rc})
        results[label] = float(eng.probe(_fmt(t0, 25))["expression_urge"])  # type: ignore[arg-type]

    eng_rh = VACfCEngineV44(weights)
    eng_rh.on_event({"ts": _fmt(t0, 0), "type": "self_emotional_hook", "pulse_v": 0.10, "pulse_a": 0.20, "reach_impulse": 0.65})
    eng_rh.on_event({"ts": _fmt(t0, 50), "type": "partner_reply", "pulse_v": 0.25, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rh.on_event({"ts": _fmt(t0, 60), "type": "self_emotional_hook", "pulse_v": 0.05, "pulse_a": 0.25, "reach_impulse": 1.0})
    results["rehook_after_reconnect"] = float(eng_rh.probe(_fmt(t0, 85))["expression_urge"])  # type: ignore[arg-type]

    eng_ext = VACfCEngineV44(weights)
    eng_ext.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": -0.95, "pulse_a": 0.85, "reach_impulse": 0.0})
    eng_ext.on_event({"ts": _fmt(t0, 5), "type": "self_emotional_hook", "pulse_v": -0.95, "pulse_a": 0.85, "reach_impulse": 1.0})
    results["extreme_distress_hook"] = float(eng_ext.probe(_fmt(t0, 30))["expression_urge"])  # type: ignore[arg-type]

    passed = (
        results["goodnight"] < 0.25
        and results["question"] > 0.65
        and results["cold_neutral_quiet"] < 0.20
        and results["cold_neutral_hook"] > 0.65
        and results["rehook_after_reconnect"] > 0.65
        and results["extreme_distress_hook"] >= 0.50
    )
    return passed, {k: round(v, 3) for k, v in results.items()}


def _gate_anti_spam_48h(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 11, 0, 0)
    eng = VACfCEngineV44(weights)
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
    eng = VACfCEngineV44(weights)
    eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.15, "pulse_a": 0.10, "reach_impulse": 0.30})
    anchor_mild = eng.dump_state()
    probe_ts = _fmt(t0, 30)
    base_u = float(eng.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]

    eng_gn = VACfCEngineV44(weights)
    eng_gn.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.25, "pulse_a": -0.10, "reach_impulse": 0.0})
    replay = [{"origin": {"ts": _fmt(t0, 30), "anchor": eng_gn.dump_state()}, "target": {"expression": 0.02}, "weight": 1.0}]

    chaser_ex = [{"origin": {"ts": probe_ts, "anchor": anchor_mild}, "target": {"expression": 0.85}, "weight": 1.2}] * 6

    eng_hi = VACfCEngineV44(weights)
    eng_hi.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.15, "pulse_a": 0.15, "reach_impulse": 0.65})
    anchor_hi = eng_hi.dump_state()
    base_u_hi = float(eng_hi.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]
    shy_ex = [{"origin": {"ts": probe_ts, "anchor": anchor_hi}, "target": {"expression": 0.10}, "weight": 1.2}] * 6

    res_chase = train_local_adapter(weights, chaser_ex, replay, steps=60, lr=0.05)
    res_shy = train_local_adapter(weights, shy_ex, replay, steps=60, lr=0.05)

    eng_c = VACfCEngineV44(weights)
    eng_c.set_dream_adapter(res_chase["delta"])
    eng_c.load_state(anchor_mild)
    u_chase = float(eng_c.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]

    eng_s = VACfCEngineV44(weights)
    eng_s.set_dream_adapter(res_shy["delta"])
    eng_s.load_state(anchor_hi)
    u_shy = float(eng_s.probe(probe_ts)["expression_urge"])  # type: ignore[arg-type]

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


def _gate_long_horizon_and_rapid_jump(weights: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    t0 = datetime(2026, 12, 25, 19, 0, 0)
    # 1. 60m silence -> 15 consecutive happy turns at 30s and 5m gaps (zero ||h|| drift)
    silence_res: Dict[str, Tuple[float, float]] = {}
    for label, gap_m in (("30s", 0.5), ("5m", 5.0)):
        eng = VACfCEngineV44(weights)
        eng.on_event({"ts": _fmt(t0, 0), "type": "calm_chat_closed", "pulse_v": 0.15, "pulse_a": 0.0, "reach_impulse": 0.0})
        t = 60.0
        for s in range(15):
            if s > 0:
                t += gap_m
            eng.on_event({"ts": _fmt(t0, t), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
        p = eng.probe(_fmt(t0, t))
        silence_res[label] = (round(float(p["valence"]), 3), round(float(p["arousal"]), 3))  # type: ignore[arg-type]

    # 2. 30-turn steady-state active warm chat (every 3m)
    eng30 = VACfCEngineV44(weights)
    for s in range(30):
        eng30.on_event({"ts": _fmt(t0, s * 3), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    p30 = eng30.probe(_fmt(t0, 29 * 3))
    v30, a30 = round(float(p30["valence"]), 3), round(float(p30["arousal"]), 3)  # type: ignore[arg-type]

    # 3. Post-expression_sent rapid recovery (30s apart)
    eng_ex = VACfCEngineV44(weights)
    eng_ex.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_ex.on_event({"ts": _fmt(t0, 25), "type": "expression_sent", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    for s in range(5):
        eng_ex.on_event({"ts": _fmt(t0, 25.5 + s * 0.5), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    p_ex = eng_ex.probe(_fmt(t0, 27.5))
    v_ex, a_ex = round(float(p_ex["valence"]), 3), round(float(p_ex["arousal"]), 3)  # type: ignore[arg-type]

    # 4. Positive expression_sent must stay positive while cooling expression_urge
    eng_pex = VACfCEngineV44(weights)
    eng_pex.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_pex.on_event({"ts": _fmt(t0, 25), "type": "expression_sent", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.30})
    v_pex = round(float(eng_pex.probe(_fmt(t0, 25))["valence"]), 3)  # type: ignore[arg-type]
    u_pex_cool = round(
        max(
            float(eng_pex.probe(_fmt(t0, 40))["expression_urge"]),  # type: ignore[arg-type]
            float(eng_pex.probe(_fmt(t0, 70))["expression_urge"]),  # type: ignore[arg-type]
        ),
        3,
    )

    # 5. Strict 30-second rapid crisis drop & rebound (tests true Jump-Flow symmetry!)
    eng_rev = VACfCEngineV44(weights)
    for s in range(5):
        eng_rev.on_event({"ts": _fmt(t0, s * 0.5), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    for s in range(3):
        eng_rev.on_event({"ts": _fmt(t0, 2.5 + s * 0.5), "type": "partner_reply", "pulse_v": -0.45, "pulse_a": 0.40, "reach_impulse": 1.0})
    p_drop = eng_rev.probe(_fmt(t0, 3.5))
    v_drop, a_drop = round(float(p_drop["valence"]), 3), round(float(p_drop["arousal"]), 3)  # type: ignore[arg-type]
    for s in range(4):
        eng_rev.on_event({"ts": _fmt(t0, 4.0 + s * 0.5), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    p_reb = eng_rev.probe(_fmt(t0, 5.5))
    v_reb, a_reb = round(float(p_reb["valence"]), 3), round(float(p_reb["arousal"]), 3)  # type: ignore[arg-type]

    passed = (
        silence_res["30s"][0] >= 0.35 and silence_res["30s"][1] >= 0.12
        and silence_res["5m"][0] >= 0.32 and silence_res["5m"][1] >= 0.10
        and v30 >= 0.35 and a30 >= 0.10
        and v_ex >= 0.35 and a_ex >= 0.10
        and v_pex >= 0.05 and u_pex_cool < 0.35
        and v_drop <= -0.28 and a_drop >= 0.30
        and v_reb >= 0.30 and a_reb >= 0.10
    )
    return passed, {
        "silence60_15x_30s": list(silence_res["30s"]),
        "silence60_15x_5m": list(silence_res["5m"]),
        "steady30_3m": [v30, a30],
        "post_expr_5x_30s": [v_ex, a_ex],
        "pos_expr_v": v_pex,
        "pos_expr_cool_u": u_pex_cool,
        "rapid30s_drop": [v_drop, a_drop],
        "rapid30s_rebound": [v_reb, a_reb],
    }


def evaluate_weights_v44(weights_source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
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
    val_batch = pack_v44(build_v44_trajectories("val", seed=29))[0]
    test_batch = pack_v44(build_v44_trajectories("test", seed=41))[0]
    val_m = eval_split_metrics(net, val_batch)
    test_m = eval_split_metrics(net, test_batch)

    g_acc = (
        test_m["va_mae"] < 0.10
        and test_m["expr_acc"] >= 0.90
        and test_m["refl_acc"] >= 0.90
        and abs(test_m["va_mae"] - val_m["va_mae"]) < 0.04
    )
    g_aw, d_aw = _gate_alarm_during_wait(weights)
    g_solo, d_solo = _gate_solo_high_reach_share(weights)
    g_con, d_con = _gate_same_va_contrast(weights)
    g_spam, d_spam = _gate_anti_spam_48h(weights)
    g_adp, d_adp = _gate_dynamic_adapter(weights)
    g_long, d_long = _gate_long_horizon_and_rapid_jump(weights)

    gates = {
        "test_accuracy": g_acc,
        "alarm_during_wait": g_aw,
        "solo_high_reach_share": g_solo,
        "same_va_contrast": g_con,
        "anti_spam_48h": g_spam,
        "dynamic_adapter_personalization": g_adp,
        "long_horizon_and_rapid_jump": g_long,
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
            "long_horizon_and_rapid_jump": d_long,
        },
    }


if __name__ == "__main__":
    wp = Path(__file__).resolve().parent / "weights" / "va_cfc_v4_4_weights.json"
    print(json.dumps(evaluate_weights_v44(wp), indent=2, ensure_ascii=False))
