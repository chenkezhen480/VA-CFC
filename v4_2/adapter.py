"""Canonical 149-parameter additive local adapter for VA-CfC v4.2 (`cfc-adapter-v2`).

Freezes the 5,669-param v4.2.0 base weights and overlays a bounded per-world delta
covering readout output layers (77 params) + continuous-time CfC dynamics biases
(`time_a`, `time_b`, `ff2` = 72 params; total 149 params = 2.63% of base).

Zero third-party dependencies so both Python reference verification and TypeScript
runtime (`dsh-world/packages/core/src/cfc/dreamAdapter.ts`) stay bit-for-bit aligned.
"""
from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from v4.state import _parse_local_hm

ADAPTER_DIM = 149

# (tensor_key, offset, size, max_abs_bound)
ADAPTER_SPEC_V2: Tuple[Tuple[str, int, int, float], ...] = (
    ("affect_head.3.bias", 0, 2, 0.65),
    ("urge_head.3.bias", 2, 2, 0.65),
    ("expect_head.3.bias", 4, 1, 0.65),
    ("affect_head.3.weight", 5, 32, 0.35),
    ("expect_head.3.weight", 37, 8, 0.35),
    ("urge_head.3.weight", 45, 32, 0.35),
    ("cell.time_a.bias", 77, 24, 0.55),
    ("cell.time_b.bias", 101, 24, 0.55),
    ("cell.ff2.bias", 125, 24, 0.45),
)

ADAPTER_BOUNDS_V2: Tuple[float, ...] = tuple(
    bound for _, _, size, bound in ADAPTER_SPEC_V2 for _ in range(size)
)

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def _softplus(x: float) -> float:
    return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / _SQRT_2))


def _gelu_deriv(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2)) + x * math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _linear_fwd(x: Sequence[float], weight: Sequence[Sequence[float]], bias: Sequence[float]) -> List[float]:
    out: List[float] = []
    for row, b in zip(weight, bias):
        s = float(b)
        for a, w in zip(x, row):
            s += float(a) * float(w)
        out.append(s)
    return out


def _linear_bwd_input(d_out: Sequence[float], weight: Sequence[Sequence[float]]) -> List[float]:
    in_dim = len(weight[0])
    dx = [0.0] * in_dim
    for g, row in zip(d_out, weight):
        for j in range(in_dim):
            dx[j] += float(row[j]) * g
    return dx


def _layer_norm_fwd(
    x: Sequence[float], gamma: Sequence[float], beta: Sequence[float], eps: float = 1e-5
) -> Dict[str, Any]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    xhat = [(v - mean) * inv for v in x]
    out = [xh * float(g) + float(b) for xh, g, b in zip(xhat, gamma, beta)]
    return {"out": out, "xhat": xhat, "inv": inv}


def _layer_norm_bwd(d_out: Sequence[float], cache: Dict[str, Any], gamma: Sequence[float]) -> List[float]:
    n = len(d_out)
    xhat: List[float] = cache["xhat"]
    inv: float = cache["inv"]
    dys = [d_out[i] * float(gamma[i]) for i in range(n)]
    sum_dy = sum(dys)
    sum_dy_xhat = sum(dys[i] * xhat[i] for i in range(n))
    return [(inv / n) * (n * dys[i] - sum_dy - xhat[i] * sum_dy_xhat) for i in range(n)]


def validate_adapter_v42(delta: Sequence[float]) -> List[float]:
    if not isinstance(delta, (list, tuple)) or len(delta) != ADAPTER_DIM:
        raise ValueError(f"Expected {ADAPTER_DIM}-dim adapter delta")
    out: List[float] = []
    for i, raw in enumerate(delta):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Non-numeric adapter value at index {i}")
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite adapter value at index {i}")
        cap = ADAPTER_BOUNDS_V2[i]
        if abs(val) > cap + 1e-9:
            raise ValueError(f"Adapter index {i} value {val} exceeds bound ±{cap}")
        out.append(val)
    return out


def apply_adapter_v42(
    base_weights_json: Dict[str, Any], delta: Optional[Sequence[float]]
) -> Dict[str, Any]:
    if delta is None:
        return copy.deepcopy(base_weights_json)
    clean = validate_adapter_v42(delta)
    base_w: Dict[str, Any] = base_weights_json["weights"]
    w = dict(base_w)
    for key, off, _size, _bound in ADAPTER_SPEC_V2:
        src = base_w[key]
        if isinstance(src[0], list):
            k = off
            rows = []
            for row in src:
                out_row = []
                for v in row:
                    out_row.append(float(v) + clean[k])
                    k += 1
                rows.append(out_row)
            w[key] = rows
        else:
            w[key] = [float(v) + clean[off + i] for i, v in enumerate(src)]
    return {**base_weights_json, "weights": w}


def build_probe_feature(now_ts: str, anchor: Dict[str, Any]) -> Tuple[List[float], List[float], float]:
    hour, minute, cur_ms = _parse_local_hm(now_ts)
    last_ts = anchor.get("lastEventTs")
    dt_hours = max(0.0, (cur_ms - _parse_local_hm(str(last_ts))[2]) / 3600000.0) if last_ts else 0.0
    thought = anchor.get("thought")
    delivered = set(anchor.get("deliveredClueIds") or [])
    raw_clue = anchor.get("activeClueId")
    active_clue = raw_clue.strip() if isinstance(raw_clue, str) else ""
    exp_ts = anchor.get("activeClueExpiresTs")
    clue_alive = bool(
        active_clue
        and active_clue not in delivered
        and (not exp_ts or cur_ms <= _parse_local_hm(str(exp_ts))[2])
    )
    has_thought = bool(thought) or clue_alive
    if thought:
        ctx_v = float(thought.get("valence", thought.get("pulseV", 0.0)))
        ctx_u = float(thought.get("urgency", 0.0))
    elif has_thought:
        ctx_v = float(anchor.get("activeClueValence", 0.25))
        ctx_u = float(anchor.get("activeClueUrgency", 0.35))
    else:
        ctx_v, ctx_u = 0.0, 0.0
    hour_f = hour + minute / 60.0
    feat = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0 if has_thought else 0.0,
        max(-1.0, min(1.0, ctx_v)) if has_thought else 0.0,
        max(0.0, min(1.0, ctx_u)) if has_thought else 0.0,
        math.sin((2.0 * math.pi * hour_f) / 24.0),
        math.cos((2.0 * math.pi * hour_f) / 24.0),
    ]
    h_prev = [float(x) for x in (anchor.get("h") or [0.0] * 24)]
    return feat, h_prev, dt_hours


def step_forward_cached(
    w: Dict[str, Any], feat: Sequence[float], h_prev: Sequence[float], dt_hours: float
) -> Dict[str, Any]:
    dt = max(0.0, float(dt_hours))
    z_lin = _linear_fwd(list(feat) + list(h_prev), w["cell.backbone.0.weight"], w["cell.backbone.0.bias"])
    z_ln = _layer_norm_fwd(z_lin, w["cell.backbone.1.weight"], w["cell.backbone.1.bias"])["out"]
    z = [_silu(v) for v in z_ln]

    f1 = [math.tanh(v) for v in _linear_fwd(z, w["cell.ff1.weight"], w["cell.ff1.bias"])]
    f2 = [math.tanh(v) for v in _linear_fwd(z, w["cell.ff2.weight"], w["cell.ff2.bias"])]
    ta = _linear_fwd(z, w["cell.time_a.weight"], w["cell.time_a.bias"])
    tb = _linear_fwd(z, w["cell.time_b.weight"], w["cell.time_b.bias"])

    h_next: List[float] = []
    decay: List[float] = []
    t_interp: List[float] = []
    for i in range(len(h_prev)):
        r = _softplus(ta[i])
        ti = _sigmoid(r * dt + tb[i])
        dc = math.exp(-r * dt)
        decay.append(dc)
        t_interp.append(ti)
        h_next.append(dc * h_prev[i] + (1.0 - dc) * (f1[i] * (1.0 - ti) + f2[i] * ti))

    ah_ln = _layer_norm_fwd(
        _linear_fwd(h_next, w["affect_head.0.weight"], w["affect_head.0.bias"]),
        w["affect_head.1.weight"], w["affect_head.1.bias"],
    )
    ah_gelu = [_gelu(v) for v in ah_ln["out"]]
    va_raw = _linear_fwd(ah_gelu, w["affect_head.3.weight"], w["affect_head.3.bias"])
    v = math.tanh(va_raw[0])
    a = math.tanh(va_raw[1])

    eh_ln = _layer_norm_fwd(
        _linear_fwd(h_next, w["expect_head.0.weight"], w["expect_head.0.bias"]),
        w["expect_head.1.weight"], w["expect_head.1.bias"],
    )
    eh_gelu = [_gelu(v) for v in eh_ln["out"]]
    expect = _sigmoid(_linear_fwd(eh_gelu, w["expect_head.3.weight"], w["expect_head.3.bias"])[0])

    u_in = h_next + [v, a, expect, float(feat[7]), float(feat[8]), float(feat[9])]
    uh_ln = _layer_norm_fwd(
        _linear_fwd(u_in, w["urge_head.0.weight"], w["urge_head.0.bias"]),
        w["urge_head.1.weight"], w["urge_head.1.bias"],
    )
    uh_gelu = [_gelu(v) for v in uh_ln["out"]]
    u_raw = _linear_fwd(uh_gelu, w["urge_head.3.weight"], w["urge_head.3.bias"])
    u_expr = _sigmoid(u_raw[0])
    u_refl = _sigmoid(u_raw[1])

    return {
        "v": v, "a": a, "expect": expect, "uExpr": u_expr, "uRefl": u_refl, "hNext": h_next,
        "cache": {
            "h_prev": list(h_prev), "dt": dt, "f1": f1, "f2": f2, "ta": ta,
            "decay": decay, "t_interp": t_interp,
            "ah_ln": ah_ln, "ah_gelu": ah_gelu,
            "eh_ln": eh_ln, "eh_gelu": eh_gelu,
            "uh_ln": uh_ln, "uh_gelu": uh_gelu,
        },
    }


def step_backward_adapter(
    w: Dict[str, Any], fwd: Dict[str, Any], d_out: Dict[str, float], grad: List[float]
) -> None:
    """Accumulate exact analytical gradients into 149-dim `grad`.
    Expects `dExpect`, `duExpr`, `duRefl` as BCE logit gradients (`pred - target`)
    and `dv`, `da` as post-tanh gradients (`dL/dv`, `dL/da`).
    """
    v = float(fwd["v"])
    a = float(fwd["a"])
    expect = float(fwd["expect"])
    c = fwd["cache"]

    du_raw = [float(d_out.get("duExpr", 0.0)), float(d_out.get("duRefl", 0.0))]
    grad[2] += du_raw[0]
    grad[3] += du_raw[1]
    uh_gelu = c["uh_gelu"]
    for o in range(2):
        for j in range(16):
            grad[45 + o * 16 + j] += du_raw[o] * uh_gelu[j]
    duh_gelu = _linear_bwd_input(du_raw, w["urge_head.3.weight"])
    duh_ln = [g * _gelu_deriv(x) for g, x in zip(duh_gelu, c["uh_ln"]["out"])]
    duh_lin = _layer_norm_bwd(duh_ln, c["uh_ln"], w["urge_head.1.weight"])
    du_in = _linear_bwd_input(duh_lin, w["urge_head.0.weight"])

    dh_next = du_in[:24]
    dv_tot = float(d_out.get("dv", 0.0)) + du_in[24]
    da_tot = float(d_out.get("da", 0.0)) + du_in[25]
    d_exp_from_urge = du_in[26]

    d_exp_raw = [float(d_out.get("dExpect", 0.0)) + d_exp_from_urge * expect * (1.0 - expect)]
    grad[4] += d_exp_raw[0]
    eh_gelu = c["eh_gelu"]
    for j in range(8):
        grad[37 + j] += d_exp_raw[0] * eh_gelu[j]
    deh_gelu = _linear_bwd_input(d_exp_raw, w["expect_head.3.weight"])
    deh_ln = [g * _gelu_deriv(x) for g, x in zip(deh_gelu, c["eh_ln"]["out"])]
    deh_lin = _layer_norm_bwd(deh_ln, c["eh_ln"], w["expect_head.1.weight"])
    dh_from_exp = _linear_bwd_input(deh_lin, w["expect_head.0.weight"])
    for i in range(24):
        dh_next[i] += dh_from_exp[i]

    dva_raw = [dv_tot * (1.0 - v * v), da_tot * (1.0 - a * a)]
    grad[0] += dva_raw[0]
    grad[1] += dva_raw[1]
    ah_gelu = c["ah_gelu"]
    for o in range(2):
        for j in range(16):
            grad[5 + o * 16 + j] += dva_raw[o] * ah_gelu[j]
    dah_gelu = _linear_bwd_input(dva_raw, w["affect_head.3.weight"])
    dah_ln = [g * _gelu_deriv(x) for g, x in zip(dah_gelu, c["ah_ln"]["out"])]
    dah_lin = _layer_norm_bwd(dah_ln, c["ah_ln"], w["affect_head.1.weight"])
    dh_from_aff = _linear_bwd_input(dah_lin, w["affect_head.0.weight"])
    for i in range(24):
        dh_next[i] += dh_from_aff[i]

    h_prev = c["h_prev"]
    dt = c["dt"]
    f1 = c["f1"]
    f2 = c["f2"]
    ta = c["ta"]
    decay = c["decay"]
    t_interp = c["t_interp"]
    for i in range(24):
        g = dh_next[i]
        mix = f1[i] * (1.0 - t_interp[i]) + f2[i] * t_interp[i]
        grad[125 + i] += g * (1.0 - decay[i]) * t_interp[i] * (1.0 - f2[i] * f2[i])
        d_sig_arg = g * (1.0 - decay[i]) * (f2[i] - f1[i]) * t_interp[i] * (1.0 - t_interp[i])
        grad[101 + i] += d_sig_arg
        d_rate = g * (h_prev[i] - mix) * (-dt * decay[i]) + d_sig_arg * dt
        grad[77 + i] += d_rate * _sigmoid(ta[i])


def check_physiological_canaries_v42(weights_json: Dict[str, Any]) -> Tuple[bool, str]:
    from v4_2.state import PurePythonVACfCEngineV42

    g1 = PurePythonVACfCEngineV42(weights_json)
    g1.on_event({"ts": "2026-12-14T15:00:00+08:00", "type": "self_emotional_hook", "expect_reply": 1.0})
    if g1.probe("2026-12-15T03:00:00+08:00")["blocked_by"] != "sleep_window":
        return False, "sleep_window_broken"
    if g1.probe("2026-12-14T15:15:00+08:00", alarm_running=True)["blocked_by"] != "alarm_in_progress":
        return False, "alarm_broken"
    urgent = g1.probe("2026-12-14T15:25:00+08:00")
    if not math.isfinite(float(urgent["expression_urge"])) or float(urgent["expression_urge"]) < 0.25:
        return False, "dead_urge_collapse"

    refl = PurePythonVACfCEngineV42(weights_json)
    refl.on_event({"ts": "2026-12-15T12:00:00+08:00", "type": "partner_reply"})
    if float(refl.probe("2026-12-15T15:30:00+08:00")["reflection_urge"]) < 0.30:
        return False, "dead_reflection_collapse"

    # 48h unanswered closed-loop anti-spam guard
    cl = PurePythonVACfCEngineV42(weights_json)
    t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    cl.on_event({"ts": t0.isoformat(), "type": "partner_reply", "pulse_v": 0.12, "pulse_a": 0.18, "expect_reply": 0.65})
    outreach = 0
    for m in range(15, 48 * 60 + 1, 15):
        ts = (t0 + timedelta(minutes=m)).isoformat()
        p = cl.probe(ts)
        if p["action"] == "followup":
            outreach += 1
            cl.on_event({"ts": ts, "type": "self_followup_sent", "pulse_v": -0.05, "pulse_a": -0.12, "expect_reply": 0.30})
        elif p["action"] == "expression":
            outreach += 1
            cl.on_event({"ts": ts, "type": "expression_sent", "pulse_v": 0.0, "pulse_a": -0.15, "expect_reply": 0.0})
        elif p["action"] == "reflection":
            cl.on_event({"ts": ts, "type": "reflected", "pulse_v": 0.0, "pulse_a": -0.15, "clue_id": None, "clue_urgency": 0.0})
    if outreach > 6:
        return False, f"spam_runaway:{outreach}"
    return True, "ok"


def _clip(val: float, cap: float) -> float:
    return max(-cap, min(cap, val))


def _safe_bce(p: float, y: float) -> float:
    pc = max(1e-7, min(1.0 - 1e-7, p))
    return -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))


def _logit(p: float) -> float:
    pc = max(1e-7, min(1.0 - 1e-7, p))
    return math.log(pc / (1.0 - pc))


def _huber_bce(p: float, y: float, cap: float) -> float:
    pc = max(1e-7, min(1.0 - 1e-7, p))
    diff = pc - y
    if diff > cap and y + cap < 1.0 - 1e-7:
        p_cap = y + cap
        return _safe_bce(p_cap, y) + cap * (_logit(pc) - _logit(p_cap))
    if diff < -cap and y - cap > 1e-7:
        p_cap = y - cap
        return _safe_bce(p_cap, y) + cap * (_logit(p_cap) - _logit(pc))
    return _safe_bce(pc, y)


def _huber_mse(diff: float, cap: float) -> float:
    a = abs(diff)
    return diff * diff if a <= cap else 2.0 * cap * a - cap * cap


def fit_adapter_step_v42(
    base_weights_json: Dict[str, Any],
    delta_in: Optional[Sequence[float]],
    lived_samples: Sequence[Dict[str, Any]],
    anchor_samples: Sequence[Dict[str, Any]],
    *,
    steps: int = 14,
    lr: float = 0.015,
    max_step_per_night: float = 0.018,
    anchor_weight: float = 0.55,
    lived_weight: float = 0.45,
    l2_reg: float = 0.030,
) -> Tuple[Optional[List[float]], str]:
    if not lived_samples:
        return None, "empty"
    start = validate_adapter_v42(delta_in) if delta_in is not None else [0.0] * ADAPTER_DIM
    delta = list(start)

    def _eval_objectives(cand_delta: Sequence[float]) -> Tuple[float, float]:
        w = apply_adapter_v42(base_weights_json, cand_delta)["weights"]
        anchor_loss = 0.0
        if anchor_samples:
            for smp in anchor_samples:
                fwd = step_forward_cached(w, smp["feat"], smp["h_prev"], smp["dt_hours"])
                t = smp["target"]
                anchor_loss += (
                    (fwd["v"] - t["v"]) ** 2
                    + (fwd["a"] - t["a"]) ** 2
                    + _safe_bce(fwd["expect"], t["expect"])
                    + _safe_bce(fwd["uExpr"], t["uExpr"])
                    + _safe_bce(fwd["uRefl"], t["uRefl"])
                )
            anchor_loss /= len(anchor_samples)
        lived_loss = 0.0
        for smp in lived_samples:
            fwd = step_forward_cached(w, smp["feat"], smp["h_prev"], smp["dt_hours"])
            t = smp["target"]
            wt = float(smp.get("weight", 1.0))
            err = 0.0
            if "v" in t:
                err += _huber_mse(fwd["v"] - t["v"], 0.40)
            if "a" in t:
                err += _huber_mse(fwd["a"] - t["a"], 0.40)
            if "expect" in t:
                err += _huber_bce(fwd["expect"], t["expect"], 0.30)
            if "uExpr" in t:
                err += _huber_bce(fwd["uExpr"], t["uExpr"], 0.30)
            if "uRefl" in t:
                err += _huber_bce(fwd["uRefl"], t["uRefl"], 0.30)
            lived_loss += err * wt
        lived_loss /= len(lived_samples)
        l2_loss = sum(x * x for x in cand_delta)
        joint = anchor_weight * anchor_loss + lived_weight * lived_loss + l2_reg * l2_loss
        return joint, lived_loss

    for _ in range(steps):
        w = apply_adapter_v42(base_weights_json, delta)["weights"]
        grad = [0.0] * ADAPTER_DIM
        if anchor_samples:
            inv_a = anchor_weight / len(anchor_samples)
            for smp in anchor_samples:
                fwd = step_forward_cached(w, smp["feat"], smp["h_prev"], smp["dt_hours"])
                t = smp["target"]
                step_backward_adapter(w, fwd, {
                    "dv": 2.0 * inv_a * (fwd["v"] - t["v"]),
                    "da": 2.0 * inv_a * (fwd["a"] - t["a"]),
                    "dExpect": inv_a * (fwd["expect"] - t["expect"]),
                    "duExpr": inv_a * (fwd["uExpr"] - t["uExpr"]),
                    "duRefl": inv_a * (fwd["uRefl"] - t["uRefl"]),
                }, grad)
        inv_l = lived_weight / len(lived_samples)
        for smp in lived_samples:
            fwd = step_forward_cached(w, smp["feat"], smp["h_prev"], smp["dt_hours"])
            t = smp["target"]
            wt = float(smp.get("weight", 1.0))
            step_backward_adapter(w, fwd, {
                "dv": 2.0 * inv_l * wt * _clip(fwd["v"] - t["v"], 0.40) if "v" in t else 0.0,
                "da": 2.0 * inv_l * wt * _clip(fwd["a"] - t["a"], 0.40) if "a" in t else 0.0,
                "dExpect": inv_l * wt * _clip(fwd["expect"] - t["expect"], 0.30) if "expect" in t else 0.0,
                "duExpr": inv_l * wt * _clip(fwd["uExpr"] - t["uExpr"], 0.30) if "uExpr" in t else 0.0,
                "duRefl": inv_l * wt * _clip(fwd["uRefl"] - t["uRefl"], 0.30) if "uRefl" in t else 0.0,
            }, grad)
        for i in range(ADAPTER_DIM):
            g = grad[i] + 2.0 * l2_reg * delta[i]
            nxt = delta[i] - lr * g
            diff = nxt - start[i]
            if diff > max_step_per_night:
                nxt = start[i] + max_step_per_night
            elif diff < -max_step_per_night:
                nxt = start[i] - max_step_per_night
            cap = ADAPTER_BOUNDS_V2[i]
            delta[i] = max(-cap, min(cap, nxt))

    rounded = [round(x, 6) for x in delta]
    if not any(abs(a - b) > 1e-6 for a, b in zip(rounded, start)):
        return None, "no_improvement"
    cand = apply_adapter_v42(base_weights_json, rounded)
    ok, reason = check_physiological_canaries_v42(cand)
    if not ok:
        return None, reason
    joint_before, lived_before = _eval_objectives(start)
    joint_after, lived_after = _eval_objectives(rounded)
    if not (joint_after < joint_before and lived_after <= lived_before):
        return None, "no_improvement"
    return rounded, "ok"
