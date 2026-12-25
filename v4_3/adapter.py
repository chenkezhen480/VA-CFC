"""Dynamic-dimension additive local adapter for VA-CfC v4.3 (`cfc-adapter-v3`).

Derives adapter slices directly from base weight tensor shapes so any model capacity
(e.g. 24/32/16 -> 140 params, 32/64/24 -> 196 params, 48/64/32 -> 276 params) shares
exact forward/backward math with zero third-party dependencies, matching TypeScript
`dsh-world/packages/core/src/cfc/dreamAdapter.ts` bit-for-bit.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from v4.state import _parse_local_hm

# (tensor_key, offset, size, max_abs_bound)
AdapterSliceSpec = Tuple[str, int, int, float]

_SLICE_ORDER: Tuple[Tuple[str, float, bool], ...] = (
    ("affect_head.3.bias", 0.65, True),
    ("urge_head.3.bias", 0.65, True),
    ("expect_head.3.bias", 0.65, False),
    ("affect_head.3.weight", 0.35, True),
    ("expect_head.3.weight", 0.35, False),
    ("urge_head.3.weight", 0.35, True),
    ("cell.time_a.bias", 0.55, True),
    ("cell.time_b.bias", 0.55, True),
    ("cell.ff2.bias", 0.45, True),
)

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _tensor_size(t: Any) -> int:
    if isinstance(t, list) and t and isinstance(t[0], list):
        return sum(len(row) for row in t)
    return len(t)


def build_adapter_spec(base: Dict[str, Any]) -> Tuple[AdapterSliceSpec, ...]:
    w = base["weights"]
    specs: List[AdapterSliceSpec] = []
    offset = 0
    for key, bound, required in _SLICE_ORDER:
        if key not in w:
            if required:
                raise KeyError(f"Missing required base weight tensor for adapter: {key}")
            continue
        size = _tensor_size(w[key])
        specs.append((key, offset, size, bound))
        offset += size
    return tuple(specs)


def adapter_dim(base: Dict[str, Any]) -> int:
    return sum(size for _, _, size, _ in build_adapter_spec(base))


def adapter_bounds(base: Dict[str, Any]) -> Tuple[float, ...]:
    return tuple(bound for _, _, size, bound in build_adapter_spec(base) for _ in range(size))


def zero_adapter(base: Dict[str, Any]) -> List[float]:
    return [0.0] * adapter_dim(base)


def validate_adapter_delta(base: Dict[str, Any], delta: Any) -> bool:
    bounds = adapter_bounds(base)
    if not isinstance(delta, (list, tuple)) or len(delta) != len(bounds):
        return False
    for val, bound in zip(delta, bounds):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            return False
        if abs(float(val)) > bound + 1e-9:
            return False
    return True


def apply_adapter_to_weights(base: Dict[str, Any], delta: Optional[Sequence[float]]) -> Dict[str, Any]:
    if delta is None:
        return base
    if not validate_adapter_delta(base, delta):
        raise ValueError("Invalid VA-CfC adapter delta")
    spec = build_adapter_spec(base)
    w = dict(base["weights"])
    for key, offset, _, _ in spec:
        src = base["weights"][key]
        if isinstance(src[0], list):
            k = offset
            out = []
            for row in src:
                next_row = [float(v) + float(delta[k + j]) for j, v in enumerate(row)]
                k += len(row)
                out.append(next_row)
            w[key] = out
        else:
            w[key] = [float(v) + float(delta[offset + i]) for i, v in enumerate(src)]
    return {**base, "weights": w}


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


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
    return [float(b) + sum(float(a) * float(w) for a, w in zip(x, row)) for row, b in zip(weight, bias)]


def _linear_bwd_input(d_out: Sequence[float], weight: Sequence[Sequence[float]]) -> List[float]:
    in_dim = len(weight[0])
    dx = [0.0] * in_dim
    for g, row in zip(d_out, weight):
        for j in range(in_dim):
            dx[j] += float(row[j]) * g
    return dx


def _layer_norm_fwd(x: Sequence[float], gamma: Sequence[float], beta: Sequence[float], eps: float = 1e-5) -> Dict[str, Any]:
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


def build_probe_feature(ts: str, anchor: Dict[str, Any], hidden_dim: Optional[int] = None) -> Dict[str, Any]:
    hour, minute, epoch_ms = _parse_local_hm(ts)
    last_ts = anchor.get("lastEventTs")
    dt_hours = max(0.0, (epoch_ms - _parse_local_hm(str(last_ts))[2]) / 3600000.0) if last_ts else 0.0
    th = anchor.get("thought")
    active_clue = anchor.get("activeClueId")
    delivered = set(anchor.get("deliveredClueIds") or [])
    clue_exp = anchor.get("activeClueExpiresTs")
    clue_valid = bool(
        active_clue
        and str(active_clue).strip()
        and active_clue not in delivered
        and (not clue_exp or epoch_ms <= _parse_local_hm(str(clue_exp))[2])
    )
    has_thought = bool(th) or clue_valid
    if th:
        ctx_v = _clamp(float(th.get("valence", th.get("pulseV", 0.0))), -1.0, 1.0)
        ctx_u = _clamp(float(th.get("urgency", 0.0)), 0.0, 1.0)
    elif clue_valid:
        ctx_v = _clamp(float(anchor.get("activeClueValence", 0.25)), -1.0, 1.0)
        ctx_u = _clamp(float(anchor.get("activeClueUrgency", 0.35)), 0.0, 1.0)
    else:
        ctx_v, ctx_u = 0.0, 0.0
    hour_f = hour + minute / 60.0
    feat = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0 if has_thought else 0.0,
        ctx_v if has_thought else 0.0,
        ctx_u if has_thought else 0.0,
        math.sin(2.0 * math.pi * hour_f / 24.0),
        math.cos(2.0 * math.pi * hour_f / 24.0),
    ]
    raw_h = anchor.get("h")
    dim = hidden_dim if hidden_dim is not None else (len(raw_h) if isinstance(raw_h, list) and raw_h else 32)
    h_prev = [float(v) for v in raw_h] if isinstance(raw_h, list) and len(raw_h) == dim else [0.0] * dim
    return {"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours}


def step_forward_cached(eff_weights: Dict[str, Any], pf: Dict[str, Any]) -> Dict[str, Any]:
    w = eff_weights["weights"]
    feat: List[float] = pf["feat"]
    h_prev: List[float] = pf["h_prev"]
    dt = max(0.0, float(pf["dt_hours"]))
    h_dim = len(h_prev)

    z0 = _linear_fwd(feat + h_prev, w["cell.backbone.0.weight"], w["cell.backbone.0.bias"])
    z_ln = _layer_norm_fwd(z0, w["cell.backbone.1.weight"], w["cell.backbone.1.bias"])
    z = [_silu(v) for v in z_ln["out"]]

    ff1_pre = _linear_fwd(z, w["cell.ff1.weight"], w["cell.ff1.bias"])
    ff2_pre = _linear_fwd(z, w["cell.ff2.weight"], w["cell.ff2.bias"])
    f1 = [math.tanh(v) for v in ff1_pre]
    f2 = [math.tanh(v) for v in ff2_pre]
    ta = _linear_fwd(z, w["cell.time_a.weight"], w["cell.time_a.bias"])
    tb = _linear_fwd(z, w["cell.time_b.weight"], w["cell.time_b.bias"])

    rates = [_softplus(v) for v in ta]
    t_interp = [_sigmoid(rates[i] * dt + tb[i]) for i in range(h_dim)]
    decay = [math.exp(-rates[i] * dt) for i in range(h_dim)]
    h_next = [
        decay[i] * h_prev[i] + (1.0 - decay[i]) * (f1[i] * (1.0 - t_interp[i]) + f2[i] * t_interp[i])
        for i in range(h_dim)
    ]

    ah0 = _linear_fwd(h_next, w["affect_head.0.weight"], w["affect_head.0.bias"])
    ah_ln = _layer_norm_fwd(ah0, w["affect_head.1.weight"], w["affect_head.1.bias"])
    ah_act = [_gelu(v) for v in ah_ln["out"]]
    va_raw = _linear_fwd(ah_act, w["affect_head.3.weight"], w["affect_head.3.bias"])
    v = math.tanh(va_raw[0])
    a = math.tanh(va_raw[1])

    has_expect = "expect_head.0.weight" in w
    if has_expect:
        eh0 = _linear_fwd(h_next, w["expect_head.0.weight"], w["expect_head.0.bias"])
        eh_ln = _layer_norm_fwd(eh0, w["expect_head.1.weight"], w["expect_head.1.bias"])
        eh_act = [_gelu(v_) for v_ in eh_ln["out"]]
        exp_raw = _linear_fwd(eh_act, w["expect_head.3.weight"], w["expect_head.3.bias"])[0]
        exp_val = _sigmoid(exp_raw)
        uh_in = h_next + [v, a, exp_val, feat[7], feat[8], feat[9]]
    else:
        eh_ln = None
        eh_act = None
        exp_val = None
        uh_in = h_next + [v, a, feat[7], feat[8], feat[9]]

    uh0 = _linear_fwd(uh_in, w["urge_head.0.weight"], w["urge_head.0.bias"])
    uh_ln = _layer_norm_fwd(uh0, w["urge_head.1.weight"], w["urge_head.1.bias"])
    uh_act = [_gelu(v_) for v_ in uh_ln["out"]]
    u_raw = _linear_fwd(uh_act, w["urge_head.3.weight"], w["urge_head.3.bias"])
    u_expr = _sigmoid(u_raw[0])
    u_refl = _sigmoid(u_raw[1])

    out = [v, a, u_expr, u_refl] + ([exp_val] if has_expect else [])
    return {
        "out": out,
        "has_expect": has_expect,
        "dt": dt,
        "h_prev": h_prev,
        "h_next": h_next,
        "f1": f1,
        "f2": f2,
        "ta": ta,
        "rates": rates,
        "t_interp": t_interp,
        "decay": decay,
        "ah_ln": ah_ln,
        "ah_act": ah_act,
        "eh_ln": eh_ln,
        "eh_act": eh_act,
        "uh_ln": uh_ln,
        "uh_act": uh_act,
    }


def _huber_deriv(err: float, huber_delta: Optional[float]) -> float:
    if huber_delta is None or abs(err) <= huber_delta:
        return err
    return huber_delta if err > 0.0 else -huber_delta


def step_backward_adapter(
    eff_weights: Dict[str, Any],
    pf: Dict[str, Any],
    cache: Dict[str, Any],
    target: Dict[str, float],
    weight: float = 1.0,
    huber_delta: Optional[float] = None,
) -> List[float]:
    w = eff_weights["weights"]
    spec = build_adapter_spec(eff_weights)
    offsets = {k: off for k, off, _, _ in spec}
    grad = [0.0] * sum(sz for _, _, sz, _ in spec)

    out = cache["out"]
    v, a, u_expr, u_refl = out[0], out[1], out[2], out[3]
    has_expect = bool(cache["has_expect"])
    h_dim = len(cache["h_next"])

    d_v = weight * _huber_deriv(v - target["valence"], huber_delta) if "valence" in target else 0.0
    d_a = weight * _huber_deriv(a - target["arousal"], huber_delta) if "arousal" in target else 0.0
    t_expr = target.get("expression", target.get("followup"))
    d_u_expr = weight * _huber_deriv(u_expr - t_expr, huber_delta) if t_expr is not None else 0.0
    d_u_refl = weight * _huber_deriv(u_refl - target["reflection"], huber_delta) if "reflection" in target else 0.0

    # 1. Backprop through urge_head
    d_u_raw = [d_u_expr * u_expr * (1.0 - u_expr), d_u_refl * u_refl * (1.0 - u_refl)]
    ub_off = offsets["urge_head.3.bias"]
    grad[ub_off] += d_u_raw[0]
    grad[ub_off + 1] += d_u_raw[1]

    uh_act: List[float] = cache["uh_act"]
    uw_off = offsets["urge_head.3.weight"]
    k = uw_off
    for i in range(2):
        for act in uh_act:
            grad[k] += d_u_raw[i] * act
            k += 1

    d_uh_act = _linear_bwd_input(d_u_raw, w["urge_head.3.weight"])
    d_uh_ln_out = [d_uh_act[i] * _gelu_deriv(cache["uh_ln"]["out"][i]) for i in range(len(uh_act))]
    d_uh0 = _layer_norm_bwd(d_uh_ln_out, cache["uh_ln"], w["urge_head.1.weight"])
    d_uh_in = _linear_bwd_input(d_uh0, w["urge_head.0.weight"])

    d_h = list(d_uh_in[:h_dim])
    d_v += d_uh_in[h_dim]
    d_a += d_uh_in[h_dim + 1]

    # 2. Optional legacy v4.2 expect_head backprop
    if has_expect:
        exp_val = out[4]
        d_exp = d_uh_in[h_dim + 2]
        if "expect" in target:
            d_exp += weight * _huber_deriv(exp_val - target["expect"], huber_delta)
        d_exp_raw = [d_exp * exp_val * (1.0 - exp_val)]
        grad[offsets["expect_head.3.bias"]] += d_exp_raw[0]
        eh_act: List[float] = cache["eh_act"]
        ew_off = offsets["expect_head.3.weight"]
        for j, act in enumerate(eh_act):
            grad[ew_off + j] += d_exp_raw[0] * act
        d_eh_act = _linear_bwd_input(d_exp_raw, w["expect_head.3.weight"])
        d_eh_ln_out = [d_eh_act[i] * _gelu_deriv(cache["eh_ln"]["out"][i]) for i in range(len(eh_act))]
        d_eh0 = _layer_norm_bwd(d_eh_ln_out, cache["eh_ln"], w["expect_head.1.weight"])
        d_h_exp = _linear_bwd_input(d_eh0, w["expect_head.0.weight"])
        for i in range(h_dim):
            d_h[i] += d_h_exp[i]

    # 3. Backprop through affect_head
    d_va_raw = [d_v * (1.0 - v * v), d_a * (1.0 - a * a)]
    ab_off = offsets["affect_head.3.bias"]
    grad[ab_off] += d_va_raw[0]
    grad[ab_off + 1] += d_va_raw[1]

    ah_act: List[float] = cache["ah_act"]
    aw_off = offsets["affect_head.3.weight"]
    k = aw_off
    for i in range(2):
        for act in ah_act:
            grad[k] += d_va_raw[i] * act
            k += 1

    d_ah_act = _linear_bwd_input(d_va_raw, w["affect_head.3.weight"])
    d_ah_ln_out = [d_ah_act[i] * _gelu_deriv(cache["ah_ln"]["out"][i]) for i in range(len(ah_act))]
    d_ah0 = _layer_norm_bwd(d_ah_ln_out, cache["ah_ln"], w["affect_head.1.weight"])
    d_h_aff = _linear_bwd_input(d_ah0, w["affect_head.0.weight"])
    for i in range(h_dim):
        d_h[i] += d_h_aff[i]

    # 4. Backprop into cell.time_a.bias, cell.time_b.bias, cell.ff2.bias
    dt = cache["dt"]
    h_prev = cache["h_prev"]
    f1 = cache["f1"]
    f2 = cache["f2"]
    ta = cache["ta"]
    ti = cache["t_interp"]
    dec = cache["decay"]
    ta_off = offsets["cell.time_a.bias"]
    tb_off = offsets["cell.time_b.bias"]
    ff2_off = offsets["cell.ff2.bias"]

    for i in range(h_dim):
        g = d_h[i]
        blend = f1[i] * (1.0 - ti[i]) + f2[i] * ti[i]
        d_blend = g * (1.0 - dec[i])
        d_ti = d_blend * (f2[i] - f1[i])
        d_ti_pre = d_ti * ti[i] * (1.0 - ti[i])
        d_dec = g * (h_prev[i] - blend)
        d_rate = d_dec * (-dt * dec[i]) + d_ti_pre * dt
        d_ta = d_rate * _sigmoid(ta[i])
        d_f2 = d_blend * ti[i]
        d_ff2_pre = d_f2 * (1.0 - f2[i] * f2[i])

        grad[ta_off + i] += d_ta
        grad[tb_off + i] += d_ti_pre
        grad[ff2_off + i] += d_ff2_pre

    return grad


def train_local_adapter(
    base: Dict[str, Any],
    lived_examples: Sequence[Dict[str, Any]],
    replay_examples: Sequence[Dict[str, Any]] = (),
    initial_delta: Optional[Sequence[float]] = None,
    steps: int = 80,
    lr: float = 0.04,
    l2_reg: float = 0.015,
    replay_weight: float = 0.35,
    huber_delta: float = 0.25,
) -> Dict[str, Any]:
    """Train bounded local adapter delta via Adam with Huber loss and safety replay regularization."""
    dim = adapter_dim(base)
    bounds = adapter_bounds(base)
    h_dim = int(base["hidden_dim"])
    delta = [float(x) for x in initial_delta] if initial_delta is not None else [0.0] * dim
    if len(delta) != dim:
        delta = [0.0] * dim

    lived_pre = [
        (build_probe_feature(ex["origin"]["ts"], ex["origin"]["anchor"], hidden_dim=h_dim), ex["target"], float(ex.get("weight", 1.0)))
        for ex in lived_examples
    ]
    replay_pre = [
        (build_probe_feature(ex["origin"]["ts"], ex["origin"]["anchor"], hidden_dim=h_dim), ex["target"], float(ex.get("weight", 1.0)))
        for ex in replay_examples
    ]

    def eval_loss(d: Sequence[float], items: Sequence[Tuple[Dict[str, Any], Dict[str, float], float]]) -> float:
        if not items:
            return 0.0
        ew = apply_adapter_to_weights(base, d)
        tot = 0.0
        wsum = 0.0
        for pf, tgt, w_ex in items:
            out = step_forward_cached(ew, pf)["out"]
            axes = [
                ("valence", out[0]),
                ("arousal", out[1]),
                ("expression", out[2]),
                ("reflection", out[3]),
            ]
            for key, pred in axes:
                t_val = tgt.get(key) if key != "expression" else tgt.get("expression", tgt.get("followup"))
                if t_val is None:
                    continue
                err = abs(pred - t_val)
                h_loss = 0.5 * err * err if err <= huber_delta else huber_delta * (err - 0.5 * huber_delta)
                tot += w_ex * h_loss
                wsum += w_ex
        return tot / max(wsum, 1e-9)

    base_lived = eval_loss(delta, lived_pre)
    base_replay = eval_loss(delta, replay_pre)
    m = [0.0] * dim
    v_acc = [0.0] * dim
    b1, b2, eps = 0.9, 0.999, 1e-8

    best_delta = list(delta)
    best_obj = base_lived + replay_weight * base_replay

    n_lived = max(len(lived_pre), 1)
    n_replay = max(len(replay_pre), 1)

    for step in range(1, steps + 1):
        ew = apply_adapter_to_weights(base, delta)
        grad = [l2_reg * delta[i] for i in range(dim)]
        for pf, tgt, w_ex in lived_pre:
            cache = step_forward_cached(ew, pf)
            g = step_backward_adapter(ew, pf, cache, tgt, weight=w_ex / n_lived, huber_delta=huber_delta)
            for i in range(dim):
                grad[i] += g[i]
        if replay_pre:
            rw = replay_weight / n_replay
            for pf, tgt, w_ex in replay_pre:
                cache = step_forward_cached(ew, pf)
                g = step_backward_adapter(ew, pf, cache, tgt, weight=w_ex * rw, huber_delta=huber_delta)
                for i in range(dim):
                    grad[i] += g[i]

        step_lr = lr * (0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
        for i in range(dim):
            m[i] = b1 * m[i] + (1.0 - b1) * grad[i]
            v_acc[i] = b2 * v_acc[i] + (1.0 - b2) * grad[i] * grad[i]
            m_hat = m[i] / (1.0 - b1 ** step)
            v_hat = v_acc[i] / (1.0 - b2 ** step)
            delta[i] = _clamp(delta[i] - step_lr * m_hat / (math.sqrt(v_hat) + eps), -bounds[i], bounds[i])

        if step % 10 == 0 or step == steps:
            l_loss = eval_loss(delta, lived_pre)
            r_loss = eval_loss(delta, replay_pre)
            obj = l_loss + replay_weight * r_loss
            if obj < best_obj:
                best_obj = obj
                best_delta = list(delta)

    final_lived = eval_loss(best_delta, lived_pre)
    final_replay = eval_loss(best_delta, replay_pre)
    accepted = final_lived < base_lived - 1e-4 and (not replay_pre or final_replay <= base_replay + 0.015)
    return {
        "accepted": accepted,
        "delta": [round(x, 6) for x in (best_delta if accepted else (initial_delta or [0.0] * dim))],
        "base_lived_loss": round(base_lived, 6),
        "final_lived_loss": round(final_lived, 6),
        "base_replay_loss": round(base_replay, 6),
        "final_replay_loss": round(final_replay, 6),
    }
