"""VA-CfC v4.2 pure-factual state machine and zero-dependency pure-Python runtime.

Feature layout (INPUT_DIM = 12):
  0: pulse_v                   [-1, 1]  (0 on probe)
  1: pulse_a                   [-1, 1]  (0 on probe)
  2: expect_pulse              [0, 1]   (instantaneous reply expectation on event; 0 on probe)
  3: is_reply_or_close         {0, 1}   (0 on probe)
  4: is_expression_sent        {0, 1}   (0 on probe)
  5: is_reflected              {0, 1}   (0 on probe)
  6: 0.0                       (reserved slot for v4.1 warm-start; NO engineering waiting latch)
  7: has_unexpressed_thought   {0, 1}   (live fact: readable unexpressed thought or valid clue)
  8: context_valence           [-1, 1]  (0 when feat[7] == 0)
  9: context_urgency           [0, 1]   (0 when feat[7] == 0)
 10: sin_tod                   [-1, 1]
 11: cos_tod                   [-1, 1]

Outputs:
  valence, arousal in [-1, 1]
  expression_urge, reflection_urge, reply_expectation in (0, 1)
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from v4.state import (
    BACKBONE_UNITS,
    DEFAULT_THRESHOLD,
    HIDDEN_DIM,
    INPUT_DIM,
    SLEEP_WINDOW_DEFAULT,
    URGE_IN_DIM,
    _clamp,
    _parse_local_hm,
    in_sleep_window,
    map_va_to_mood_label,
)

EXPECT_HEAD_UNITS = 8
EXPECT_FOLLOWUP_THRESHOLD = 0.35


def resolve_expect_pulse(event: Dict[str, object]) -> float:
    raw = event.get("expect_reply")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return _clamp(float(raw), 0.0, 1.0)
    legacy = event.get("expectsReply")
    if isinstance(legacy, bool):
        return 0.65 if legacy else 0.0
    if str(event.get("type", "")) == "self_emotional_hook":
        return 0.65
    return 0.0


class AffectStateV42:
    """Factual event encoder for VA-CfC v4.2: zero waiting latch, zero partner_busy lock."""

    def __init__(self, sleep_window: Optional[List[str]] = None) -> None:
        self.sleep_window: List[str] = list(sleep_window or SLEEP_WINDOW_DEFAULT)
        self.last_event_ts: Optional[str] = None
        self.active_clue_id: Optional[str] = None
        self.active_clue_expires_ts: Optional[str] = None
        self.active_clue_valence: float = 0.25
        self.active_clue_urgency: float = 0.35
        self.delivered_clue_ids: Set[str] = set()
        self.alarm_in_progress: bool = False
        self.thought: Optional[Dict[str, object]] = None
        self.reflected_refs: List[str] = []

    def clue_status(
        self, cur_ms: float, clue_expires_override: Optional[str] = None
    ) -> Tuple[bool, bool, bool]:
        if not self.active_clue_id or not str(self.active_clue_id).strip():
            return False, False, False
        if self.active_clue_id in self.delivered_clue_ids:
            return False, False, True
        exp_str = (
            clue_expires_override
            if (clue_expires_override is not None and str(clue_expires_override).strip())
            else self.active_clue_expires_ts
        )
        if exp_str and cur_ms > _parse_local_hm(exp_str)[2]:
            return False, True, False
        return True, False, False

    def thought_context(
        self,
        cur_ms: float,
        clue_expires_override: Optional[str] = None,
        expressed: Optional[str] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[bool, bool, bool, float, float]:
        has_clue, _, _ = self.clue_status(cur_ms, clue_expires_override)
        th = self.thought
        valid_thought = False
        if th is not None and expressed != th.get("ts"):
            ref = th.get("ref")
            if ref is None or can_read is None or can_read(str(ref)):
                valid_thought = True
        if valid_thought and th is not None:
            cv = _clamp(float(th["valence"]), -1.0, 1.0)
            cu = _clamp(float(th["urgency"]), 0.0, 1.0)
            return True, True, has_clue, cv, cu
        if has_clue:
            cv = _clamp(self.active_clue_valence, -1.0, 1.0)
            cu = _clamp(self.active_clue_urgency, 0.0, 1.0)
            return True, False, True, cv, cu
        return False, False, False, 0.0, 0.0

    def _raw_feat(
        self,
        hour: int,
        minute: int,
        pv: float,
        pa: float,
        expect_pulse: float,
        is_reply: float,
        is_expr: float,
        is_refl: float,
        has_thought: float,
        ctx_v: float,
        ctx_u: float,
    ) -> List[float]:
        hour_f = hour + minute / 60.0
        cv = _clamp(ctx_v, -1.0, 1.0) if has_thought > 0.5 else 0.0
        cu = _clamp(ctx_u, 0.0, 1.0) if has_thought > 0.5 else 0.0
        return [
            _clamp(pv, -1.0, 1.0),
            _clamp(pa, -1.0, 1.0),
            _clamp(expect_pulse, 0.0, 1.0),
            float(is_reply),
            float(is_expr),
            float(is_refl),
            0.0,  # feat[6] permanently zeroed: no engineering waiting latch
            float(has_thought),
            cv,
            cu,
            math.sin(2.0 * math.pi * hour_f / 24.0),
            math.cos(2.0 * math.pi * hour_f / 24.0),
        ]

    def partner_arrived(self) -> None:
        self.thought = None

    def apply_real_event(self, event: Dict[str, object]) -> Tuple[List[float], float]:
        ts_str = str(event["ts"])
        hour, minute, cur_ms = _parse_local_hm(ts_str)
        raw_dt = (
            max(0.0, (cur_ms - _parse_local_hm(self.last_event_ts)[2]) / 3600000.0)
            if self.last_event_ts
            else 0.25
        )
        dt_hours = max(0.25, raw_dt)

        et = str(event["type"])
        pv = float(event.get("pulse_v", 0.0) or 0.0)
        pa = float(event.get("pulse_a", 0.0) or 0.0)
        expect_pulse = resolve_expect_pulse(event)
        is_reply = 0.0
        is_expr = 0.0
        is_refl = 0.0

        if et == "reflected":
            is_refl = 1.0
            expect_pulse = 0.0
            urgency = float(event.get("clue_urgency", 0.0) or 0.0)
            cval = event.get("clue_valence")
            t_val = float(cval) if cval is not None else pv
            ref_raw = event.get("clue_id")
            ref = str(ref_raw).strip() if ref_raw is not None and str(ref_raw).strip() else None
            self.thought = {
                "ts": ts_str,
                "ref": ref,
                "pulseV": _clamp(pv, -1.0, 1.0),
                "pulseA": _clamp(pa, -1.0, 1.0),
                "valence": _clamp(t_val, -1.0, 1.0),
                "urgency": _clamp(urgency, 0.0, 1.0),
            }
            if ref:
                self.reflected_refs = (self.reflected_refs + [ref])[-64:]
            self.active_clue_id = None
            self.active_clue_expires_ts = None
            self.active_clue_valence = 0.25
            self.active_clue_urgency = 0.35
        elif et == "expression_sent":
            is_expr = 1.0
            self.thought = None
            cid = str(event.get("clue_id") or "").strip()
            if cid:
                self.delivered_clue_ids.add(cid)
        elif et == "self_emotional_hook":
            self.thought = None
            if event.get("pulse_v") is None:
                pv = -0.22
            if event.get("pulse_a") is None:
                pa = 0.55
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "partner_reply":
            is_reply = 1.0
            self.thought = None
            if event.get("pulse_v") is None:
                pv = 0.45
            if event.get("pulse_a") is None:
                pa = -0.35
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "calm_chat_closed":
            is_reply = 1.0
            self.thought = None
            if event.get("pulse_v") is None:
                pv = 0.08
            if event.get("pulse_a") is None:
                pa = -0.05
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "partner_declared_busy":
            # Free agency: ordinary reply pulse with zero expectation, NO busy lock.
            is_reply = 1.0
            self.thought = None
            if event.get("pulse_v") is None:
                pv = -0.05
            if event.get("pulse_a") is None:
                pa = -0.25
        elif et == "self_followup_sent":
            is_expr = 1.0
            self.thought = None
            if event.get("pulse_v") is None:
                pv = -0.10
            if event.get("pulse_a") is None:
                pa = -0.18
        elif et in ("time_phase_shift", "schedule_reminder", "memory_fragment_spark"):
            if et != "schedule_reminder":
                self.thought = None
            if event.get("pulse_v") is None:
                pv = 0.08 if et == "time_phase_shift" else (0.12 if et == "schedule_reminder" else 0.28)
            if event.get("pulse_a") is None:
                pa = 0.12 if et == "time_phase_shift" else (0.22 if et == "schedule_reminder" else 0.36)
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "clue_handed_off":
            is_expr = 1.0
            self.thought = None
            cid = str(event.get("clue_id") or self.active_clue_id or "").strip()
            if cid:
                self.delivered_clue_ids.add(cid)
            if event.get("pulse_v") is None:
                pv = 0.05
            if event.get("pulse_a") is None:
                pa = -0.20
        elif et == "alarm_started":
            self.alarm_in_progress = True
        elif et == "alarm_ended":
            self.alarm_in_progress = False

        if et != "reflected":
            if event.get("clue_valence") is not None:
                self.active_clue_valence = _clamp(float(event["clue_valence"]), -1.0, 1.0)
            if event.get("clue_urgency") is not None:
                self.active_clue_urgency = _clamp(float(event["clue_urgency"]), 0.0, 1.0)

        has_thought, _, _, ctx_v, ctx_u = self.thought_context(cur_ms)
        feat = self._raw_feat(
            hour, minute, pv, pa, expect_pulse, is_reply, is_expr, is_refl,
            1.0 if has_thought else 0.0, ctx_v, ctx_u,
        )
        self.last_event_ts = ts_str
        return feat, dt_hours

    def peek_probe(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
        expressed: Optional[str] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[List[float], float, Dict[str, object]]:
        hour, minute, cur_ms = _parse_local_hm(now_ts)
        dt_hours = (
            max(0.0, (cur_ms - _parse_local_hm(self.last_event_ts)[2]) / 3600000.0)
            if self.last_event_ts
            else 0.0
        )
        has_thought, has_refl_thought, has_clue, ctx_v, ctx_u = self.thought_context(
            cur_ms, clue_expires_ts, expressed, can_read
        )
        feat = self._raw_feat(
            hour, minute, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0 if has_thought else 0.0, ctx_v, ctx_u,
        )
        meta = {
            "hour": hour,
            "minute": minute,
            "has_thought": has_thought,
            "has_reflection_thought": has_refl_thought,
            "has_clue": has_clue,
            "alarm_running": bool(alarm_running),
        }
        return feat, dt_hours, meta


def _linear(x: List[float], weight: List[List[float]], bias: List[float]) -> List[float]:
    out = []
    for row, b in zip(weight, bias):
        s = b
        for a, w in zip(x, row):
            s += a * w
        out.append(s)
    return out


def _layer_norm(x: List[float], weight: List[float], bias: List[float], eps: float = 1e-5) -> List[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * w + b for v, w, b in zip(x, weight, bias)]


def _sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v)) if v >= 0.0 else math.exp(v) / (1.0 + math.exp(v))


def _softplus(v: float) -> float:
    return v + math.log1p(math.exp(-v)) if v > 0.0 else math.log1p(math.exp(v))


def _silu(x: List[float]) -> List[float]:
    return [v * _sigmoid(v) for v in x]


def _gelu(x: List[float]) -> List[float]:
    c = math.sqrt(0.5)
    return [0.5 * v * (1.0 + math.erf(v * c)) for v in x]


class PurePythonVACfCEngineV42:
    """Zero-dependency pure-Python runtime for VA-CfC v4.2 with learned expect_head."""

    def __init__(
        self,
        weights_or_path: Union[str, Path, Dict[str, object]],
        sleep_window: Optional[List[str]] = None,
        thr_expression: Optional[float] = None,
        thr_reflection: Optional[float] = None,
    ) -> None:
        if isinstance(weights_or_path, (str, Path)):
            data = json.loads(Path(weights_or_path).read_text(encoding="utf8"))
        else:
            data = weights_or_path
        self.hidden_dim = int(data["hidden_dim"])
        self.thr_expression = float(thr_expression if thr_expression is not None else data.get("thr_expression", DEFAULT_THRESHOLD))
        self.thr_reflection = float(thr_reflection if thr_reflection is not None else data.get("thr_reflection", DEFAULT_THRESHOLD))
        self._base_data = copy.deepcopy(data)
        self.w = self._base_data["weights"]
        self.state = AffectStateV42(sleep_window or data.get("sleep_window_local") or SLEEP_WINDOW_DEFAULT)
        self.h: Optional[List[float]] = None

    def set_adapter(self, delta: Optional[Sequence[float]] = None) -> None:
        from v4_2.adapter import apply_adapter_v42
        if delta is None:
            self.w = self._base_data["weights"]
        else:
            self.w = apply_adapter_v42(self._base_data, delta)["weights"]

    def dump_state(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "h": list(self.h) if self.h is not None else None,
            "lastEventTs": self.state.last_event_ts,
            "activeClueId": self.state.active_clue_id,
            "activeClueExpiresTs": self.state.active_clue_expires_ts,
            "activeClueValence": self.state.active_clue_valence,
            "activeClueUrgency": self.state.active_clue_urgency,
            "deliveredClueIds": sorted(self.state.delivered_clue_ids),
            "alarmInProgress": self.state.alarm_in_progress,
        }
        if self.state.thought is not None:
            out["thought"] = dict(self.state.thought)
        if self.state.reflected_refs:
            out["reflectedRefs"] = list(self.state.reflected_refs)
        return out

    def _step_net(self, feat: List[float], hx: Optional[List[float]], dt_hours: float) -> Tuple[float, float, float, float, float, List[float]]:
        h_prev = hx if hx is not None else [0.0] * self.hidden_dim
        dt = max(0.0, dt_hours)
        w = self.w
        z = _linear(feat + h_prev, w["cell.backbone.0.weight"], w["cell.backbone.0.bias"])
        z = _layer_norm(z, w["cell.backbone.1.weight"], w["cell.backbone.1.bias"])
        z = _silu(z)
        f1 = [math.tanh(v) for v in _linear(z, w["cell.ff1.weight"], w["cell.ff1.bias"])]
        f2 = [math.tanh(v) for v in _linear(z, w["cell.ff2.weight"], w["cell.ff2.bias"])]
        ta = _linear(z, w["cell.time_a.weight"], w["cell.time_a.bias"])
        tb = _linear(z, w["cell.time_b.weight"], w["cell.time_b.bias"])

        h_next = []
        for i in range(self.hidden_dim):
            rate = _softplus(ta[i])
            t_interp = _sigmoid(rate * dt + tb[i])
            decay = math.exp(-rate * dt)
            h_next.append(decay * h_prev[i] + (1.0 - decay) * (f1[i] * (1.0 - t_interp) + f2[i] * t_interp))

        ah = _linear(h_next, w["affect_head.0.weight"], w["affect_head.0.bias"])
        ah = _layer_norm(ah, w["affect_head.1.weight"], w["affect_head.1.bias"])
        ah = _gelu(ah)
        va_raw = _linear(ah, w["affect_head.3.weight"], w["affect_head.3.bias"])
        v = math.tanh(va_raw[0])
        a = math.tanh(va_raw[1])

        eh = _linear(h_next, w["expect_head.0.weight"], w["expect_head.0.bias"])
        eh = _layer_norm(eh, w["expect_head.1.weight"], w["expect_head.1.bias"])
        eh = _gelu(eh)
        exp_raw = _linear(eh, w["expect_head.3.weight"], w["expect_head.3.bias"])
        reply_expect = _sigmoid(exp_raw[0])

        uh = _linear(h_next + [v, a, reply_expect, feat[7], feat[8], feat[9]], w["urge_head.0.weight"], w["urge_head.0.bias"])
        uh = _layer_norm(uh, w["urge_head.1.weight"], w["urge_head.1.bias"])
        uh = _gelu(uh)
        u_raw = _linear(uh, w["urge_head.3.weight"], w["urge_head.3.bias"])
        return v, a, _sigmoid(u_raw[0]), _sigmoid(u_raw[1]), reply_expect, h_next

    def on_event(self, event: Dict[str, object]) -> None:
        feat, dt_hours = self.state.apply_real_event(event)
        _, _, _, _, _, self.h = self._step_net(feat, self.h, dt_hours)

    def probe_raw(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        expressed: Optional[str] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[float, float, float, float, float]:
        if self.h is None:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        feat, dt_hours, _ = self.state.peek_probe(now_ts, clue_expires_ts, False, expressed, can_read)
        v, a, u_expr, u_refl, exp, _ = self._step_net(feat, self.h, dt_hours)
        return (v, a, u_expr, u_refl, exp)

    def _select_action(
        self,
        v: float,
        a: float,
        u_expr: float,
        u_refl: float,
        reply_expect: float,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
        expressed: Optional[str] = None,
        considered: bool = False,
        deferred: bool = False,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, object]:
        _, _, meta = self.state.peek_probe(now_ts, clue_expires_ts, alarm_running, expressed, can_read)
        r4 = lambda x: round(float(x), 4)
        base: Dict[str, object] = {
            "valence": r4(v),
            "arousal": r4(a),
            "mood_label": map_va_to_mood_label(v, a),
            "expression_urge": r4(u_expr),
            "reflection_urge": r4(u_refl),
            "reply_expectation": r4(reply_expect),
            "followup_urge": r4(u_expr),
            "recall_urge": r4(u_refl),
        }
        if in_sleep_window(int(meta["hour"]), int(meta["minute"]), self.state.sleep_window):
            return {**base, "action": "none", "blocked_by": "sleep_window", "clue_id": None}
        refl_due = bool(deferred or u_refl >= self.thr_reflection)
        if self.state.alarm_in_progress or alarm_running:
            out = {**base, "action": "none", "blocked_by": "alarm_in_progress", "clue_id": None}
            if refl_due:
                out["defer_reflection"] = True
            return out
        has_refl_thought = bool(meta["has_reflection_thought"])
        has_clue = bool(meta["has_clue"])
        if u_expr >= self.thr_expression and not deferred and not (considered and refl_due):
            if has_refl_thought and self.state.thought is not None:
                return {**base, "reflection_ts": self.state.thought["ts"], "action": "expression", "blocked_by": None, "clue_id": self.state.thought.get("ref")}
            if has_clue:
                return {**base, "action": "recall", "blocked_by": None, "clue_id": self.state.active_clue_id}
            if reply_expect >= EXPECT_FOLLOWUP_THRESHOLD:
                return {**base, "action": "followup", "blocked_by": None, "clue_id": None}
            return {**base, "action": "expression", "blocked_by": None, "clue_id": None}
        if refl_due:
            return {**base, "action": "reflection", "blocked_by": None, "clue_id": self.state.active_clue_id if has_clue else None}
        return {**base, "action": "none", "blocked_by": None, "clue_id": None}

    def probe(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
        expressed: Optional[str] = None,
        considered: bool = False,
        deferred: bool = False,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, object]:
        v, a, u_expr, u_refl, exp = self.probe_raw(now_ts, clue_expires_ts, expressed, can_read)
        return self._select_action(
            v, a, u_expr, u_refl, exp, now_ts, clue_expires_ts, alarm_running,
            expressed, considered, deferred, can_read,
        )
