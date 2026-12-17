"""12-dim pure factual state machine and zero-dependency pure-Python VA-CfC v4 engine.

Feature layout (INPUT_DIM = 12):
  0: pulse_v                   [-1, 1]  (0 on probe)
  1: pulse_a                   [-1, 1]  (0 on probe)
  2: is_hook                   {0, 1}   (0 on probe)
  3: is_reply_or_close         {0, 1}   (0 on probe)
  4: is_expression_sent        {0, 1}   (0 on probe)
  5: is_reflected              {0, 1}   (0 on probe)
  6: waiting_reply             {0, 1}   (live fact: unanswered hook & not busy)
  7: has_unexpressed_thought   {0, 1}   (live fact: readable unexpressed thought or valid clue)
  8: context_valence           [-1, 1]  (0 when feat[7] == 0)
  9: context_urgency           [0, 1]   (0 when feat[7] == 0)
 10: sin_tod                   [-1, 1]
 11: cos_tod                   [-1, 1]
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

INPUT_DIM = 12
HIDDEN_DIM = 24
BACKBONE_UNITS = 32
URGE_IN_DIM = HIDDEN_DIM + 2 + 4  # h_next (24) + v,a (2) + feat[6:10] (4) = 30
SLEEP_WINDOW_DEFAULT = ["00:00", "07:00"]
DEFAULT_THRESHOLD = 0.45


def _parse_local_hm(iso_ts: str) -> Tuple[int, int, float]:
    m = re.search(r"T(\d{2}):(\d{2})", iso_ts)
    dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    hour = int(m.group(1)) if m else dt.hour
    minute = int(m.group(2)) if m else dt.minute
    return hour, minute, dt.timestamp() * 1000.0


def in_sleep_window(hour: int, minute: int, sw: List[str]) -> bool:
    sh, sm = map(int, sw[0].split(":"))
    eh, em = map(int, sw[1].split(":"))
    cur = hour * 60 + minute
    st = sh * 60 + sm
    en = eh * 60 + em
    return (cur >= st or cur <= en) if st > en else (st <= cur <= en)


def map_va_to_mood_label(v: float, a: float) -> str:
    if abs(v) < 0.14 and abs(a) < 0.14:
        return "calm"
    if v <= -0.14 and a >= 0.14:
        return "anxious_urgent" if a >= 0.32 else "slightly_uneasy"
    if v >= 0.14 and a >= 0.14:
        return "excited_sharing" if a >= 0.30 else "warm_engaged"
    if v <= -0.14 and a < 0.14:
        return "disappointed_fading" if a <= -0.15 else "quiet_pout"
    if v >= 0.14 and a < 0.14:
        return "warm_content"
    return "restless" if a > 0 else "low_energy"


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class AffectStateV4:
    """Minimal factual state for VA-CfC v4; zero leaked decay or elapsed-time formulas."""

    def __init__(self, sleep_window: Optional[List[str]] = None) -> None:
        self.sleep_window: List[str] = list(sleep_window or SLEEP_WINDOW_DEFAULT)
        self.last_event_ts: Optional[str] = None
        self.active_clue_id: Optional[str] = None
        self.active_clue_expires_ts: Optional[str] = None
        self.active_clue_valence: float = 0.25
        self.active_clue_urgency: float = 0.35
        self.delivered_clue_ids: Set[str] = set()
        self.alarm_in_progress: bool = False
        self.unanswered_hook_active: bool = False
        self.partner_busy_active: bool = False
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

    def _thought_context(
        self,
        cur_ms: float,
        clue_expires_override: Optional[str] = None,
        expressed: Optional[str] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[bool, bool, float, float, bool, bool]:
        has_clue, clue_expired, already_delivered = self.clue_status(cur_ms, clue_expires_override)
        th = self.thought
        valid_thought = False
        if th is not None and expressed != th.get("ts"):
            ref = th.get("ref")
            if ref is None or can_read is None or can_read(str(ref)):
                valid_thought = True
        if valid_thought and th is not None:
            cv = _clamp(float(th["valence"]), -1.0, 1.0)
            cu = _clamp(float(th["urgency"]), 0.0, 1.0)
            return True, has_clue, cv, cu, clue_expired, already_delivered
        if has_clue:
            cv = _clamp(self.active_clue_valence, -1.0, 1.0)
            cu = _clamp(self.active_clue_urgency, 0.0, 1.0)
            return True, True, cv, cu, clue_expired, already_delivered
        return False, False, 0.0, 0.0, clue_expired, already_delivered

    def _raw_feat(
        self,
        hour: int,
        minute: int,
        pv: float,
        pa: float,
        is_hook: float,
        is_reply: float,
        is_expr: float,
        is_refl: float,
        waiting_reply: float,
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
            float(is_hook),
            float(is_reply),
            float(is_expr),
            float(is_refl),
            float(waiting_reply),
            float(has_thought),
            cv,
            cu,
            math.sin(2.0 * math.pi * hour_f / 24.0),
            math.cos(2.0 * math.pi * hour_f / 24.0),
        ]

    def partner_arrived(self, busy: bool = False) -> None:
        self.thought = None
        self.unanswered_hook_active = False
        self.partner_busy_active = bool(busy)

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
        pv = float(event.get("pulse_v", 0.0))
        pa = float(event.get("pulse_a", 0.0))
        is_hook = 0.0
        is_reply = 0.0
        is_expr = 0.0
        is_refl = 0.0

        if et == "reflected":
            is_refl = 1.0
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
            cid = event.get("clue_id")
            if cid and str(cid).strip():
                self.delivered_clue_ids.add(str(cid).strip())
            expects = bool(event.get("expectsReply", False))
            self.unanswered_hook_active = expects
            is_hook = 1.0 if expects else 0.0
        elif et == "self_emotional_hook":
            is_hook = 1.0
            self.thought = None
            self.unanswered_hook_active = True
            self.partner_busy_active = False
            pv = float(event.get("pulse_v", -0.22))
            pa = float(event.get("pulse_a", 0.55))
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "partner_reply":
            is_reply = 1.0
            self.thought = None
            self.unanswered_hook_active = False
            self.partner_busy_active = False
            pv = float(event.get("pulse_v", 0.45))
            pa = float(event.get("pulse_a", -0.35))
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "calm_chat_closed":
            is_reply = 1.0
            self.thought = None
            self.unanswered_hook_active = False
            self.partner_busy_active = False
            pv = float(event.get("pulse_v", 0.08))
            pa = float(event.get("pulse_a", -0.05))
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "self_followup_sent":
            is_expr = 1.0
            self.thought = None
            if "expectsReply" in event:
                self.unanswered_hook_active = bool(event["expectsReply"])
            pv = float(event.get("pulse_v", -0.10))
            pa = float(event.get("pulse_a", -0.18))
        elif et == "partner_declared_busy":
            is_reply = 1.0
            self.thought = None
            self.unanswered_hook_active = False
            self.partner_busy_active = True
            pv = float(event.get("pulse_v", -0.05))
            pa = float(event.get("pulse_a", -0.50))
        elif et in ("time_phase_shift", "schedule_reminder", "memory_fragment_spark"):
            self.thought = None
            if et == "time_phase_shift":
                pv = float(event.get("pulse_v", 0.08))
                pa = float(event.get("pulse_a", 0.12))
            elif et == "schedule_reminder":
                pv = float(event.get("pulse_v", 0.12))
                pa = float(event.get("pulse_a", 0.22))
            else:
                pv = float(event.get("pulse_v", 0.28))
                pa = float(event.get("pulse_a", 0.36))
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
            if "expectsReply" in event:
                self.unanswered_hook_active = bool(event["expectsReply"])
            pv = float(event.get("pulse_v", 0.05))
            pa = float(event.get("pulse_a", -0.20))
        elif et == "alarm_started":
            self.alarm_in_progress = True
        elif et == "alarm_ended":
            self.alarm_in_progress = False

        if et != "reflected":
            if event.get("clue_valence") is not None:
                self.active_clue_valence = _clamp(float(event["clue_valence"]), -1.0, 1.0)
            if event.get("clue_urgency") is not None:
                self.active_clue_urgency = _clamp(float(event["clue_urgency"]), 0.0, 1.0)

        has_thought, _, ctx_v, ctx_u, _, _ = self._thought_context(cur_ms)
        waiting = 1.0 if (self.unanswered_hook_active and not self.partner_busy_active) else 0.0
        feat = self._raw_feat(
            hour, minute, pv, pa, is_hook, is_reply, is_expr, is_refl,
            waiting, 1.0 if has_thought else 0.0, ctx_v, ctx_u,
        )
        self.last_event_ts = ts_str
        return feat, dt_hours

    def peek_probe(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
        expressed: Optional[str] = None,
        waiting: Optional[bool] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[List[float], float, Dict[str, object]]:
        hour, minute, cur_ms = _parse_local_hm(now_ts)
        dt_hours = (
            max(0.0, (cur_ms - _parse_local_hm(self.last_event_ts)[2]) / 3600000.0)
            if self.last_event_ts
            else 0.0
        )
        has_thought, has_clue, ctx_v, ctx_u, clue_expired, already_delivered = self._thought_context(
            cur_ms, clue_expires_override=clue_expires_ts, expressed=expressed, can_read=can_read
        )
        waiting_reply = bool(self.unanswered_hook_active and not self.partner_busy_active and waiting is not False)
        feat = self._raw_feat(
            hour, minute, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0 if waiting_reply else 0.0, 1.0 if has_thought else 0.0, ctx_v, ctx_u,
        )
        valid_reflection_thought = bool(
            self.thought is not None
            and expressed != self.thought.get("ts")
            and (self.thought.get("ref") is None or can_read is None or can_read(str(self.thought["ref"])))
        )
        meta = {
            "in_sleep": in_sleep_window(hour, minute, self.sleep_window),
            "alarm_in_progress": bool(self.alarm_in_progress or alarm_running),
            "waiting_reply": waiting_reply,
            "has_unexpressed_thought": has_thought,
            "has_reflection_thought": valid_reflection_thought,
            "reflection_ts": self.thought["ts"] if self.thought else None,
            "reflection_ref": self.thought["ref"] if valid_reflection_thought and self.thought else None,
            "has_valid_clue": has_clue,
            "clue_expired": clue_expired,
            "already_delivered": already_delivered,
            "partner_busy_active": self.partner_busy_active,
            "clue_id": self.active_clue_id if has_clue else None,
        }
        return feat, dt_hours, meta


def _linear(x: List[float], weight: List[List[float]], bias: List[float]) -> List[float]:
    return [bias[i] + sum(row[j] * x[j] for j in range(len(x))) for i, row in enumerate(weight)]


def _layer_norm(x: List[float], weight: List[float], bias: List[float], eps: float = 1e-5) -> List[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(x[i] - mean) * inv * weight[i] + bias[i] for i in range(n)]


def _sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v)) if v >= 0.0 else math.exp(v) / (1.0 + math.exp(v))


def _softplus(v: float) -> float:
    return v + math.log1p(math.exp(-v)) if v > 0.0 else math.log1p(math.exp(v))


def _gelu(x: List[float]) -> List[float]:
    c = math.sqrt(0.5)
    return [0.5 * v * (1.0 + math.erf(v * c)) for v in x]


def _silu(x: List[float]) -> List[float]:
    return [v * _sigmoid(v) for v in x]


class PurePythonVACfCEngineV4:
    """Zero-dependency pure-Python VA-CfC v4 runtime matching PyTorch and TypeScript."""

    def __init__(
        self,
        weights_or_path: Union[Dict[str, object], str, Path],
        sleep_window: Optional[List[str]] = None,
        thr_expression: Optional[float] = None,
        thr_reflection: Optional[float] = None,
    ) -> None:
        if isinstance(weights_or_path, (str, Path)):
            cfg = json.loads(Path(weights_or_path).read_text(encoding="utf-8"))
        else:
            cfg = weights_or_path
        if int(cfg["input_dim"]) != INPUT_DIM:
            raise ValueError(f"Expected input_dim={INPUT_DIM}, got {cfg['input_dim']}")
        self.hidden_dim: int = int(cfg["hidden_dim"])
        self.thr_expression: float = float(
            thr_expression if thr_expression is not None else cfg.get("thr_expression", cfg.get("thr_followup", DEFAULT_THRESHOLD))
        )
        self.thr_reflection: float = float(
            thr_reflection if thr_reflection is not None else cfg.get("thr_reflection", cfg.get("thr_recall", DEFAULT_THRESHOLD))
        )
        self.w: Dict[str, object] = cfg["weights"]
        self.state = AffectStateV4(sleep_window or cfg.get("sleep_window_local"))
        self.h: Optional[List[float]] = None

    def step_net(self, feat: List[float], hx: Optional[List[float]], dt_hours: float) -> Tuple[float, float, float, float, List[float]]:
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
        h_next = [0.0] * self.hidden_dim
        for i in range(self.hidden_dim):
            rate = _softplus(ta[i])
            t_interp = _sigmoid(rate * dt + tb[i])
            decay = math.exp(-rate * dt)
            h_next[i] = decay * h_prev[i] + (1.0 - decay) * (f1[i] * (1.0 - t_interp) + f2[i] * t_interp)
        ah = _linear(h_next, w["affect_head.0.weight"], w["affect_head.0.bias"])
        ah = _layer_norm(ah, w["affect_head.1.weight"], w["affect_head.1.bias"])
        ah = _gelu(ah)
        va_raw = _linear(ah, w["affect_head.3.weight"], w["affect_head.3.bias"])
        v, a = math.tanh(va_raw[0]), math.tanh(va_raw[1])
        uh = _linear(h_next + [v, a, feat[6], feat[7], feat[8], feat[9]], w["urge_head.0.weight"], w["urge_head.0.bias"])
        uh = _layer_norm(uh, w["urge_head.1.weight"], w["urge_head.1.bias"])
        uh = _gelu(uh)
        u_raw = _linear(uh, w["urge_head.3.weight"], w["urge_head.3.bias"])
        return v, a, _sigmoid(u_raw[0]), _sigmoid(u_raw[1]), h_next

    def on_event(self, event: Dict[str, object]) -> None:
        feat, dt_hours = self.state.apply_real_event(event)
        _, _, _, _, self.h = self.step_net(feat, self.h, dt_hours)

    def probe(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
        expressed: Optional[str] = None,
        waiting: Optional[bool] = None,
        considered: bool = False,
        deferred: bool = False,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, object]:
        feat, dt_hours, meta = self.state.peek_probe(
            now_ts,
            clue_expires_ts=clue_expires_ts,
            alarm_running=alarm_running,
            expressed=expressed,
            waiting=waiting,
            can_read=can_read,
        )
        if self.h is None:
            blocked = (
                "sleep_window" if meta["in_sleep"]
                else "alarm_in_progress" if meta["alarm_in_progress"]
                else "partner_busy" if meta["partner_busy_active"]
                else None
            )
            return {
                "valence": 0.0,
                "arousal": 0.0,
                "mood_label": "calm",
                "expression_urge": 0.0,
                "reflection_urge": 0.0,
                "followup_urge": 0.0,
                "recall_urge": 0.0,
                "reflection_ts": None,
                "action": "none",
                "blocked_by": blocked,
                "clue_id": None,
            }
        v, a, u_expr, u_refl, _ = self.step_net(feat, self.h, dt_hours)
        r4 = lambda x: round(x, 4)
        base = {
            "valence": r4(v),
            "arousal": r4(a),
            "mood_label": map_va_to_mood_label(v, a),
            "expression_urge": r4(u_expr),
            "reflection_urge": r4(u_refl),
            "followup_urge": r4(u_expr),
            "recall_urge": r4(u_refl),
            "reflection_ts": meta["reflection_ts"],
        }
        if meta["in_sleep"]:
            return {**base, "action": "none", "blocked_by": "sleep_window", "clue_id": None}
        reflection_due = bool(deferred or u_refl >= self.thr_reflection)
        if meta["alarm_in_progress"]:
            out = {**base, "action": "none", "blocked_by": "alarm_in_progress", "clue_id": None}
            if reflection_due and not meta["partner_busy_active"]:
                out["defer_reflection"] = True
            return out
        if meta["partner_busy_active"]:
            return {**base, "action": "none", "blocked_by": "partner_busy", "clue_id": None}

        eligible_expr = bool(meta["waiting_reply"] or meta["has_unexpressed_thought"])
        if eligible_expr and u_expr >= self.thr_expression and not deferred and not (considered and reflection_due):
            if meta["has_reflection_thought"] and (not meta["waiting_reply"] or meta["reflection_ref"] is not None):
                return {**base, "action": "expression", "blocked_by": None, "clue_id": meta["reflection_ref"]}
            if meta["waiting_reply"]:
                return {**base, "action": "followup", "blocked_by": None, "clue_id": None}
            if meta["has_reflection_thought"]:
                return {**base, "action": "expression", "blocked_by": None, "clue_id": meta["reflection_ref"]}
            if meta["has_valid_clue"]:
                return {**base, "action": "recall", "blocked_by": None, "clue_id": meta["clue_id"]}
        if reflection_due:
            return {**base, "action": "reflection", "blocked_by": None, "clue_id": meta["clue_id"] if meta["has_valid_clue"] else None}
        return {**base, "action": "none", "blocked_by": None, "clue_id": None}
