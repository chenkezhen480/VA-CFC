"""DSH-World Dual-Axis Continuous-Time Affect CfC v3 Runtime (Zero-Dependency Pure Python).

Outputs live continuous emotional coordinates (V, A) in [-1, +1]^2 + readable mood label
+ dual-channel action decision (`followup` / `recall` / `none`) with full safety locks:
- ZERO leaked decay/pacing formulas in input (true liquid hidden state `h`)
- Stateless read-only `probe(now)` (zero polling-rate drift)
- Single-delivery lock (`clue_handed_off`)
- Full-cycle self-scheduled alarm lock (`alarm_started` / `alarm_ended`)
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def _linear(x: List[float], weight: List[List[float]], bias: List[float]) -> List[float]:
    return [sum(w_ij * x_j for w_ij, x_j in zip(row, x)) + b_i for row, b_i in zip(weight, bias)]


def _layernorm(x: List[float], weight: List[float], bias: List[float], eps: float = 1e-5) -> List[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * w + b for v, w, b in zip(x, weight, bias)]


def _sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v)) if v >= 0 else math.exp(v) / (1.0 + math.exp(v))


def _silu(x: List[float]) -> List[float]:
    return [v * _sigmoid(v) for v in x]


def _gelu(x: List[float]) -> List[float]:
    c = math.sqrt(0.5)
    return [0.5 * v * (1.0 + math.erf(v * c)) for v in x]


def _softplus(v: float) -> float:
    return v + math.log1p(math.exp(-v)) if v > 0 else math.log1p(math.exp(v))


def _in_sleep_window(dt_obj: datetime, sleep_window: List[str]) -> bool:
    sh, sm = map(int, sleep_window[0].split(":"))
    eh, em = map(int, sleep_window[1].split(":"))
    cur = dt_obj.hour * 60 + dt_obj.minute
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


class PurePythonVACfCEngineV3:
    """Zero-dependency Pure Python runtime for Dual-Axis Liquid Affect CfC v3."""

    def __init__(self, weights_json_path: str | Path, sleep_window_local: Optional[List[str]] = None) -> None:
        with Path(weights_json_path).open("r", encoding="utf-8") as f:
            data = json.load(f)

        self.hidden_dim: int = int(data["hidden_dim"])
        self.thr_followup: float = float(data.get("thr_followup", 0.45))
        self.thr_recall: float = float(data.get("thr_recall", 0.45))
        self.sleep_window: List[str] = list(sleep_window_local or data.get("sleep_window_local", ["00:00", "07:00"]))
        self.near_alarm_yield_min: float = float(data.get("near_alarm_yield_min", 20.0))
        self.w: Dict[str, object] = data["weights"]

        self.h: Optional[List[float]] = None
        self.last_event_ts: Optional[str] = None
        self.active_clue_id: Optional[str] = None
        self.active_clue_expires_ts: Optional[str] = None
        self.active_clue_valence: float = 0.25
        self.active_clue_urgency: float = 0.35
        self.delivered_clue_ids: Set[str] = set()
        self.alarm_in_progress: bool = False
        self.unanswered_hook_active: bool = False
        self.partner_busy_active: bool = False

    def _clue_status(self, cur_ts: datetime, clue_expires_override: Optional[str] = None) -> Tuple[bool, bool, bool]:
        if not self.active_clue_id or not str(self.active_clue_id).strip():
            return False, False, False
        if self.active_clue_id in self.delivered_clue_ids:
            return False, False, True
        exp_str = (
            clue_expires_override
            if (clue_expires_override is not None and str(clue_expires_override).strip())
            else self.active_clue_expires_ts
        )
        if exp_str and cur_ts > datetime.fromisoformat(exp_str):
            return False, True, False
        return True, False, False

    def _raw_feat(
        self,
        cur_ts: datetime,
        pv: float,
        pa: float,
        is_hook: float,
        is_reply: float,
        is_fu: float,
        has_clue: float,
        clue_v: float = 0.0,
        clue_u: float = 0.0,
    ) -> List[float]:
        hour_f = cur_ts.hour + cur_ts.minute / 60.0
        cv = max(-1.0, min(1.0, float(clue_v))) if has_clue > 0.5 else 0.0
        cu = max(0.0, min(1.0, float(clue_u))) if has_clue > 0.5 else 0.0
        return [
            max(-1.0, min(1.0, float(pv))),
            max(-1.0, min(1.0, float(pa))),
            float(is_hook),
            float(is_reply),
            float(is_fu),
            float(has_clue),
            cv,
            cu,
            math.sin(2.0 * math.pi * hour_f / 24.0),
            math.cos(2.0 * math.pi * hour_f / 24.0),
        ]

    def _step_net(self, feat: List[float], hx: Optional[List[float]], dt_hours: float) -> Tuple[float, float, float, float, List[float]]:
        w = self.w
        if hx is None:
            hx = [0.0] * self.hidden_dim
        dt = max(0.0, float(dt_hours))

        z = _linear(feat + hx, w["cell.backbone.0.weight"], w["cell.backbone.0.bias"])
        z = _layernorm(z, w["cell.backbone.1.weight"], w["cell.backbone.1.bias"])
        z = _silu(z)

        f1 = [math.tanh(v) for v in _linear(z, w["cell.ff1.weight"], w["cell.ff1.bias"])]
        f2 = [math.tanh(v) for v in _linear(z, w["cell.ff2.weight"], w["cell.ff2.bias"])]
        ta = _linear(z, w["cell.time_a.weight"], w["cell.time_a.bias"])
        tb = _linear(z, w["cell.time_b.weight"], w["cell.time_b.bias"])

        h_next: List[float] = []
        for i in range(self.hidden_dim):
            rate = _softplus(ta[i])
            t_interp = _sigmoid(rate * dt + tb[i])
            decay = math.exp(-rate * dt)
            h_next.append(decay * hx[i] + (1.0 - decay) * (f1[i] * (1.0 - t_interp) + f2[i] * t_interp))

        ah = _linear(h_next, w["affect_head.0.weight"], w["affect_head.0.bias"])
        ah = _layernorm(ah, w["affect_head.1.weight"], w["affect_head.1.bias"])
        ah = _gelu(ah)
        va_raw = _linear(ah, w["affect_head.3.weight"], w["affect_head.3.bias"])
        v_t, a_t = math.tanh(va_raw[0]), math.tanh(va_raw[1])

        uh = _linear(h_next + [v_t, a_t, feat[5], feat[6], feat[7]], w["urge_head.0.weight"], w["urge_head.0.bias"])
        uh = _layernorm(uh, w["urge_head.1.weight"], w["urge_head.1.bias"])
        uh = _gelu(uh)
        u_raw = _linear(uh, w["urge_head.3.weight"], w["urge_head.3.bias"])
        uf, ur = _sigmoid(u_raw[0]), _sigmoid(u_raw[1])
        return v_t, a_t, uf, ur, h_next

    def on_event(self, event: Dict[str, object]) -> None:
        ts_str = str(event["ts"])
        cur_ts = datetime.fromisoformat(ts_str)
        raw_dt = (
            max(0.0, (cur_ts - datetime.fromisoformat(self.last_event_ts)).total_seconds() / 3600.0)
            if self.last_event_ts
            else 0.25
        )
        dt_hours = max(0.25, raw_dt)
        et = str(event["type"])
        pv = float(event.get("pulse_v", 0.0))
        pa = float(event.get("pulse_a", 0.0))
        is_hook = is_reply = is_fu = 0.0

        if et == "self_emotional_hook":
            is_hook = 1.0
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
            self.unanswered_hook_active = False
            self.partner_busy_active = False
            pv = float(event.get("pulse_v", 0.08))
            pa = float(event.get("pulse_a", -0.05))
            if "clue_id" in event:
                self.active_clue_id = str(event["clue_id"]) if event["clue_id"] else None
            if "expires_ts" in event:
                self.active_clue_expires_ts = str(event["expires_ts"]) if event["expires_ts"] else None
        elif et == "self_followup_sent":
            if "expectsReply" in event:
                self.unanswered_hook_active = bool(event["expectsReply"])
            is_fu = 1.0
            pv = float(event.get("pulse_v", -0.10))
            pa = float(event.get("pulse_a", -0.18))
        elif et == "partner_declared_busy":
            is_reply = 1.0
            self.unanswered_hook_active = False
            self.partner_busy_active = True
            pv = float(event.get("pulse_v", -0.05))
            pa = float(event.get("pulse_a", -0.50))
        elif et in ("time_phase_shift", "schedule_reminder", "memory_fragment_spark"):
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

        if "clue_valence" in event and event["clue_valence"] is not None:
            self.active_clue_valence = max(-1.0, min(1.0, float(event["clue_valence"])))
        if "clue_urgency" in event and event["clue_urgency"] is not None:
            self.active_clue_urgency = max(0.0, min(1.0, float(event["clue_urgency"])))
        has_clue, _, _ = self._clue_status(cur_ts)
        feat = self._raw_feat(cur_ts, pv, pa, is_hook, is_reply, is_fu, 1.0 if has_clue else 0.0, self.active_clue_valence, self.active_clue_urgency)
        _, _, _, _, self.h = self._step_net(feat, self.h, dt_hours)
        self.last_event_ts = ts_str

    def probe(
        self,
        now_ts: str,
        minutes_to_alarm: Optional[float] = None,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
    ) -> Dict[str, object]:
        cur_ts = datetime.fromisoformat(now_ts)
        dt_hours = (
            max(0.0, (cur_ts - datetime.fromisoformat(self.last_event_ts)).total_seconds() / 3600.0)
            if self.last_event_ts
            else 0.0
        )
        has_clue, clue_expired, already_delivered = self._clue_status(cur_ts, clue_expires_override=clue_expires_ts)
        feat = self._raw_feat(cur_ts, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 if has_clue else 0.0, self.active_clue_valence, self.active_clue_urgency)
        v_t, a_t, uf, ur, _ = self._step_net(feat, self.h, dt_hours)

        base = {
            "valence": round(v_t, 4),
            "arousal": round(a_t, 4),
            "mood_label": map_va_to_mood_label(v_t, a_t),
            "followup_urge": round(uf, 4),
            "recall_urge": round(ur, 4),
        }

        if _in_sleep_window(cur_ts, self.sleep_window):
            return {**base, "action": "none", "blocked_by": "sleep_window", "clue_id": None}
        if self.alarm_in_progress or alarm_running:
            return {**base, "action": "none", "blocked_by": "alarm_in_progress", "clue_id": None}
        if minutes_to_alarm is not None and minutes_to_alarm <= self.near_alarm_yield_min:
            return {**base, "action": "none", "blocked_by": "near_alarm", "clue_id": None}

        if (not self.partner_busy_active) and self.unanswered_hook_active and uf >= self.thr_followup:
            return {**base, "action": "followup", "blocked_by": None, "clue_id": None}

        if ur >= self.thr_recall:
            if has_clue and self.active_clue_id:
                return {**base, "action": "recall", "blocked_by": None, "clue_id": self.active_clue_id}
            blocked = (
                "clue_already_delivered" if already_delivered
                else ("clue_expired" if clue_expired else "no_valid_clue")
            )
            return {**base, "action": "none", "blocked_by": blocked, "clue_id": None}

        blocked = (
            "partner_busy" if self.partner_busy_active
            else ("clue_already_delivered" if already_delivered else ("clue_expired" if clue_expired else None))
        )
        return {**base, "action": "none", "blocked_by": blocked, "clue_id": None}

    def dump_state(self) -> Dict[str, object]:
        return {
            "h": list(self.h) if self.h is not None else None,
            "last_event_ts": self.last_event_ts,
            "active_clue_id": self.active_clue_id,
            "active_clue_expires_ts": self.active_clue_expires_ts,
            "active_clue_valence": self.active_clue_valence,
            "active_clue_urgency": self.active_clue_urgency,
            "delivered_clue_ids": sorted(self.delivered_clue_ids),
            "alarm_in_progress": self.alarm_in_progress,
            "unanswered_hook_active": self.unanswered_hook_active,
            "partner_busy_active": self.partner_busy_active,
        }

    def load_state(self, data: Dict[str, object]) -> None:
        h_list = data.get("h")
        self.h = [float(v) for v in h_list] if h_list is not None else None
        self.last_event_ts = data.get("last_event_ts")
        self.active_clue_id = data.get("active_clue_id")
        self.active_clue_expires_ts = data.get("active_clue_expires_ts")
        self.active_clue_valence = float(data.get("active_clue_valence", 0.25))
        self.active_clue_urgency = float(data.get("active_clue_urgency", 0.35))
        self.delivered_clue_ids = set(data.get("delivered_clue_ids", []))
        self.alarm_in_progress = bool(data.get("alarm_in_progress", False))
        self.unanswered_hook_active = bool(data.get("unanswered_hook_active", False))
        self.partner_busy_active = bool(data.get("partner_busy_active", False))


class PurePythonSemanticVAHead:
    """Zero-dependency Pure Python runtime for SemanticVAHead v4.3 (MRL-128 -> (pulse_v, pulse_a)).

    Accepts any L2-normalized 128-dim embedding vector from stock Qwen3-Embedding-0.6B
    (local GPU, Ollama, vLLM, llama.cpp, or HuggingFace TEI).
    """

    def __init__(self, weights_json_path: str | Path) -> None:
        raw = json.loads(Path(weights_json_path).read_text(encoding="utf-8"))
        self.version: str = str(raw.get("version", "semantic_va_head_v4_3_ctx"))
        self.backbone: str = str(raw.get("backbone", "Qwen/Qwen3-Embedding-0.6B"))
        self.mrl_dim: int = int(raw.get("mrl_dim", 128))
        self.instruction: str = str(raw.get("instruction", ""))
        self.w: Dict[str, Any] = raw["weights"]
        self.clue_prototypes: Dict[str, List[float]] = raw.get("clue_tone_prototypes", {})

    @staticmethod
    def format_prompt(prev_text: Optional[str], curr_text: str, instruction: str = "") -> str:
        p = prev_text.strip() if (prev_text and prev_text.strip()) else "(none)"
        body = f"Prev: {p}\nCurr: {curr_text.strip()}"
        return f"{instruction}{body}" if instruction else body

    def format_for_embedding(self, prev_text: Optional[str], curr_text: str) -> str:
        return self.format_prompt(prev_text, curr_text, self.instruction)

    def predict_va(self, embedding: List[float]) -> Tuple[float, float]:
        if len(embedding) < self.mrl_dim:
            raise ValueError(f"Expected embedding dim >= {self.mrl_dim}, got {len(embedding)}")
        vec = [float(v) for v in embedding[: self.mrl_dim]]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        h = _linear(vec, self.w["net.0.weight"], self.w["net.0.bias"])
        h = _layernorm(h, self.w["net.1.weight"], self.w["net.1.bias"])
        h = _gelu(h)
        out = _linear(h, self.w["net.4.weight"], self.w["net.4.bias"])
        return math.tanh(out[0]), math.tanh(out[1])

    def predict_clue_tone(self, embedding: List[float]) -> Tuple[float, float]:
        """Pure-vector clue tone scoring (Option B: zero main-LLM calls).
        Returns (clue_valence in [-0.8, +0.8], clue_urgency in [0.12, 0.95]).
        """
        if len(embedding) < self.mrl_dim:
            raise ValueError(f"Expected embedding dim >= {self.mrl_dim}, got {len(embedding)}")
        vec = [float(v) for v in embedding[: self.mrl_dim]]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        p_light = self.clue_prototypes.get("lighthearted")
        p_care = self.clue_prototypes.get("caring_urgent")
        if p_light and p_care:
            dot_l = sum(a * b for a, b in zip(vec, p_light))
            dot_c = sum(a * b for a, b in zip(vec, p_care))
            diff = dot_l - dot_c
            clue_v = max(-0.80, min(0.80, math.tanh(diff * 5.0)))
            clue_u = max(0.12, min(0.95, 0.50 - 0.45 * math.tanh(diff * 6.0)))
            return round(clue_v, 4), round(clue_u, 4)
        v, a = self.predict_va(vec)
        clue_u = max(0.12, min(0.95, 0.55 + 0.40 * abs(v) if v < 0 else 0.20 + 0.15 * max(0.0, a)))
        return round(v, 4), round(clue_u, 4)


class PurePythonSemanticVACfCPipeline:
    """Zero-dependency end-to-end pipeline: 128-dim Qwen3 embedding -> SemanticVAHead v4.3 -> VA-CfC v3.1."""

    def __init__(
        self,
        semantic_head_json: str | Path,
        va_cfc_json: str | Path,
        sleep_window_local: Optional[List[str]] = None,
    ) -> None:
        self.head = PurePythonSemanticVAHead(semantic_head_json)
        self.cfc = PurePythonVACfCEngineV3(va_cfc_json, sleep_window_local=sleep_window_local)

    def format_for_embedding(self, prev_text: Optional[str], curr_text: str) -> str:
        return self.head.format_for_embedding(prev_text, curr_text)

    def on_embedded_message(
        self,
        embedding: List[float],
        ts: str,
        event_type: str = "partner_reply",
        clue_id: Optional[str] = None,
        expires_ts: Optional[str] = None,
        clue_valence: Optional[float] = None,
        clue_urgency: Optional[float] = None,
    ) -> Dict[str, float]:
        pv, pa = self.head.predict_va(embedding)
        ev: Dict[str, object] = {"ts": ts, "type": event_type, "pulse_v": pv, "pulse_a": pa}
        if clue_id is not None:
            ev["clue_id"] = clue_id
        if expires_ts is not None:
            ev["expires_ts"] = expires_ts
        if clue_valence is not None:
            ev["clue_valence"] = clue_valence
        if clue_urgency is not None:
            ev["clue_urgency"] = clue_urgency
        self.cfc.on_event(ev)
        return {"pulse_v": pv, "pulse_a": pa}

    def on_embedded_clue(
        self,
        embedding: List[float],
        clue_id: str,
        ts: str,
        expires_ts: Optional[str] = None,
        event_type: str = "memory_fragment_spark",
    ) -> Dict[str, float]:
        """Register a clue from its 128-dim Qwen3 vector with automatic (clue_valence, clue_urgency)."""
        cv, cu = self.head.predict_clue_tone(embedding)
        pv = 0.02 if cv >= 0.0 else -0.04
        pa = 0.04 if cv >= 0.0 else 0.14
        ev: Dict[str, object] = {
            "ts": ts,
            "type": event_type,
            "pulse_v": pv,
            "pulse_a": pa,
            "clue_id": clue_id,
            "clue_valence": cv,
            "clue_urgency": cu,
        }
        if expires_ts is not None:
            ev["expires_ts"] = expires_ts
        self.cfc.on_event(ev)
        return {"clue_valence": cv, "clue_urgency": cu}

    def on_event(self, event: Dict[str, object]) -> None:
        self.cfc.on_event(event)

    def probe(self, now_ts: str, **kwargs: Any) -> Dict[str, object]:
        return self.cfc.probe(now_ts, **kwargs)

    def dump_state(self) -> Dict[str, object]:
        return self.cfc.dump_state()

    def load_state(self, data: Dict[str, object]) -> None:
        self.cfc.load_state(data)
