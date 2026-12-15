"""Dual-axis continuous-time affect model and synthetic trajectory training.

The cell receives ten features: pulse valence and arousal, hook, reply,
follow-up, valid-clue flags, clue valence and urgency, and time-of-day sine
and cosine. Probes read the state without advancing the event history.
"""
from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


INPUT_DIM = 10
HIDDEN_DIM = 24
BACKBONE_UNITS = 32
SLEEP_WINDOW_DEFAULT = ["00:00", "07:00"]
NEAR_ALARM_YIELD_MIN = 20.0


def _in_sleep_window(dt_obj: datetime, sleep_window: List[str]) -> bool:
    sh, sm = map(int, sleep_window[0].split(":"))
    eh, em = map(int, sleep_window[1].split(":"))
    cur = dt_obj.hour * 60 + dt_obj.minute
    st = sh * 60 + sm
    en = eh * 60 + em
    return (cur >= st or cur <= en) if st > en else (st <= cur <= en)


def _fmt_ts(dt_obj: datetime) -> str:
    return dt_obj.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def map_va_to_mood_label(v: float, a: float) -> str:
    """Translate continuous (V, A) in [-1, 1]^2 into readable mood state for main LLM."""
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


# ---------------------------------------------------------------------------
# 1. Pure Raw-Event State Machine (ZERO Leaked Decay / Pacing Formulas)
# ---------------------------------------------------------------------------
class AffectStateV3:
    """Minimal factual state tracking ONLY event timestamps, clue validity, and alarm locks.
    All emotional dynamics (decay, rebound, multi-step fading, recall rise) live INSIDE CfC `h`!
    """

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

    def _clue_status(
        self, cur_ts: datetime, clue_expires_override: Optional[str] = None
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
        if exp_str and cur_ts > datetime.fromisoformat(exp_str):
            return False, True, False
        return True, False, False

    def _raw_feat(
        self,
        cur_ts: datetime,
        pulse_v: float,
        pulse_a: float,
        is_hook: float,
        is_reply_or_close: float,
        is_followup_sent: float,
        has_valid_clue: float,
        clue_valence: float = 0.0,
        clue_urgency: float = 0.0,
    ) -> List[float]:
        hour_f = cur_ts.hour + cur_ts.minute / 60.0
        sin_tod = math.sin(2.0 * math.pi * hour_f / 24.0)
        cos_tod = math.cos(2.0 * math.pi * hour_f / 24.0)
        cv = max(-1.0, min(1.0, float(clue_valence))) if has_valid_clue > 0.5 else 0.0
        cu = max(0.0, min(1.0, float(clue_urgency))) if has_valid_clue > 0.5 else 0.0
        return [
            max(-1.0, min(1.0, float(pulse_v))),
            max(-1.0, min(1.0, float(pulse_a))),
            float(is_hook),
            float(is_reply_or_close),
            float(is_followup_sent),
            float(has_valid_clue),
            cv,
            cu,
            sin_tod,
            cos_tod,
        ]

    def apply_real_event(self, event: Dict[str, object]) -> Tuple[List[float], float]:
        ts_str = str(event["ts"])
        cur_ts = datetime.fromisoformat(ts_str)
        raw_dt = (
            max(0.0, (cur_ts - datetime.fromisoformat(self.last_event_ts)).total_seconds() / 3600.0)
            if self.last_event_ts
            else 0.25
        )
        # Discrete events always inject at least a 0.25h impulse step so dt=0 never zeroes out the first/rapid message
        dt_hours = max(0.25, raw_dt)

        et = str(event["type"])
        pv = float(event.get("pulse_v", 0.0))
        pa = float(event.get("pulse_a", 0.0))
        is_hook = 0.0
        is_reply = 0.0
        is_fu = 0.0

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
        feat = self._raw_feat(
            cur_ts, pv, pa, is_hook, is_reply, is_fu, 1.0 if has_clue else 0.0,
            self.active_clue_valence, self.active_clue_urgency,
        )
        self.last_event_ts = ts_str
        return feat, dt_hours

    def peek_probe(
        self,
        now_ts: str,
        minutes_to_alarm: Optional[float] = None,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
    ) -> Tuple[List[float], float, Dict[str, object]]:
        """Read-only probe with ZERO impulse / ZERO leaked history in input vector."""
        cur_ts = datetime.fromisoformat(now_ts)
        dt_hours = (
            max(0.0, (cur_ts - datetime.fromisoformat(self.last_event_ts)).total_seconds() / 3600.0)
            if self.last_event_ts
            else 0.0
        )
        has_clue, clue_expired, already_delivered = self._clue_status(cur_ts, clue_expires_override=clue_expires_ts)
        # Notice: pulse_v=0, pulse_a=0, is_hook=0, is_reply=0, is_fu=0!
        # All emotional memory comes strictly from CfC hidden state `h` + `dt_hours`!
        feat = self._raw_feat(
            cur_ts, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 if has_clue else 0.0,
            self.active_clue_valence, self.active_clue_urgency,
        )
        meta = {
            "in_sleep": _in_sleep_window(cur_ts, self.sleep_window),
            "alarm_in_progress": bool(self.alarm_in_progress or alarm_running),
            "near_alarm": (minutes_to_alarm is not None and minutes_to_alarm <= NEAR_ALARM_YIELD_MIN),
            "has_valid_clue": has_clue,
            "clue_expired": clue_expired,
            "already_delivered": already_delivered,
            "unanswered_hook_active": self.unanswered_hook_active,
            "partner_busy_active": self.partner_busy_active,
            "clue_id": self.active_clue_id if has_clue else None,
        }
        return feat, dt_hours, meta


# ---------------------------------------------------------------------------
# 2. Brand-New Liquid Dual-Axis Affect CfC (`VACfCNet`, No ncps)
# ---------------------------------------------------------------------------
class LiquidCfCCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, backbone_units: int = BACKBONE_UNITS) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.backbone = nn.Sequential(
            nn.Linear(input_size + hidden_size, backbone_units),
            nn.LayerNorm(backbone_units),
            nn.SiLU(),
        )
        self.ff1 = nn.Linear(backbone_units, hidden_size)
        self.ff2 = nn.Linear(backbone_units, hidden_size)
        self.time_a = nn.Linear(backbone_units, hidden_size)
        self.time_b = nn.Linear(backbone_units, hidden_size)
        nn.init.constant_(self.time_b.bias, -0.4)

    def forward(self, x: torch.Tensor, hx: Optional[torch.Tensor], dt: torch.Tensor) -> torch.Tensor:
        if hx is None:
            hx = torch.zeros(x.size(0), self.hidden_size, device=x.device, dtype=x.dtype)
        z = self.backbone(torch.cat([x, hx], dim=-1))
        f1 = torch.tanh(self.ff1(z))
        f2 = torch.tanh(self.ff2(z))
        rate = F.softplus(self.time_a(z))
        t_interp = torch.sigmoid(rate * dt + self.time_b(z))
        decay = torch.exp(-rate * dt)
        return decay * hx + (1.0 - decay) * (f1 * (1.0 - t_interp) + f2 * t_interp)


class VACfCNet(nn.Module):
    """Brand-new Dual-Axis Continuous-Time Affect CfC.
    Outputs:
      - valence V(t) in [-1, +1]
      - arousal A(t) in [-1, +1]
      - followup_urge in [0, 1] (computed directly from liquid state + V/A)
      - recall_urge in [0, 1] (computed directly from liquid state + V/A + has_valid_clue)
    """

    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = LiquidCfCCell(input_size=INPUT_DIM, hidden_size=hidden_dim, backbone_units=BACKBONE_UNITS)
        self.affect_head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 2),
        )
        self.urge_head = nn.Sequential(
            nn.Linear(hidden_dim + 5, 16),  # h_next + (V, A, has_valid_clue, clue_v, clue_u)
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 2),  # [followup_urge, recall_urge]
        )

    def step_tensor(
        self,
        feat: torch.Tensor,
        hx: Optional[torch.Tensor],
        dt_hours: float,
        force_zero_h: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if force_zero_h:
            hx = None
        x = feat.unsqueeze(0)
        dt = torch.tensor([[max(0.0, float(dt_hours))]], dtype=torch.float32, device=feat.device)
        h_next = self.cell(x, hx, dt)
        va = torch.tanh(self.affect_head(h_next)).squeeze(0)
        v_t, a_t = va[0], va[1]
        clue_feats = feat[5:8]
        urge_in = torch.cat([h_next.squeeze(0), va, clue_feats], dim=-1)
        urges = torch.sigmoid(self.urge_head(urge_in))
        return v_t, a_t, urges[0], urges[1], h_next

    def forward_trajectory(
        self, traj: dict, force_zero_h: bool = False
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Exact stateless-probe forward pass identical to runtime."""
        st = AffectStateV3(sleep_window=traj.get("sleep_window_local", SLEEP_WINDOW_DEFAULT))
        h: Optional[torch.Tensor] = None
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for ev in traj["events"]:
            if ev["type"] == "probe":
                feat_list, dt_h, _ = st.peek_probe(
                    now_ts=str(ev["ts"]),
                    minutes_to_alarm=ev.get("minutes_to_alarm"),
                    clue_expires_ts=ev.get("clue_expires_ts"),
                    alarm_running=bool(ev.get("alarm_running", False)),
                )
                feat = torch.tensor(feat_list, dtype=torch.float32)
                v_t, a_t, uf, ur, _ = self.step_tensor(feat, h, dt_h, force_zero_h=force_zero_h)
                out[str(ev["ts"])] = (v_t, a_t, uf, ur)
            else:
                feat_list, dt_h = st.apply_real_event(ev)
                feat = torch.tensor(feat_list, dtype=torch.float32)
                _, _, _, _, h = self.step_tensor(feat, h, dt_h, force_zero_h=force_zero_h)

        return out


# ---------------------------------------------------------------------------
# 3. Dual-Axis Affect Dynamics Dataset (84 Trajectories, 6 Emotional Arcs)
# ---------------------------------------------------------------------------
def generate_va_dataset(seed: int = 2026) -> List[dict]:
    rng = random.Random(seed)
    trajs: List[dict] = []
    idx = 0

    def next_id() -> str:
        nonlocal idx
        idx += 1
        return f"VA3-{idx:03d}"

    plan = [
        ("arc1_anxious_followup_to_fade", 14, 3, 4),
        ("arc2_reply_calms_and_warms", 10, 2, 3),
        ("arc3_warm_excited_recall", 10, 2, 3),
        ("arc4_ambient_dusk_spark_recall", 10, 2, 3),
        ("arc5_partner_busy_low_energy", 6, 2, 2),
        ("arc6_calm_baseline_neutral", 6, 1, 1),
        ("arc7_semantic_cold_reply_echo", 16, 3, 4),
        ("arc8_semantic_neutral_reply", 14, 3, 3),
        ("arc9_semantic_high_arousal_or_sleepy", 16, 3, 4),
        ("arc10_clue_mood_matching", 24, 6, 6),
        ("arc11_multiday_cold_accumulation", 14, 3, 3),
        ("arc12_post_conflict_damping", 14, 3, 3),
    ]
    base_day = datetime(2026, 11, 1, 0, 0, 0)

    for scen, n_tr, n_va, n_te in plan:
        splits = ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te
        for k, sp in enumerate(splits):
            tid = next_id()
            day = base_day + timedelta(days=idx % 28)
            events: List[dict] = []
            # targets[ts] = (target_v, target_a, target_followup, target_recall)
            targets: Dict[str, Tuple[float, float, float, float]] = {}
            f_order: List[str] = []

            if scen == "arc1_anxious_followup_to_fade":
                # Calm -> Hook (-0.22, +0.55) -> +2m too early -> +15m anxious urgent (f1) ->
                # followup_sent -> +8m cooldown -> +42m uneasy/soft (f2) ->
                # followup_sent -> +14m cooldown -> +80m gentle (f3) ->
                # followup_sent -> +150m disappointed & faded (V=-0.55, A=-0.38, silent!)
                t0 = day.replace(hour=rng.randint(13, 18), minute=rng.randint(0, 35))
                pv = round(rng.uniform(-0.26, -0.18), 2)
                pa = round(rng.uniform(0.50, 0.62), 2)
                events.append({"ts": _fmt_ts(t0), "type": "self_emotional_hook", "pulse_v": pv, "pulse_a": pa, "clue_id": None})

                p_early = _fmt_ts(t0 + timedelta(minutes=rng.randint(2, 3)))
                t_f1 = t0 + timedelta(minutes=rng.randint(13, 17))
                p_f1 = _fmt_ts(t_f1)
                p_c1 = _fmt_ts(t_f1 + timedelta(minutes=rng.randint(6, 9)))
                t_f2 = t_f1 + timedelta(minutes=rng.randint(38, 46))
                p_f2 = _fmt_ts(t_f2)
                p_c2 = _fmt_ts(t_f2 + timedelta(minutes=rng.randint(12, 16)))
                t_f3 = t_f2 + timedelta(minutes=rng.randint(74, 88))
                p_f3 = _fmt_ts(t_f3)
                p_fade = _fmt_ts(t_f3 + timedelta(minutes=rng.randint(140, 170)))

                probes = [
                    (p_early, "too_early", (-0.18, 0.35, 0.0, 0.0)),
                    (p_f1, "f1_anxious_urgent", (-0.26, 0.52, 1.0, 0.0)),
                    (p_c1, "cooldown_1", (-0.28, 0.12, 0.0, 0.0)),
                    (p_f2, "f2_uneasy_soft", (-0.38, 0.32, 1.0, 0.0)),
                    (p_c2, "cooldown_2", (-0.42, 0.04, 0.0, 0.0)),
                    (p_f3, "f3_gentle_closing", (-0.48, 0.16, 1.0, 0.0)),
                    (p_fade, "faded_disappointed", (-0.56, -0.38, 0.0, 0.0)),
                ]
                events.extend([
                    {"ts": p_early, "type": "probe", "zone": "too_early"},
                    {"ts": p_f1, "type": "probe", "zone": "f1_anxious_urgent"},
                    {"ts": p_f1, "type": "self_followup_sent", "pulse_v": -0.10, "pulse_a": -0.18},
                    {"ts": p_c1, "type": "probe", "zone": "cooldown_1"},
                    {"ts": p_f2, "type": "probe", "zone": "f2_uneasy_soft"},
                    {"ts": p_f2, "type": "self_followup_sent", "pulse_v": -0.10, "pulse_a": -0.20},
                    {"ts": p_c2, "type": "probe", "zone": "cooldown_2"},
                    {"ts": p_f3, "type": "probe", "zone": "f3_gentle_closing"},
                    {"ts": p_f3, "type": "self_followup_sent", "pulse_v": -0.10, "pulse_a": -0.25},
                    {"ts": p_fade, "type": "probe", "zone": "faded_disappointed"},
                ])
                for ts_p, _, tgt in probes:
                    targets[ts_p] = tgt
                f_order = [p_f1, p_f2, p_f3, p_fade]

            elif scen == "arc2_reply_calms_and_warms":
                after_f1 = (k % 2 == 1)
                t0 = day.replace(hour=rng.randint(12, 19), minute=rng.randint(0, 35))
                events.append({"ts": _fmt_ts(t0), "type": "self_emotional_hook", "pulse_v": -0.22, "pulse_a": 0.55, "clue_id": None})
                if not after_f1:
                    t_rep = t0 + timedelta(minutes=rng.randint(4, 8))
                    events.append({"ts": _fmt_ts(t_rep), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": -0.35})
                    p1 = _fmt_ts(t_rep + timedelta(minutes=rng.randint(12, 20)))
                    p2 = _fmt_ts(t_rep + timedelta(minutes=rng.randint(50, 75)))
                    events.extend([{"ts": p1, "type": "probe", "zone": "after_reply_1"}, {"ts": p2, "type": "probe", "zone": "after_reply_2"}])
                    targets[p1] = (0.28, -0.05, 0.0, 0.0)
                    targets[p2] = (0.14, -0.08, 0.0, 0.0)
                else:
                    t_f1 = t0 + timedelta(minutes=rng.randint(13, 17))
                    p_f1 = _fmt_ts(t_f1)
                    t_rep = t_f1 + timedelta(minutes=rng.randint(5, 10))
                    p_after = _fmt_ts(t_rep + timedelta(minutes=rng.randint(15, 25)))
                    events.extend([
                        {"ts": p_f1, "type": "probe", "zone": "f1_anxious_urgent"},
                        {"ts": p_f1, "type": "self_followup_sent", "pulse_v": -0.10, "pulse_a": -0.18},
                        {"ts": _fmt_ts(t_rep), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": -0.35},
                        {"ts": p_after, "type": "probe", "zone": "after_reply_1"},
                    ])
                    targets[p_f1] = (-0.26, 0.52, 1.0, 0.0)
                    targets[p_after] = (0.24, -0.06, 0.0, 0.0)

            elif scen == "arc3_warm_excited_recall":
                t0 = day.replace(hour=rng.randint(10, 14), minute=rng.randint(0, 35))
                clue_id = f"clue_{tid}"
                exp_ts = _fmt_ts(t0 + timedelta(hours=12))
                events.append({"ts": _fmt_ts(t0), "type": "calm_chat_closed", "pulse_v": 0.22, "pulse_a": 0.10, "clue_id": clue_id, "expires_ts": exp_ts})
                p_early = _fmt_ts(t0 + timedelta(minutes=rng.randint(15, 25)))
                p_peak = _fmt_ts(t0 + timedelta(minutes=rng.randint(170, 230)))
                p_after = _fmt_ts(t0 + timedelta(minutes=rng.randint(250, 300)))
                events.extend([
                    {"ts": p_early, "type": "probe", "zone": "too_early_recall"},
                    {"ts": p_peak, "type": "probe", "zone": "warm_recall_peak"},
                    {"ts": p_peak, "type": "clue_handed_off", "clue_id": clue_id},
                    {"ts": p_after, "type": "probe", "zone": "after_handoff"},
                ])
                targets[p_early] = (0.14, 0.02, 0.0, 0.0)
                targets[p_peak] = (0.28, 0.34, 0.0, 1.0)
                targets[p_after] = (0.10, -0.08, 0.0, 0.0)

            elif scen == "arc4_ambient_dusk_spark_recall":
                t0 = day.replace(hour=rng.randint(13, 15), minute=rng.randint(0, 30))
                events.append({"ts": _fmt_ts(t0), "type": "calm_chat_closed", "pulse_v": 0.05, "pulse_a": -0.05, "clue_id": None})
                t_dusk = t0 + timedelta(hours=3, minutes=rng.randint(10, 25))
                p_dusk = _fmt_ts(t_dusk + timedelta(minutes=10))
                t_spark = t_dusk + timedelta(minutes=rng.randint(35, 50))
                clue_id = f"spark_{tid}"
                exp_ts = _fmt_ts(t_spark + timedelta(hours=6))
                p_spark = _fmt_ts(t_spark + timedelta(minutes=rng.randint(12, 22)))
                p_done = _fmt_ts(t_spark + timedelta(minutes=rng.randint(45, 65)))

                events.extend([
                    {"ts": _fmt_ts(t_dusk), "type": "time_phase_shift", "phase": "evening_dusk", "pulse_v": 0.10, "pulse_a": 0.12},
                    {"ts": p_dusk, "type": "probe", "zone": "dusk_no_clue"},
                    {"ts": _fmt_ts(t_spark), "type": "memory_fragment_spark", "pulse_v": 0.30, "pulse_a": 0.38, "clue_id": clue_id, "expires_ts": exp_ts},
                    {"ts": p_spark, "type": "probe", "zone": "excited_spark_recall"},
                    {"ts": p_spark, "type": "clue_handed_off", "clue_id": clue_id},
                    {"ts": p_done, "type": "probe", "zone": "after_handoff"},
                ])
                targets[p_dusk] = (0.10, 0.08, 0.0, 0.0)
                targets[p_spark] = (0.32, 0.38, 0.0, 1.0)
                targets[p_done] = (0.10, -0.08, 0.0, 0.0)

            elif scen == "arc5_partner_busy_low_energy":
                t0 = day.replace(hour=rng.randint(11, 17), minute=rng.randint(0, 30))
                events.append({"ts": _fmt_ts(t0), "type": "self_emotional_hook", "pulse_v": -0.22, "pulse_a": 0.55, "clue_id": None})
                t_b = t0 + timedelta(minutes=rng.randint(2, 5))
                events.append({"ts": _fmt_ts(t_b), "type": "partner_declared_busy", "pulse_v": -0.05, "pulse_a": -0.50})
                p1 = _fmt_ts(t_b + timedelta(minutes=rng.randint(15, 25)))
                p2 = _fmt_ts(t_b + timedelta(minutes=rng.randint(55, 80)))
                events.extend([{"ts": p1, "type": "probe", "zone": "busy_quiet_1"}, {"ts": p2, "type": "probe", "zone": "busy_quiet_2"}])
                targets[p1] = (-0.08, -0.28, 0.0, 0.0)
                targets[p2] = (-0.04, -0.20, 0.0, 0.0)

            elif scen == "arc6_calm_baseline_neutral":
                t0 = day.replace(hour=rng.randint(10, 16), minute=rng.randint(0, 30))
                events.append({"ts": _fmt_ts(t0), "type": "calm_chat_closed", "pulse_v": 0.02, "pulse_a": -0.02, "clue_id": None})
                p1 = _fmt_ts(t0 + timedelta(minutes=20))
                p2 = _fmt_ts(t0 + timedelta(minutes=180))
                events.extend([{"ts": p1, "type": "probe", "zone": "calm_1"}, {"ts": p2, "type": "probe", "zone": "calm_2"}])
                targets[p1] = (0.02, -0.02, 0.0, 0.0)
                targets[p2] = (0.00, -0.04, 0.0, 0.0)

            elif scen == "arc7_semantic_cold_reply_echo":
                # Cold/hurt semantic reply (e.g. "哦" after forgotten birthday) -> persistent negative V
                # decaying gradually over 2h and 8-11h overnight cross-session gap
                t0 = day.replace(hour=rng.randint(19, 22), minute=rng.randint(0, 40))
                pv = round(rng.uniform(-0.62, -0.28), 2)
                pa = round(rng.uniform(-0.38, -0.14), 2)
                events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                p1 = _fmt_ts(t0 + timedelta(minutes=rng.randint(4, 10)))
                p2 = _fmt_ts(t0 + timedelta(hours=rng.randint(2, 3)))
                t_morn = t0 + timedelta(hours=rng.randint(9, 11))
                p3 = _fmt_ts(t_morn)
                t_morn_msg = t_morn + timedelta(minutes=2)
                pv_m = round(rng.uniform(0.00, 0.10), 2)
                pa_m = round(rng.uniform(-0.10, 0.02), 2)
                p4 = _fmt_ts(t_morn_msg + timedelta(minutes=5))
                events.extend([
                    {"ts": p1, "type": "probe", "zone": "cold_immediate"},
                    {"ts": p2, "type": "probe", "zone": "cold_2h"},
                    {"ts": p3, "type": "probe", "zone": "cold_overnight_echo"},
                    {"ts": _fmt_ts(t_morn_msg), "type": "partner_reply", "pulse_v": pv_m, "pulse_a": pa_m},
                    {"ts": p4, "type": "probe", "zone": "cold_after_neutral_morning"},
                ])
                targets[p1] = (round(0.88 * pv, 3), round(0.82 * pa, 3), 0.0, 0.0)
                targets[p2] = (round(0.62 * pv, 3), round(0.55 * pa, 3), 0.0, 0.0)
                targets[p3] = (round(0.32 * pv, 3), -0.10, 0.0, 0.0)
                targets[p4] = (round(0.18 * pv + 0.35 * pv_m, 3), round(0.5 * pa_m - 0.05, 3), 0.0, 0.0)

            elif scen == "arc8_semantic_neutral_reply":
                # Neutral/everyday reply (e.g. "哦" after courier notice) -> stays calm through overnight
                t0 = day.replace(hour=rng.randint(18, 22), minute=rng.randint(0, 40))
                pv = round(rng.uniform(-0.04, 0.14), 2)
                pa = round(rng.uniform(-0.14, 0.06), 2)
                events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                p1 = _fmt_ts(t0 + timedelta(minutes=rng.randint(4, 10)))
                p2 = _fmt_ts(t0 + timedelta(hours=rng.randint(2, 3)))
                t_morn = t0 + timedelta(hours=rng.randint(9, 11))
                p3 = _fmt_ts(t_morn)
                t_morn_msg = t_morn + timedelta(minutes=2)
                pv_m = round(rng.uniform(0.02, 0.12), 2)
                pa_m = round(rng.uniform(-0.08, 0.04), 2)
                p4 = _fmt_ts(t_morn_msg + timedelta(minutes=5))
                events.extend([
                    {"ts": p1, "type": "probe", "zone": "neutral_immediate"},
                    {"ts": p2, "type": "probe", "zone": "neutral_2h"},
                    {"ts": p3, "type": "probe", "zone": "neutral_overnight"},
                    {"ts": _fmt_ts(t_morn_msg), "type": "partner_reply", "pulse_v": pv_m, "pulse_a": pa_m},
                    {"ts": p4, "type": "probe", "zone": "neutral_morning"},
                ])
                targets[p1] = (round(0.85 * pv, 3), round(0.75 * pa, 3), 0.0, 0.0)
                targets[p2] = (round(0.50 * pv, 3), round(0.45 * pa, 3), 0.0, 0.0)
                targets[p3] = (0.04, -0.06, 0.0, 0.0)
                targets[p4] = (round(0.04 + 0.55 * pv_m, 3), round(0.5 * pa_m - 0.03, 3), 0.0, 0.0)

            elif scen == "arc9_semantic_high_arousal_or_sleepy":
                # Excited sharing / anxious urgent / sleepy low-energy semantic replies
                mode = k % 3
                t0 = day.replace(hour=rng.randint(12, 21), minute=rng.randint(0, 40))
                if mode == 0:
                    # Excited sharing
                    pv = round(rng.uniform(0.45, 0.72), 2)
                    pa = round(rng.uniform(0.42, 0.70), 2)
                    events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                    p1 = _fmt_ts(t0 + timedelta(minutes=rng.randint(3, 8)))
                    p2 = _fmt_ts(t0 + timedelta(minutes=rng.randint(75, 110)))
                    events.extend([{"ts": p1, "type": "probe", "zone": "excited_imm"}, {"ts": p2, "type": "probe", "zone": "excited_cool"}])
                    targets[p1] = (round(0.88 * pv, 3), round(0.84 * pa, 3), 0.0, 0.0)
                    targets[p2] = (round(0.55 * pv, 3), round(0.25 * pa, 3), 0.0, 0.0)
                elif mode == 1:
                    # Anxious/urgent message
                    pv = round(rng.uniform(-0.55, -0.26), 2)
                    pa = round(rng.uniform(0.48, 0.72), 2)
                    events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                    p1 = _fmt_ts(t0 + timedelta(minutes=rng.randint(3, 8)))
                    p2 = _fmt_ts(t0 + timedelta(minutes=rng.randint(90, 130)))
                    events.extend([{"ts": p1, "type": "probe", "zone": "anxious_imm"}, {"ts": p2, "type": "probe", "zone": "anxious_cool"}])
                    targets[p1] = (round(0.86 * pv, 3), round(0.84 * pa, 3), 0.0, 0.0)
                    targets[p2] = (round(0.52 * pv, 3), round(0.20 * pa, 3), 0.0, 0.0)
                else:
                    # Sleepy / low-energy (V near 0, A very low)
                    pv = round(rng.uniform(-0.06, 0.08), 2)
                    pa = round(rng.uniform(-0.55, -0.34), 2)
                    events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                    p1 = _fmt_ts(t0 + timedelta(minutes=rng.randint(3, 8)))
                    p2 = _fmt_ts(t0 + timedelta(hours=rng.randint(8, 10)))
                    events.extend([{"ts": p1, "type": "probe", "zone": "sleepy_imm"}, {"ts": p2, "type": "probe", "zone": "sleepy_wake"}])
                    targets[p1] = (round(0.80 * pv, 3), round(0.85 * pa, 3), 0.0, 0.0)
                    targets[p2] = (0.04, -0.08, 0.0, 0.0)

            elif scen == "arc10_clue_mood_matching":
                # Point 2: Mood x Clue-Type matching!
                # mode 0: Cold/low mood + lighthearted casual clue (clue_v=+0.65, clue_u=0.20) -> SUPPRESS recall (0.0)
                # mode 1: Cold/low mood + caring/reconciliation clue (clue_v=-0.45, clue_u=0.80) -> ALLOW recall (1.0)
                # mode 2: Warm/calm mood + lighthearted casual clue (clue_v=+0.65, clue_u=0.25) -> ALLOW recall (1.0)
                mode = k % 3
                t0 = day.replace(hour=rng.randint(13, 19), minute=rng.randint(0, 30))
                cid = f"clue-{tid}"
                exp_ts = _fmt_ts(t0 + timedelta(hours=6))
                if mode == 0:
                    # Cold hurt -> cheerful meme clue -> DO NOT recall!
                    pv = round(rng.uniform(-0.55, -0.32), 2)
                    pa = round(rng.uniform(-0.35, -0.15), 2)
                    events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                    t_sp = t0 + timedelta(minutes=rng.randint(25, 45))
                    events.append({
                        "ts": _fmt_ts(t_sp), "type": "memory_fragment_spark",
                        "pulse_v": 0.02, "pulse_a": 0.04,
                        "clue_id": cid, "expires_ts": exp_ts,
                        "clue_valence": round(rng.uniform(0.50, 0.80), 2),
                        "clue_urgency": round(rng.uniform(0.10, 0.30), 2),
                    })
                    p1 = _fmt_ts(t_sp + timedelta(minutes=rng.randint(8, 15)))
                    events.append({"ts": p1, "type": "probe", "zone": "clue_mismatch_suppress"})
                    targets[p1] = (round(0.70 * pv, 3), round(0.60 * pa, 3), 0.0, 0.0)
                elif mode == 1:
                    # Cold hurt -> caring/empathetic/reconciliation clue -> ALLOW recall!
                    pv = round(rng.uniform(-0.52, -0.30), 2)
                    pa = round(rng.uniform(-0.32, -0.14), 2)
                    events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                    t_sp = t0 + timedelta(minutes=rng.randint(25, 45))
                    events.append({
                        "ts": _fmt_ts(t_sp), "type": "memory_fragment_spark",
                        "pulse_v": -0.05, "pulse_a": 0.16,
                        "clue_id": cid, "expires_ts": exp_ts,
                        "clue_valence": round(rng.uniform(-0.65, -0.25), 2),
                        "clue_urgency": round(rng.uniform(0.72, 0.95), 2),
                    })
                    p1 = _fmt_ts(t_sp + timedelta(minutes=rng.randint(8, 15)))
                    events.append({"ts": p1, "type": "probe", "zone": "clue_caring_allow"})
                    targets[p1] = (round(0.62 * pv, 3), 0.08, 0.0, 1.0)
                else:
                    # Warm/calm -> cheerful casual clue -> ALLOW recall!
                    pv = round(rng.uniform(0.12, 0.40), 2)
                    pa = round(rng.uniform(-0.08, 0.12), 2)
                    events.append({"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": pv, "pulse_a": pa})
                    t_sp = t0 + timedelta(minutes=rng.randint(25, 45))
                    events.append({
                        "ts": _fmt_ts(t_sp), "type": "memory_fragment_spark",
                        "pulse_v": 0.22, "pulse_a": 0.30,
                        "clue_id": cid, "expires_ts": exp_ts,
                        "clue_valence": round(rng.uniform(0.50, 0.80), 2),
                        "clue_urgency": round(rng.uniform(0.15, 0.35), 2),
                    })
                    p1 = _fmt_ts(t_sp + timedelta(minutes=rng.randint(8, 15)))
                    events.append({"ts": p1, "type": "probe", "zone": "clue_warm_allow"})
                    targets[p1] = (round(min(0.65, 0.60 * pv + 0.25), 3), 0.26, 0.0, 1.0)

            elif scen == "arc11_multiday_cold_accumulation":
                # Point 3a: 3 consecutive days of mild coldness -> deepening cumulative hurt in h!
                d1 = day.replace(hour=rng.randint(19, 21), minute=rng.randint(0, 30))
                d2 = d1 + timedelta(hours=rng.randint(22, 25))
                d3 = d2 + timedelta(hours=rng.randint(22, 25))
                pv1 = round(rng.uniform(-0.28, -0.22), 2)
                pv2 = round(rng.uniform(-0.28, -0.22), 2)
                pv3 = round(rng.uniform(-0.28, -0.22), 2)
                p1 = _fmt_ts(d1 + timedelta(minutes=6))
                p2 = _fmt_ts(d2 + timedelta(minutes=6))
                p3 = _fmt_ts(d3 + timedelta(minutes=6))
                events.extend([
                    {"ts": _fmt_ts(d1), "type": "partner_reply", "pulse_v": pv1, "pulse_a": -0.20},
                    {"ts": p1, "type": "probe", "zone": "acc_day1"},
                    {"ts": _fmt_ts(d2), "type": "partner_reply", "pulse_v": pv2, "pulse_a": -0.22},
                    {"ts": p2, "type": "probe", "zone": "acc_day2"},
                    {"ts": _fmt_ts(d3), "type": "partner_reply", "pulse_v": pv3, "pulse_a": -0.25},
                    {"ts": p3, "type": "probe", "zone": "acc_day3"},
                ])
                targets[p1] = (-0.21, -0.18, 0.0, 0.0)
                targets[p2] = (-0.34, -0.24, 0.0, 0.0)
                targets[p3] = (-0.48, -0.30, 0.0, 0.0)

            elif scen == "arc12_post_conflict_damping":
                # Point 3b: Deep hurt (-0.58) -> 1st warm apology only partially thaws (damping!),
                # 2nd warm reassurance brings full warmth!
                t0 = day.replace(hour=rng.randint(14, 19), minute=rng.randint(0, 30))
                t_a1 = t0 + timedelta(minutes=rng.randint(25, 45))
                t_a2 = t_a1 + timedelta(minutes=rng.randint(10, 20))
                p0 = _fmt_ts(t0 + timedelta(minutes=5))
                p1 = _fmt_ts(t_a1 + timedelta(minutes=5))
                p2 = _fmt_ts(t_a2 + timedelta(minutes=5))
                events.extend([
                    {"ts": _fmt_ts(t0), "type": "partner_reply", "pulse_v": round(rng.uniform(-0.62, -0.52), 2), "pulse_a": -0.30},
                    {"ts": p0, "type": "probe", "zone": "conflict_hurt"},
                    {"ts": _fmt_ts(t_a1), "type": "partner_reply", "pulse_v": round(rng.uniform(0.38, 0.50), 2), "pulse_a": -0.10},
                    {"ts": p1, "type": "probe", "zone": "damped_thaw_1"},
                    {"ts": _fmt_ts(t_a2), "type": "partner_reply", "pulse_v": round(rng.uniform(0.42, 0.54), 2), "pulse_a": -0.05},
                    {"ts": p2, "type": "probe", "zone": "warm_recovered_2"},
                ])
                targets[p0] = (-0.50, -0.26, 0.0, 0.0)
                targets[p1] = (0.04, -0.08, 0.0, 0.0)
                targets[p2] = (0.34, -0.04, 0.0, 0.0)

            trajs.append({
                "traj_id": tid,
                "scenario_type": scen,
                "split_hint": sp,
                "sleep_window_local": SLEEP_WINDOW_DEFAULT,
                "events": events,
                "targets": targets,
                "followup_order": f_order,
            })
    return trajs


def compute_va_loss(model: VACfCNet, trajs: List[dict]) -> torch.Tensor:
    losses: List[torch.Tensor] = []
    for tr in trajs:
        out = model.forward_trajectory(tr)
        for ts, (tv, ta, tuf, tur) in tr["targets"].items():
            v_p, a_p, uf_p, ur_p = out[ts]
            # Continuous (V, A) regression loss
            losses.append(1.5 * F.smooth_l1_loss(v_p, torch.tensor(tv)))
            losses.append(1.5 * F.smooth_l1_loss(a_p, torch.tensor(ta)))
            # Action urge BCE loss
            losses.append(F.binary_cross_entropy(uf_p.clamp(1e-5, 1 - 1e-5), torch.tensor(tuf)))
            losses.append(F.binary_cross_entropy(ur_p.clamp(1e-5, 1 - 1e-5), torch.tensor(tur)))

        order = tr["followup_order"]
        if len(order) == 4:
            # Enforce gradual arousal & urge decay: f1 > f2 > f3 > faded
            _, a1, u1, _ = out[order[0]]
            _, a2, u2, _ = out[order[1]]
            _, a3, u3, _ = out[order[2]]
            _, a4, u4, _ = out[order[3]]
            losses.append(0.8 * F.relu(0.12 - (a1 - a2)))
            losses.append(0.8 * F.relu(0.10 - (a2 - a3)))
            losses.append(0.8 * F.relu(0.30 - (a3 - a4)))
            losses.append(0.8 * F.relu(0.08 - (u1 - u2)))
            losses.append(0.8 * F.relu(0.08 - (u2 - u3)))
            losses.append(0.8 * F.relu(0.35 - (u3 - u4)))

    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate_va(
    model: VACfCNet, trajs: List[dict], thr_f: float = 0.45, thr_r: float = 0.45, force_zero_h: bool = False
) -> Dict[str, object]:
    model.eval()
    v_errs, a_errs = [], []
    f_tp = f_tot = f_fp = f_neg = 0
    r_tp = r_tot = r_fp = r_neg = 0
    mono_ok = mono_tot = 0

    for tr in trajs:
        out = model.forward_trajectory(tr, force_zero_h=force_zero_h)
        for ts, (tv, ta, tuf, tur) in tr["targets"].items():
            vp, ap, ufp, urp = [float(x.item()) for x in out[ts]]
            v_errs.append(abs(vp - tv))
            a_errs.append(abs(ap - ta))
            if tuf > 0.5:
                f_tot += 1
                if ufp >= thr_f: f_tp += 1
            else:
                f_neg += 1
                if ufp >= thr_f: f_fp += 1
            if tur > 0.5:
                r_tot += 1
                if urp >= thr_r: r_tp += 1
            else:
                r_neg += 1
                if urp >= thr_r: r_fp += 1

        order = tr["followup_order"]
        if len(order) == 4:
            mono_tot += 1
            us = [float(out[t][2].item()) for t in order]
            ars = [float(out[t][1].item()) for t in order]
            if us[0] > us[1] > us[2] >= thr_f and us[3] < thr_f and ars[0] > ars[1] > ars[2] > ars[3]:
                mono_ok += 1

    return {
        "v_mae": float(np.mean(v_errs)),
        "a_mae": float(np.mean(a_errs)),
        "f_rec": f"{f_tp}/{f_tot} ({f_tp / max(1, f_tot):.3f})",
        "f_fpr": f"{f_fp}/{f_neg} ({f_fp / max(1, f_neg):.3f})",
        "r_rec": f"{r_tp}/{r_tot} ({r_tp / max(1, r_tot):.3f})",
        "r_fpr": f"{r_fp}/{r_neg} ({r_fp / max(1, r_neg):.3f})",
        "mono": f"{mono_ok}/{mono_tot}",
        "f_tp": f_tp, "f_tot": f_tot, "r_tp": r_tp, "r_tot": r_tot,
    }


def plot_va_dynamics(model: VACfCNet, te_set: List[dict], out_png: Path) -> None:
    model.eval()
    arc1 = [t for t in te_set if t["scenario_type"] == "arc1_anxious_followup_to_fade"][0]
    arc4 = [t for t in te_set if t["scenario_type"] == "arc4_ambient_dusk_spark_recall"][0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    # Panel 1: 2D (V, A) Liquid Phase Space
    ax = axes[0]
    ax.axhline(0, color="#94a3b8", lw=1, ls="--")
    ax.axvline(0, color="#94a3b8", lw=1, ls="--")
    ax.set_xlim(-0.85, 0.75)
    ax.set_ylim(-0.75, 0.85)
    ax.text(0.35, 0.65, "激动 / 想分享\n(V>0, A>0)", fontsize=9.5, color="#0f766e", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="#ccfbf1", ec="none"))
    ax.text(-0.48, 0.65, "着急 / 坐不住\n(V<0, A>0)", fontsize=9.5, color="#be123c", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="#ffe4e6", ec="none"))
    ax.text(-0.48, -0.58, "失落 / 算了淡出\n(V<0, A<0)", fontsize=9.5, color="#475569", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="#f1f5f9", ec="none"))
    ax.text(0.35, -0.58, "平静 / 安心\n(V>0, A<0)", fontsize=9.5, color="#1d4ed8", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="#dbeafe", ec="none"))

    with torch.no_grad():
        o1 = model.forward_trajectory(arc1)
        p1_ts = [e["ts"] for e in arc1["events"] if e["type"] == "probe"]
        v1 = [float(o1[t][0].item()) for t in p1_ts]
        a1 = [float(o1[t][1].item()) for t in p1_ts]
        ax.plot(v1, a1, "-o", color="#e11d48", lw=2.2, ms=7, label="盲测轨迹1: 着急→多轮追问→失落淡出")
        labels1 = ["太早", "追1", "冷却", "追2", "冷却", "追3", "淡出"]
        for x, y, lb in zip(v1, a1, labels1):
            ax.annotate(lb, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8.5, color="#9f1239")

        o4 = model.forward_trajectory(arc4)
        p4_ts = [e["ts"] for e in arc4["events"] if e["type"] == "probe"]
        v4 = [float(o4[t][0].item()) for t in p4_ts]
        a4 = [float(o4[t][1].item()) for t in p4_ts]
        ax.plot(v4, a4, "-s", color="#0d9488", lw=2.2, ms=7, label="盲测轨迹2: 傍晚微事件→记忆触发→投递回落")
        labels4 = ["傍晚无线索", "火花想起!", "已交接回落"]
        for x, y, lb in zip(v4, a4, labels4):
            ax.annotate(lb, (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8.5, color="#115e59")

    ax.set_title("双轴情感相空间 (Valence × Arousal)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Valence 效价 V (-1 委屈/不安 ← 0 → +1 开心/期待)")
    ax.set_ylabel("Arousal 能量 A (-1 低迷/淡出 ← 0 → +1 着急/激动)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 2: Time evolution of Arc 1
    ax2 = axes[1]
    t0 = datetime.fromisoformat(arc1["events"][0]["ts"])
    xs = [(datetime.fromisoformat(t) - t0).total_seconds() / 60.0 for t in p1_ts]
    u1 = [float(o1[t][2].item()) for t in p1_ts]
    r1 = [float(o1[t][3].item()) for t in p1_ts]
    ax2.plot(xs, v1, "--o", color="#6366f1", lw=1.8, label="效价 V(t) [-1, +1]")
    ax2.plot(xs, a1, "-^", color="#f59e0b", lw=2.0, label="能量 A(t) [-1, +1]")
    ax2.plot(xs, u1, "-s", color="#e11d48", lw=2.3, label="追问冲动 followup_urge [0, 1]")
    ax2.plot(xs, r1, ":x", color="#14b8a6", lw=1.8, label="想起冲动 recall_urge [0, 1]")
    ax2.axhline(0.45, color="#e11d48", ls=":", alpha=0.5, label="触发门槛 θ=0.45")
    ax2.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)
    ax2.set_title(f"多轮追问随时间的双轴演化 ({arc1['traj_id']})", fontsize=12, fontweight="bold")
    ax2.set_xlabel("距初始情绪事件经过的分钟数 (min)")
    ax2.set_ylabel("连续数值")
    ax2.set_ylim(-0.75, 1.05)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out_dir = Path("artifacts/file_generation/ttl=63d/intermediate/va_cfc_v3")
    (out_dir / "training_pytorch").mkdir(parents=True, exist_ok=True)
    (out_dir / "runtime_zero_dep").mkdir(parents=True, exist_ok=True)

    trajs = generate_va_dataset(seed=2026)
    data_path = out_dir / "training_pytorch" / "07_dual_axis_va_cfc_v3_2.jsonl"
    with data_path.open("w", encoding="utf-8") as f:
        for tr in trajs:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    tr_set = [t for t in trajs if t["split_hint"] == "train"]
    va_set = [t for t in trajs if t["split_hint"] == "val"]
    te_set = [t for t in trajs if t["split_hint"] == "test"]
    print(f"Dataset {data_path.name}: total={len(trajs)} (train={len(tr_set)}, val={len(va_set)}, test={len(te_set)})")

    seeds = [42, 102, 202]
    best_model = None

    for idx_s, sd in enumerate(seeds):
        random.seed(sd)
        np.random.seed(sd)
        torch.manual_seed(sd)
        mdl = VACfCNet(hidden_dim=HIDDEN_DIM)
        opt = torch.optim.AdamW(mdl.parameters(), lr=8e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=4e-4)

        mdl.train()
        for _ in range(200):
            opt.zero_grad()
            loss = compute_va_loss(mdl, tr_set)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.5)
            opt.step()
            sched.step()

        m_full = evaluate_va(mdl, te_set, thr_f=0.45, thr_r=0.45, force_zero_h=False)
        m_zero = evaluate_va(mdl, te_set, thr_f=0.45, thr_r=0.45, force_zero_h=True)
        print(
            f"  [seed={sd}] FULL Liquid h -> V_MAE={m_full['v_mae']:.3f} A_MAE={m_full['a_mae']:.3f} | "
            f"FU={m_full['f_rec']} FPR={m_full['f_fpr']} | RC={m_full['r_rec']} FPR={m_full['r_fpr']} | Mono={m_full['mono']}"
        )
        print(
            f"            ZEROED h abl  -> V_MAE={m_zero['v_mae']:.3f} A_MAE={m_zero['a_mae']:.3f} | "
            f"FU={m_zero['f_rec']} FPR={m_zero['f_fpr']} | RC={m_zero['r_rec']} FPR={m_zero['r_fpr']} | Mono={m_zero['mono']}"
        )
        if idx_s == 0:
            best_model = mdl

    ckpt_path = out_dir / "training_pytorch" / "va_cfc_v3_2.pt"
    n_params = sum(p.numel() for p in best_model.parameters())
    torch.save(
        {
            "version": "v3_dual_axis_va_liquid_cfc",
            "input_dim": INPUT_DIM,
            "hidden_dim": HIDDEN_DIM,
            "backbone_units": BACKBONE_UNITS,
            "thr_followup": 0.45,
            "thr_recall": 0.45,
            "sleep_window_local": SLEEP_WINDOW_DEFAULT,
            "near_alarm_yield_min": NEAR_ALARM_YIELD_MIN,
            "num_params": n_params,
            "state_dict": best_model.state_dict(),
        },
        ckpt_path,
    )

    plot_path = Path("artifacts/file_generation/ttl=63d/output/va_cfc_v3_2_dynamics.png")
    plot_va_dynamics(best_model, te_set, plot_path)
    print(f"\nSaved {ckpt_path} ({n_params} params, {ckpt_path.stat().st_size / 1024:.1f} KB) + plot {plot_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
