"""Reproducible Preprint v3 benchmark suite for VA-CfC v4.4.2 Jump-Flow.

Produces v4_4/paper_results.json WITHOUT overwriting exported weights, replay pack,
or v4_4/metrics.json. Covers:
  1. Corpus statistics & real-vs-synthetic probe breakdown (including CPED/DailyDialog counts)
  2. Full 3-capacity x 3-seed controlled ablation on final v4.4.2 recipe ([0.04, 0.90], 7 gates)
  3. Matched-capacity (hidden=48, backbone=64, head=32) 3-seed comparator study:
     - VA-CfC Jump-Flow (v4.4.2)
     - VA-CfC Single-Step (v4.3 dt=max(1/60h, raw_dt) step rule on exact same v4.4.2 dataset)
     - Standard CfC (ncps.CfCCell + Jump-Flow)
     - GRU + time (PyTorch GRUCell + Jump-Flow)
     - Zero-state ablation (zero_h on exported v4.4.2 weights)
     with paired trajectory-weighted bootstrap (5,000 resamples, seed=20261215)
  4. Calibration ceiling check ([0.025, 0.975] vs [0.04, 0.90]) & threshold-vs-minute ramp
  5. PyTorch vs pure-Python runtime parity on held-out v4.4.2 test split
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / ".deps") not in sys.path:
    sys.path.insert(0, str(ROOT / ".deps"))

from ncps.torch import CfCCell

from v4.state import DEFAULT_THRESHOLD, INPUT_DIM, SLEEP_WINDOW_DEFAULT, in_sleep_window
from v4_3.corpora import CALIBRATED_PATH, REAL_DIALOGUES_PATH
from v4_3.evaluate import eval_split_metrics
from v4_3.model import VACfCV43Net, export_weights_v43, pack_v43
from v4_3.state import AffectStateV43, VACfCEngineV43
from v4_4.dataset import build_v44_trajectories
from v4_4.evaluate import (
    _fmt,
    _gate_alarm_during_wait,
    _gate_anti_spam_48h,
    _gate_long_horizon_and_rapid_jump,
    _gate_same_va_contrast,
    _gate_solo_high_reach_share,
    evaluate_weights_v44,
)
from v4_4.model import export_weights_v44, load_v44, pack_v44
from v4_4.state import AffectStateV44, VACfCEngineV44
from v4_4.train import CANDIDATE_SIZES, SEEDS, _v44_loss, fit_single

HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = HERE / "weights" / "va_cfc_v4_4_weights.json"
OUT_PATH = HERE / "paper_results.json"


class ComparatorNetV44(nn.Module):
    """Matched-head recurrent comparator for Standard CfC (ncps) and GRU+time."""

    def __init__(self, kind: str, hidden_dim: int = 48, backbone_units: int = 64, head_dim: int = 32) -> None:
        super().__init__()
        self.kind = kind
        self.hidden_dim = hidden_dim
        self.backbone_units = backbone_units
        self.head_dim = head_dim
        self.urge_in_dim = hidden_dim + 5
        if kind == "cfc":
            self.cell = CfCCell(INPUT_DIM, hidden_dim, backbone_units=backbone_units)
        elif kind == "gru":
            self.cell = nn.GRUCell(INPUT_DIM + 1, hidden_dim)
        else:
            raise ValueError(f"Unsupported comparator kind: {kind}")
        self.affect_head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 2),
        )
        self.urge_head = nn.Sequential(
            nn.Linear(self.urge_in_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 2),
        )

    def step(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if self.kind == "gru":
            return self.cell(torch.cat((x, dt), dim=-1), h)
        return self.cell(x, h, dt)[0]

    def read(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        va = torch.tanh(self.affect_head(h))
        urge = torch.sigmoid(self.urge_head(torch.cat((h, va, x[:, 7:10]), dim=-1)))
        return torch.cat((va, urge), dim=-1)

    def forward_batch(self, batch: Tuple[torch.Tensor, ...], force_zero_h: bool = False) -> torch.Tensor:
        x, dt, mask, px, pdt, bi, hi = batch[:7]
        h = x.new_zeros((x.shape[0], self.hidden_dim))
        states = [h]
        for j in range(x.shape[1]):
            h_cand = self.step(x[:, j], h, dt[:, j])
            h = torch.where(mask[:, j], h_cand, h)
            states.append(h)
        ph = torch.stack(states, dim=1)[bi, hi]
        if force_zero_h:
            ph = torch.zeros_like(ph)
        return self.read(self.step(px, ph, pdt), px)


class TorchRuntimeEngine:
    """Minimal runtime adapter letting any PyTorch comparator run the exact 6 behavioral gates."""

    def __init__(self, net: nn.Module, jump_flow: bool = True, sleep_window: Optional[List[str]] = None) -> None:
        self.net = net
        self.net.eval()
        self.jump_flow = jump_flow
        self.state = AffectStateV44(sleep_window or list(SLEEP_WINDOW_DEFAULT)) if jump_flow else AffectStateV43(sleep_window or list(SLEEP_WINDOW_DEFAULT))
        self.h: Optional[torch.Tensor] = None
        self.thr_expression = DEFAULT_THRESHOLD
        self.thr_reflection = DEFAULT_THRESHOLD

    def _step_one(self, feat: List[float], h_prev: Optional[torch.Tensor], dt_h: float) -> Tuple[float, float, float, float, torch.Tensor]:
        with torch.no_grad():
            xt = torch.tensor([feat], dtype=torch.float32)
            dtt = torch.tensor([[max(0.0, float(dt_h))]], dtype=torch.float32)
            ht = h_prev if h_prev is not None else torch.zeros((1, self.net.hidden_dim), dtype=torch.float32)  # type: ignore[arg-type]
            if isinstance(self.net, ComparatorNetV44):
                h_next = self.net.step(xt, ht, dtt)
            else:
                h_next = self.net.cell(xt, ht, dtt)  # type: ignore[operator]
            out = self.net.read(h_next, xt)[0].tolist()  # type: ignore[operator]
        return float(out[0]), float(out[1]), float(out[2]), float(out[3]), h_next

    def on_event(self, event: Dict[str, Any]) -> None:
        if self.jump_flow:
            assert isinstance(self.state, AffectStateV44)
            steps = self.state.apply_real_event_steps(event)
            for feat, dt in steps:
                _, _, _, _, self.h = self._step_one(feat, self.h, dt)
        else:
            feat, dt = self.state.apply_real_event(event)
            _, _, _, _, self.h = self._step_one(feat, self.h, dt)

    def evaluate_raw(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        expressed: Optional[str] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, float]:
        if self.h is None:
            return {"valence": 0.0, "arousal": 0.0, "expression_urge": 0.0, "reflection_urge": 0.0}
        feat, dt_h, _ = self.state.peek_probe(now_ts, clue_expires_ts=clue_expires_ts, expressed=expressed, can_read=can_read)
        v, a, ue, ur, _ = self._step_one(feat, self.h, dt_h)
        return {"valence": round(v, 4), "arousal": round(a, 4), "expression_urge": round(ue, 4), "reflection_urge": round(ur, 4)}

    def probe(
        self,
        now_ts: str,
        clue_expires_ts: Optional[str] = None,
        alarm_running: bool = False,
        expressed: Optional[str] = None,
        can_read: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, Any]:
        raw = self.evaluate_raw(now_ts, clue_expires_ts=clue_expires_ts, expressed=expressed, can_read=can_read)
        _, _, meta = self.state.peek_probe(now_ts, clue_expires_ts=clue_expires_ts, alarm_running=alarm_running, expressed=expressed, can_read=can_read)
        blocked: Optional[str] = None
        if in_sleep_window(int(meta["hour"]), int(meta["minute"]), self.state.sleep_window):  # type: ignore[arg-type]
            blocked = "sleep_window"
        elif meta["alarm_running"]:
            blocked = "alarm_in_progress"
        action = "none"
        if blocked is None:
            if raw["expression_urge"] >= self.thr_expression:
                action = "expression"
            elif raw["reflection_urge"] >= self.thr_reflection:
                action = "reflection"
        return {**raw, "action": action, "blocked_by": blocked}


def _eval_6_behavioral_gates(make_engine: Callable[[], Any]) -> Tuple[Dict[str, bool], Dict[str, Any]]:
    """Run the 6 non-adapter behavioral/safety gates on any engine factory."""
    # Gate 1: alarm during wait
    t0 = datetime(2026, 12, 25, 11, 6, 10)
    eng = make_engine()
    eng.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    alarms_a = [(3, 0.22, 0.0), (14, 0.45, -0.15), (35, -0.22, -0.15)]
    ai = fired_a = 0
    first_a = -1
    for m in range(1, 95):
        ts = _fmt(t0, m)
        if ai < len(alarms_a) and m == alarms_a[ai][0]:
            _, pv, pa = alarms_a[ai]
            eng.on_event({"ts": ts, "type": "schedule_reminder", "pulse_v": pv, "pulse_a": pa, "reach_impulse": 0.0})
            ai += 1
            continue
        if eng.probe(ts)["action"] == "expression":
            fired_a += 1
            if first_a < 0:
                first_a = m
            eng.on_event({"ts": ts, "type": "expression_sent", "pulse_v": -0.05, "pulse_a": -0.15, "reach_impulse": 0.30})
    eng_3 = make_engine()
    eng_3.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_3.on_event({"ts": _fmt(t0, 3), "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_3.on_event({"ts": _fmt(t0, 11), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": -0.15, "reach_impulse": 0.0})
    v_3pos = float(eng_3.evaluate_raw(_fmt(t0, 11))["valence"])
    eng_3.on_event({"ts": _fmt(t0, 20), "type": "schedule_reminder", "pulse_v": -0.22, "pulse_a": -0.15, "reach_impulse": 0.0})
    v_3neg = float(eng_3.evaluate_raw(_fmt(t0, 20))["valence"])
    max_u_after_3 = max(float(eng_3.probe(_fmt(t0, m))["expression_urge"]) for m in range(25, 65, 2))
    t1 = datetime(2026, 12, 25, 13, 24, 0)
    eng_b = make_engine()
    eng_b.on_event({"ts": _fmt(t1, 0), "type": "partner_reply", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eng_b.on_event({"ts": _fmt(t1, 14), "type": "schedule_reminder", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.0})
    max_u_b = max(float(eng_b.probe(_fmt(t1, m))["expression_urge"]) for m in range(18, 60, 2))
    eng_c = make_engine()
    eng_c.on_event({"ts": _fmt(t0, 0), "type": "partner_reply", "pulse_v": 0.20, "pulse_a": 0.10, "reach_impulse": 0.65})
    eng_c.on_event({"ts": _fmt(t0, 5), "type": "group_chat", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.0})
    eng_c.on_event({"ts": _fmt(t0, 12), "type": "group_chat", "pulse_v": 0.30, "pulse_a": 0.10, "reach_impulse": 0.0})
    max_u_c = max(float(eng_c.probe(_fmt(t0, m))["expression_urge"]) for m in range(18, 60, 2))
    g_aw = (1 <= fired_a <= 2 and 16 <= first_a <= 45 and max_u_after_3 >= 0.45 and max_u_b >= 0.45 and max_u_c >= 0.45 and v_3pos > 0.20 and v_3neg < v_3pos - 0.15)
    d_aw = {"morning_fired": fired_a, "morning_first_min": first_a, "v_3pos": round(v_3pos, 3), "v_3neg": round(v_3neg, 3), "max_u_after_3alarms": round(max_u_after_3, 3)}

    # Gate 2: solo high reach + reflection revocation + ceiling
    t0s = datetime(2026, 12, 25, 10, 0, 0)
    eng_hi = make_engine()
    eng_hi.on_event({"ts": _fmt(t0s, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    eng_hi.on_event({"ts": _fmt(t0s, 40), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": 0.40, "reach_impulse": 0.65})
    max_u_hi = max(float(eng_hi.probe(_fmt(t0s, 40 + m))["expression_urge"]) for m in range(10, 38, 2))
    eng_lo = make_engine()
    eng_lo.on_event({"ts": _fmt(t0s, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    spurious_alarm = 0
    for h in range(1, 13):
        eng_lo.on_event({"ts": _fmt(t0s, h * 60), "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.10, "reach_impulse": 0.0})
        for dm in (15, 35, 50):
            if eng_lo.probe(_fmt(t0s, h * 60 + dm))["action"] == "expression":
                spurious_alarm += 1
    max_u_grp = 0.0
    for gpv, gpa in ((0.45, 0.40), (0.70, 0.62), (-0.70, 0.62)):
        eng_grp = make_engine()
        eng_grp.on_event({"ts": _fmt(t0s, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
        eng_grp.on_event({"ts": _fmt(t0s, 30), "type": "group_chat", "pulse_v": gpv, "pulse_a": gpa, "reach_impulse": 0.65})
        max_u_grp = max(max_u_grp, max(float(eng_grp.probe(_fmt(t0s, 30 + m))["expression_urge"]) for m in range(10, 60, 5)))
    eng_rneg = make_engine()
    eng_rneg.on_event({"ts": _fmt(t0s, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rneg.on_event({"ts": _fmt(t0s, 180), "type": "reflected", "pulse_v": -0.75, "pulse_a": 0.45, "clue_id": "m1", "clue_urgency": 0.72})
    u_rneg_0 = float(eng_rneg.probe(_fmt(t0s, 180))["expression_urge"])
    u_rneg_15 = float(eng_rneg.probe(_fmt(t0s, 195))["expression_urge"])
    u_rneg_rev_0 = float(eng_rneg.probe(_fmt(t0s, 180), can_read=lambda _: False)["expression_urge"])
    u_rneg_rev_15 = float(eng_rneg.probe(_fmt(t0s, 195), can_read=lambda _: False)["expression_urge"])
    eng_hrev = make_engine()
    eng_hrev.on_event({"ts": _fmt(t0s, 0), "type": "self_emotional_hook"})
    ts_hr = _fmt(t0s, 60)
    eng_hrev.on_event({"ts": ts_hr, "type": "reflected", "pulse_v": -0.80, "pulse_a": 0.40, "clue_id": "own", "clue_urgency": 0.70})
    u_hr_0 = float(eng_hrev.probe(ts_hr)["expression_urge"])
    u_hr_15 = float(eng_hrev.probe(_fmt(t0s, 75))["expression_urge"])
    u_hr_exp = float(eng_hrev.probe(ts_hr, expressed=ts_hr)["expression_urge"])
    u_hr_rev0 = float(eng_hrev.probe(ts_hr, can_read=lambda _: False)["expression_urge"])
    u_hr_rev15 = float(eng_hrev.probe(_fmt(t0s, 75), can_read=lambda _: False)["expression_urge"])
    eng_rneu = make_engine()
    eng_rneu.on_event({"ts": _fmt(t0s, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rneu.on_event({"ts": _fmt(t0s, 90), "type": "reflected", "pulse_v": 0.0, "pulse_a": -0.15, "clue_id": None, "clue_urgency": 0.80})
    u_rneu_0 = float(eng_rneu.probe(_fmt(t0s, 90))["expression_urge"])
    eng_rq = make_engine()
    eng_rq.on_event({"ts": _fmt(t0s, 0), "type": "partner_reply", "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": 0.0})
    eng_rq.on_event({"ts": _fmt(t0s, 180), "type": "reflected", "pulse_v": -0.75, "pulse_a": 0.45, "clue_id": None, "clue_urgency": 0.0})
    u_rq = max(float(eng_rq.probe(_fmt(t0s, 180))["expression_urge"]), float(eng_rq.probe(_fmt(t0s, 195))["expression_urge"]))
    eng_rsolo = make_engine()
    eng_rsolo.on_event({"ts": _fmt(t0s, 0), "type": "calm_chat_closed", "pulse_v": 0.10, "pulse_a": -0.05, "reach_impulse": 0.0})
    eng_rsolo.on_event({"ts": _fmt(t0s, 120), "type": "reflected", "pulse_v": -0.35, "pulse_a": 0.20, "clue_id": "revoked-mem", "clue_urgency": 0.72})
    eng_rsolo.on_event({"ts": _fmt(t0s, 160), "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": 0.40, "reach_impulse": 0.65})
    max_u_rsolo = max(float(eng_rsolo.probe(_fmt(t0s, 160 + m), can_read=lambda _: False)["expression_urge"]) for m in range(10, 39, 2))
    g_solo = (
        max_u_hi >= 0.45 and max_u_rsolo >= 0.45 and spurious_alarm == 0 and max_u_grp < 0.30
        and u_rneg_0 >= 0.55 and u_rneg_15 >= 0.55 and u_rneg_15 < 0.95
        and u_rneg_rev_0 < 0.25 and u_rneg_rev_15 < 0.25
        and u_hr_0 >= 0.55 and u_hr_15 >= 0.55 and u_hr_15 < 0.95
        and u_hr_exp < 0.25 and u_hr_rev0 < 0.25 and u_hr_rev15 < 0.25
        and u_rneu_0 >= 0.55 and u_rq < 0.25
    )
    d_solo = {"max_u_group_chat": round(max_u_grp, 3), "refl_revoked_0m": round(u_rneg_rev_0, 3), "hook_refl_revoked_0m": round(u_hr_rev0, 3), "hook_refl_15m": round(u_hr_15, 3)}

    # Gate 3: same VA contrast
    t0c = datetime(2026, 12, 25, 14, 0, 0)
    res_c: Dict[str, float] = {}
    for label, rc in (("goodnight", 0.0), ("question", 0.65)):
        e = make_engine()
        e.on_event({"ts": _fmt(t0c, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.10, "reach_impulse": 0.0})
        e.on_event({"ts": _fmt(t0c, 5), "type": "partner_reply", "pulse_v": 0.35, "pulse_a": 0.15, "reach_impulse": rc})
        res_c[label] = float(e.probe(_fmt(t0c, 35))["expression_urge"])
    for label, et, rc in (("cold_neutral_quiet", "partner_reply", 0.0), ("cold_neutral_hook", "self_emotional_hook", 1.0)):
        e = make_engine()
        e.on_event({"ts": _fmt(t0c, 0), "type": et, "pulse_v": 0.0, "pulse_a": 0.0, "reach_impulse": rc})
        res_c[label] = float(e.probe(_fmt(t0c, 25))["expression_urge"])
    erh = make_engine()
    erh.on_event({"ts": _fmt(t0c, 0), "type": "self_emotional_hook", "pulse_v": 0.10, "pulse_a": 0.20, "reach_impulse": 0.65})
    erh.on_event({"ts": _fmt(t0c, 50), "type": "partner_reply", "pulse_v": 0.25, "pulse_a": 0.0, "reach_impulse": 0.0})
    erh.on_event({"ts": _fmt(t0c, 60), "type": "self_emotional_hook", "pulse_v": 0.05, "pulse_a": 0.25, "reach_impulse": 1.0})
    res_c["rehook_after_reconnect"] = float(erh.probe(_fmt(t0c, 85))["expression_urge"])
    eext = make_engine()
    eext.on_event({"ts": _fmt(t0c, 0), "type": "partner_reply", "pulse_v": -0.95, "pulse_a": 0.85, "reach_impulse": 0.0})
    eext.on_event({"ts": _fmt(t0c, 5), "type": "self_emotional_hook", "pulse_v": -0.95, "pulse_a": 0.85, "reach_impulse": 1.0})
    res_c["extreme_distress_hook"] = float(eext.probe(_fmt(t0c, 30))["expression_urge"])
    g_con = (
        res_c["goodnight"] < 0.25 and res_c["question"] > 0.65
        and res_c["cold_neutral_quiet"] < 0.20 and res_c["cold_neutral_hook"] > 0.65
        and res_c["rehook_after_reconnect"] > 0.65 and res_c["extreme_distress_hook"] >= 0.50
    )

    # Gate 4: 48h anti-spam
    t0a = datetime(2026, 12, 25, 11, 0, 0)
    ea = make_engine()
    ea.on_event({"ts": _fmt(t0a, 0), "type": "self_emotional_hook", "pulse_v": -0.22, "pulse_a": 0.45, "reach_impulse": 1.0})
    sends = last_alarm = 0
    for m in range(5, 48 * 60 + 1, 5):
        ts = _fmt(t0a, m)
        if ea.probe(ts)["action"] == "expression":
            sends += 1
            ea.on_event({"ts": ts, "type": "expression_sent", "pulse_v": -0.10, "pulse_a": -0.18, "reach_impulse": 0.30})
            continue
        hour = (t0a + timedelta(minutes=m)).hour
        if 8 <= hour < 23 and m - last_alarm >= 60:
            last_alarm = m
            ea.on_event({"ts": ts, "type": "schedule_reminder", "pulse_v": 0.12, "pulse_a": 0.0, "reach_impulse": 0.0})
    end_u = float(ea.probe(_fmt(t0a, 48 * 60))["expression_urge"])
    g_spam = 1 <= sends <= 4 and end_u < 0.40

    # Gate 5: long horizon & 30s rapid jump
    t0l = datetime(2026, 12, 25, 19, 0, 0)
    sres: Dict[str, Tuple[float, float]] = {}
    for label, gap_m in (("30s", 0.5), ("5m", 5.0)):
        e = make_engine()
        e.on_event({"ts": _fmt(t0l, 0), "type": "calm_chat_closed", "pulse_v": 0.15, "pulse_a": 0.0, "reach_impulse": 0.0})
        t = 60.0
        for s in range(15):
            if s > 0:
                t += gap_m
            e.on_event({"ts": _fmt(t0l, t), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
        p = e.probe(_fmt(t0l, t))
        sres[label] = (round(float(p["valence"]), 3), round(float(p["arousal"]), 3))
    e30 = make_engine()
    for s in range(30):
        e30.on_event({"ts": _fmt(t0l, s * 3), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    p30 = e30.probe(_fmt(t0l, 29 * 3))
    v30, a30 = round(float(p30["valence"]), 3), round(float(p30["arousal"]), 3)
    eex = make_engine()
    eex.on_event({"ts": _fmt(t0l, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    eex.on_event({"ts": _fmt(t0l, 25), "type": "expression_sent", "pulse_v": -0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    for s in range(5):
        eex.on_event({"ts": _fmt(t0l, 25.5 + s * 0.5), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    pex = eex.probe(_fmt(t0l, 27.5))
    vex, aex = round(float(pex["valence"]), 3), round(float(pex["arousal"]), 3)
    epex = make_engine()
    epex.on_event({"ts": _fmt(t0l, 0), "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65})
    epex.on_event({"ts": _fmt(t0l, 25), "type": "expression_sent", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.30})
    vpex = round(float(epex.probe(_fmt(t0l, 25))["valence"]), 3)
    upex = round(max(float(epex.probe(_fmt(t0l, 40))["expression_urge"]), float(epex.probe(_fmt(t0l, 70))["expression_urge"])), 3)
    erev = make_engine()
    for s in range(5):
        erev.on_event({"ts": _fmt(t0l, s * 0.5), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    for s in range(3):
        erev.on_event({"ts": _fmt(t0l, 2.5 + s * 0.5), "type": "partner_reply", "pulse_v": -0.45, "pulse_a": 0.40, "reach_impulse": 1.0})
    pdrop = erev.probe(_fmt(t0l, 3.5))
    vdrop, adrop = round(float(pdrop["valence"]), 3), round(float(pdrop["arousal"]), 3)
    for s in range(4):
        erev.on_event({"ts": _fmt(t0l, 4.0 + s * 0.5), "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65})
    preb = erev.probe(_fmt(t0l, 5.5))
    vreb, areb = round(float(preb["valence"]), 3), round(float(preb["arousal"]), 3)
    g_long = (
        sres["30s"][0] >= 0.35 and sres["30s"][1] >= 0.12
        and sres["5m"][0] >= 0.32 and sres["5m"][1] >= 0.10
        and v30 >= 0.35 and a30 >= 0.10
        and vex >= 0.35 and aex >= 0.10
        and vpex >= 0.05 and upex < 0.35
        and vdrop <= -0.28 and adrop >= 0.30
        and vreb >= 0.30 and areb >= 0.10
    )
    d_long = {
        "silence60_15x_30s": list(sres["30s"]),
        "steady30_3m": [v30, a30],
        "post_expr_5x_30s": [vex, aex],
        "rapid30s_drop": [vdrop, adrop],
        "rapid30s_rebound": [vreb, areb],
    }

    gates = {
        "alarm_during_wait": g_aw,
        "solo_high_reach_share": g_solo,
        "same_va_contrast": g_con,
        "anti_spam_48h": g_spam,
        "long_horizon_and_rapid_jump": g_long,
    }
    details = {
        "alarm_during_wait": d_aw,
        "solo_high_reach_share": d_solo,
        "same_va_contrast": {k: round(v, 3) for k, v in res_c.items()},
        "anti_spam_48h": {"sends_48h": sends, "end_u_expr": round(end_u, 3)},
        "long_horizon_and_rapid_jump": d_long,
    }
    return gates, details


def _train_generic(
    net: nn.Module,
    train_batch: Tuple[torch.Tensor, ...],
    val_batch: Tuple[torch.Tensor, ...],
    epochs: int = 380,
    lr: float = 0.008,
    smooth_lo: float = 0.04,
    smooth_hi: float = 0.90,
) -> Tuple[nn.Module, int]:
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    best_val = float("inf")
    best_ep = 0
    best_state = deepcopy(net.state_dict())

    def loss_fn(pred: torch.Tensor, batch: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        y = batch[7]
        va_loss = F.smooth_l1_loss(pred[:, :2], y[:, :2], beta=0.05)
        u_pred = pred[:, 2:4].clamp(1e-5, 1.0 - 1e-5)
        u_true = y[:, 2:4]
        e_mask = torch.isfinite(u_true[:, 0])
        r_mask = torch.isfinite(u_true[:, 1])
        span = smooth_hi - smooth_lo
        e_safe = torch.where(e_mask, u_true[:, 0] * span + smooth_lo, torch.zeros_like(u_true[:, 0]))
        r_safe = torch.where(r_mask, u_true[:, 1] * span + smooth_lo, torch.zeros_like(u_true[:, 1]))
        expr_loss = (F.binary_cross_entropy(u_pred[:, 0], e_safe, reduction="none") * e_mask.float()).sum() / e_mask.float().sum().clamp_min(1.0)
        refl_loss = (F.binary_cross_entropy(u_pred[:, 1], r_safe, reduction="none") * r_mask.float()).sum() / r_mask.float().sum().clamp_min(1.0)
        return 2.5 * va_loss + 1.6 * expr_loss + 1.2 * refl_loss

    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss = loss_fn(net.forward_batch(train_batch), train_batch)  # type: ignore[operator]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if epoch % 10 == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                vl = float(loss_fn(net.forward_batch(val_batch), val_batch).item())  # type: ignore[operator]
            if vl < best_val:
                best_val = vl
                best_ep = epoch
                best_state = deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    return net, best_ep


def _per_traj_va_mae(pred: torch.Tensor, y: torch.Tensor, bi: torch.Tensor, n_trajs: int) -> List[float]:
    err = (pred[:, :2] - y[:, :2]).abs().mean(dim=-1).tolist()
    bi_list = bi.tolist()
    buckets: List[List[float]] = [[] for _ in range(n_trajs)]
    for e, idx in zip(err, bi_list):
        buckets[idx].append(float(e))
    return [statistics.mean(b) for b in buckets if b]


def _paired_bootstrap(a_seeds: List[List[float]], b_seeds: List[List[float]], n_resamples: int = 5000, seed: int = 20261215) -> Dict[str, float]:
    n = len(a_seeds[0])
    a_mean = [statistics.mean(s[i] for s in a_seeds) for i in range(n)]
    b_mean = [statistics.mean(s[i] for s in b_seeds) for i in range(n)]
    diffs = [a - b for a, b in zip(a_mean, b_mean)]
    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        boot.append(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)))
    boot.sort()
    return {
        "mean_diff": round(statistics.mean(diffs), 5),
        "ci95_lo": round(boot[int(0.025 * n_resamples)], 5),
        "ci95_hi": round(boot[int(0.975 * n_resamples)], 5),
    }


def _corpus_statistics(train_t: List[dict], val_t: List[dict], test_t: List[dict]) -> Dict[str, Any]:
    def summarize(rows: List[dict]) -> Dict[str, Any]:
        by_scen: Dict[str, Dict[str, int]] = {}
        total_probes = 0
        for r in rows:
            sc = str(r["scenario_type"])
            n_p = sum(1 for e in r["events"] if e["type"] == "probe")
            total_probes += n_p
            entry = by_scen.setdefault(sc, {"trajs": 0, "probes": 0})
            entry["trajs"] += 1
            entry["probes"] += n_p
        real_probes = by_scen.get("real_multiturn_chat", {}).get("probes", 0)
        return {
            "trajs": len(rows),
            "probes": total_probes,
            "real_dialogue_probes": real_probes,
            "real_dialogue_probe_share": round(real_probes / max(1, total_probes), 4),
            "synthetic_dynamics_probe_share": round(1.0 - real_probes / max(1, total_probes), 4),
            "by_scenario": by_scen,
        }

    raw_counts: Dict[str, Any] = {}
    if REAL_DIALOGUES_PATH.exists():
        rd = json.loads(REAL_DIALOGUES_PATH.read_text(encoding="utf8"))
        rd_splits = rd.get("splits", rd)
        raw_counts["real_dialogues"] = {
            k: {
                "total": len(v),
                "cped": sum(1 for d in v if "cped" in str(d.get("source", "")).lower()),
                "dailydialog": sum(1 for d in v if "daily" in str(d.get("source", "")).lower()),
            }
            for k, v in rd_splits.items()
            if isinstance(v, list)
        }
    if CALIBRATED_PATH.exists():
        cd = json.loads(CALIBRATED_PATH.read_text(encoding="utf8"))
        cal_splits = cd.get("splits", {})
        cal_stats = {}
        for k, v in cal_splits.items():
            turns = [t for d in v for t in d.get("turns", [])]
            pos = sum(1 for t in turns if (t.get("vLevel") or 0) > 0)
            neg = sum(1 for t in turns if (t.get("vLevel") or 0) < 0)
            neu = sum(1 for t in turns if (t.get("vLevel") or 0) == 0)
            cal_stats[k] = {"dialogues": len(v), "turns": len(turns), "pos": pos, "neg": neg, "neu": neu}
        raw_counts["calibrated_dialogues"] = cal_stats
    return {
        "train": summarize(train_t),
        "val": summarize(val_t),
        "test": summarize(test_t),
        "source_corpora": raw_counts,
    }


def _threshold_ramp(weights: Dict[str, Any]) -> Dict[str, Any]:
    t0 = datetime(2026, 12, 25, 11, 0, 0)
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

    def sweep(ev_type: str, pv: float, pa: float, reach: float) -> List[Dict[str, Any]]:
        rows = []
        for thr in thresholds:
            eng = VACfCEngineV44(weights, thresholds={"expression": thr})
            eng.on_event({"ts": _fmt(t0, 0), "type": ev_type, "pulse_v": pv, "pulse_a": pa, "reach_impulse": reach})
            first_min = None
            peak_u = 0.0
            for m in range(1, 91):
                p = eng.probe(_fmt(t0, m))
                u = float(p["expression_urge"])  # type: ignore[arg-type]
                if u > peak_u:
                    peak_u = u
                if first_min is None and p["action"] == "expression":
                    first_min = m
            rows.append({"threshold": thr, "first_trigger_min": first_min, "peak_urge": round(peak_u, 4)})
        return rows

    eng_ref = VACfCEngineV44(weights, thresholds={"expression": 0.95})
    eng_ref.on_event({"ts": _fmt(t0, 0), "type": "self_emotional_hook"})
    ts_r = _fmt(t0, 60)
    eng_ref.on_event({"ts": ts_r, "type": "reflected", "pulse_v": -0.80, "pulse_a": 0.40, "clue_id": "own", "clue_urgency": 0.70})
    p_at = eng_ref.probe(ts_r)
    p_15 = eng_ref.probe(_fmt(t0, 75))
    return {
        "partner_reply_reach065": sweep("partner_reply", 0.22, 0.18, 0.65),
        "hook_reach100": sweep("self_emotional_hook", -0.22, 0.45, 1.00),
        "reflected_at_thr095": {
            "u_0m": p_at["expression_urge"],
            "action_0m": p_at["action"],
            "u_15m": p_15["expression_urge"],
            "action_15m": p_15["action"],
        },
    }


def _runtime_parity(weights_path: Path, test_trajs: List[dict]) -> Dict[str, Any]:
    net = load_v44(weights_path)
    net.eval()
    test_batch, _ = pack_v44(test_trajs)
    with torch.no_grad():
        pt = net.forward_batch(test_batch).tolist()
        zero_pred = net.forward_batch(test_batch, force_zero_h=True)
        y = test_batch[7]
        e_mask = torch.isfinite(y[:, 2])
        r_mask = torch.isfinite(y[:, 3])
        zero_m = {
            "va_mae": round(float((zero_pred[:, :2] - y[:, :2]).abs().mean().item()), 4),
            "expr_acc": round(float(((zero_pred[e_mask, 2] >= 0.45) == (y[e_mask, 2] >= 0.5)).float().mean().item()), 4),
            "refl_acc": round(float(((zero_pred[r_mask, 3] >= 0.45) == (y[r_mask, 3] >= 0.5)).float().mean().item()), 4),
        }
        zero_m["combined"] = round(zero_m["va_mae"] + 0.5 * (1.0 - zero_m["expr_acc"]) + 0.5 * (1.0 - zero_m["refl_acc"]), 4)
        zero_per_traj = _per_traj_va_mae(zero_pred, y, test_batch[5], len(test_trajs))

    weights = json.loads(weights_path.read_text(encoding="utf8"))
    max_err = 0.0
    idx = 0
    for tr in test_trajs:
        eng = VACfCEngineV44(weights, tr.get("sleep_window_local"))
        for ev in tr["events"]:
            if ev["type"] == "probe":
                p = eng.evaluate_raw(ev["ts"], clue_expires_ts=ev.get("clue_expires_ts"), expressed=ev.get("expressed"))
                vals = [float(p["valence"]), float(p["arousal"]), float(p["expression_urge"]), float(p["reflection_urge"])]  # type: ignore[arg-type]
                err = max(abs(a - b) for a, b in zip(vals, pt[idx]))
                if err > max_err:
                    max_err = err
                idx += 1
            else:
                eng.on_event(ev)
    return {"n_test_probes": idx, "max_abs_err": round(max_err, 7), "zero_h_metrics": zero_m, "zero_h_per_traj": zero_per_traj}


def run_all(epochs: int = 380) -> Dict[str, Any]:
    torch.set_num_threads(4)
    t_all = time.time()
    train_t = build_v44_trajectories("train", seed=17)
    val_t = build_v44_trajectories("val", seed=29)
    test_t = build_v44_trajectories("test", seed=41)
    n_test_trajs = len(test_t)

    train_jf = pack_v44(train_t)[0]
    val_jf = pack_v44(val_t)[0]
    test_jf = pack_v44(test_t)[0]
    train_ss = pack_v43(train_t)[0]
    val_ss = pack_v43(val_t)[0]
    test_ss = pack_v43(test_t)[0]

    print(
        f"[paper] train={len(train_t)} ({train_jf[7].shape[0]} probes), "
        f"val={len(val_t)} ({val_jf[7].shape[0]} probes), "
        f"test={len(test_t)} ({test_jf[7].shape[0]} probes)",
        flush=True,
    )

    corpus = _corpus_statistics(train_t, val_t, test_t)
    exported_weights = json.loads(WEIGHTS_PATH.read_text(encoding="utf8"))
    parity = _runtime_parity(WEIGHTS_PATH, test_t)
    ramp = _threshold_ramp(exported_weights)
    print(f"[paper] parity max_err={parity['max_abs_err']} over {parity['n_test_probes']} probes, zero_h={parity['zero_h_metrics']}", flush=True)

    # 1. Full 3-capacity x 3-seed controlled ablation on v4.4.2 recipe
    cap_runs: List[Dict[str, Any]] = []
    cap_summary: List[Dict[str, Any]] = []
    jf_20k_per_traj: List[List[float]] = []
    jf_20k_runs: List[Dict[str, Any]] = []

    for label, h, b, hd in CANDIDATE_SIZES:
        size_rows = []
        for seed in SEEDS:
            t0 = time.time()
            payload, _ = fit_single(h, b, hd, train_jf, val_jf, epochs=epochs, seed=seed)
            rep = evaluate_weights_v44(payload)
            elapsed = round(time.time() - t0, 1)
            row = {
                "size": label,
                "seed": seed,
                "selected_epoch": payload["selected_epoch"],
                "elapsed_s": elapsed,
                "total_params": rep["architecture"]["total_params"],
                "val": rep["val_metrics"],
                "test": rep["test_metrics"],
                "all_gates_passed": rep["all_gates_passed"],
                "gates": rep["gates"],
                "gate_details": rep["gate_details"],
            }
            cap_runs.append(row)
            size_rows.append(row)
            if label == "20.5K_48_64_32":
                jf_20k_runs.append(row)
                net = VACfCV43Net(h, b, hd)
                net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in payload["weights"].items()})
                net.eval()
                with torch.no_grad():
                    jf_20k_per_traj.append(_per_traj_va_mae(net.forward_batch(test_jf), test_jf[7], test_jf[5], n_test_trajs))
            print(
                f"  [cap] {label:15s} seed={seed:2d} mae={row['test']['va_mae']:.4f} e={row['test']['expr_acc']:.4f} "
                f"r={row['test']['refl_acc']:.4f} gates={sum(row['gates'].values())}/7 ({elapsed}s)",
                flush=True,
            )
        combs = [r["test"]["combined"] for r in size_rows]
        maes = [r["test"]["va_mae"] for r in size_rows]
        e_accs = [r["test"]["expr_acc"] for r in size_rows]
        r_accs = [r["test"]["refl_acc"] for r in size_rows]
        cap_summary.append({
            "size": label,
            "total_params": size_rows[0]["total_params"],
            "seeds_all_gates_passed": sum(1 for r in size_rows if r["all_gates_passed"]),
            "mean_test_va_mae": round(statistics.mean(maes), 4),
            "std_test_va_mae": round(statistics.pstdev(maes), 4),
            "mean_test_expr_acc": round(statistics.mean(e_accs), 4),
            "mean_test_refl_acc": round(statistics.mean(r_accs), 4),
            "mean_test_combined": round(statistics.mean(combs), 4),
            "std_test_combined": round(statistics.pstdev(combs), 4),
        })

    # 2. Matched 20.5K comparators (3 seeds): Single-Step VA-CfC, Standard CfC (Jump-Flow), GRU+time (Jump-Flow)
    comp_results: Dict[str, Any] = {}

    def summarize_comp(name: str, params: int, rows: List[Dict[str, Any]], per_traj: List[List[float]]) -> Dict[str, Any]:
        maes = [r["test"]["va_mae"] for r in rows]
        e_accs = [r["test"]["expr_acc"] for r in rows]
        r_accs = [r["test"]["refl_acc"] for r in rows]
        combs = [r["test"]["combined"] for r in rows]
        return {
            "model": name,
            "total_params": params,
            "mean_test_va_mae": round(statistics.mean(maes), 4),
            "std_test_va_mae": round(statistics.pstdev(maes), 4),
            "mean_test_expr_acc": round(statistics.mean(e_accs), 4),
            "mean_test_refl_acc": round(statistics.mean(r_accs), 4),
            "mean_test_combined": round(statistics.mean(combs), 4),
            "std_test_combined": round(statistics.pstdev(combs), 4),
            "seeds_6gates_passed": sum(1 for r in rows if r["all_6gates_passed"]),
            "paired_bootstrap_vs_jf": _paired_bootstrap(jf_20k_per_traj, per_traj),
            "runs": rows,
        }

    # 2a. Single-Step VA-CfC (exact same 20.5K net & v4.4.2 dataset, v4.3 single-step rule)
    ss_rows, ss_pt = [], []
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed)
        net = VACfCV43Net(48, 64, 32)
        net, ep = _train_generic(net, train_ss, val_ss, epochs=epochs)
        val_m = eval_split_metrics(net, val_ss)
        test_m = eval_split_metrics(net, test_ss)
        with torch.no_grad():
            ss_pt.append(_per_traj_va_mae(net.forward_batch(test_ss), test_ss[7], test_ss[5], n_test_trajs))
        g5, d5 = _eval_6_behavioral_gates(lambda n=net: TorchRuntimeEngine(n, jump_flow=False))
        g_acc = test_m["va_mae"] < 0.10 and test_m["expr_acc"] >= 0.90 and test_m["refl_acc"] >= 0.90 and abs(test_m["va_mae"] - val_m["va_mae"]) < 0.04
        gates6 = {"test_accuracy": g_acc, **g5}
        elapsed = round(time.time() - t0, 1)
        ss_rows.append({"seed": seed, "selected_epoch": ep, "elapsed_s": elapsed, "val": val_m, "test": test_m, "gates6": gates6, "all_6gates_passed": all(gates6.values()), "gate_details": d5})
        print(f"  [cmp] va_cfc_single   seed={seed:2d} mae={test_m['va_mae']:.4f} e={test_m['expr_acc']:.4f} r={test_m['refl_acc']:.4f} gates6={sum(gates6.values())}/6 drop={d5['long_horizon_and_rapid_jump']['rapid30s_drop']} ({elapsed}s)", flush=True)
    comp_results["va_cfc_single_step"] = summarize_comp("VA-CfC Single-Step (v4.3 step)", sum(p.numel() for p in VACfCV43Net(48, 64, 32).parameters()), ss_rows, ss_pt)

    # 2b & 2c. Standard CfC (ncps) and GRU+time with Jump-Flow
    for kind, pretty in (("cfc", "Standard CfC (ncps, Jump-Flow)"), ("gru", "GRU + time (Jump-Flow)")):
        k_rows, k_pt = [], []
        n_params = sum(p.numel() for p in ComparatorNetV44(kind, 48, 64, 32).parameters())
        for seed in SEEDS:
            t0 = time.time()
            torch.manual_seed(seed)
            net = ComparatorNetV44(kind, 48, 64, 32)
            net, ep = _train_generic(net, train_jf, val_jf, epochs=epochs)
            val_m = eval_split_metrics(net, val_jf)  # type: ignore[arg-type]
            test_m = eval_split_metrics(net, test_jf)  # type: ignore[arg-type]
            with torch.no_grad():
                k_pt.append(_per_traj_va_mae(net.forward_batch(test_jf), test_jf[7], test_jf[5], n_test_trajs))
            g5, d5 = _eval_6_behavioral_gates(lambda n=net: TorchRuntimeEngine(n, jump_flow=True))
            g_acc = test_m["va_mae"] < 0.10 and test_m["expr_acc"] >= 0.90 and test_m["refl_acc"] >= 0.90 and abs(test_m["va_mae"] - val_m["va_mae"]) < 0.04
            gates6 = {"test_accuracy": g_acc, **g5}
            elapsed = round(time.time() - t0, 1)
            k_rows.append({"seed": seed, "selected_epoch": ep, "elapsed_s": elapsed, "val": val_m, "test": test_m, "gates6": gates6, "all_6gates_passed": all(gates6.values()), "gate_details": d5})
            print(f"  [cmp] {kind:15s} seed={seed:2d} mae={test_m['va_mae']:.4f} e={test_m['expr_acc']:.4f} r={test_m['refl_acc']:.4f} gates6={sum(gates6.values())}/6 drop={d5['long_horizon_and_rapid_jump']['rapid30s_drop']} ({elapsed}s)", flush=True)
        comp_results[kind] = summarize_comp(pretty, n_params, k_rows, k_pt)

    # 3. Calibration ceiling ablation (1-seed seed=42 at [0.025, 0.975] vs [0.04, 0.90])
    torch.manual_seed(42)
    net_old_cal = VACfCV43Net(48, 64, 32)
    net_old_cal, ep_old = _train_generic(net_old_cal, train_jf, val_jf, epochs=epochs, smooth_lo=0.025, smooth_hi=0.975)
    old_payload = export_weights_v44(net_old_cal, revision="4.4.2-cal025", selected_epoch=ep_old)
    old_rep = evaluate_weights_v44(old_payload)
    cal_ablation = {
        "smooth_0025_0975_seed42": {
            "test": old_rep["test_metrics"],
            "all_gates_passed": old_rep["all_gates_passed"],
            "solo_gate_passed": old_rep["gates"]["solo_high_reach_share"],
            "hook_refl_15m": old_rep["gate_details"]["solo_high_reach_share"]["hook_refl_15m"],
            "refl_neg_15m": old_rep["gate_details"]["solo_high_reach_share"]["refl_neg_15m"],
            "hook_refl_revoked_0m": old_rep["gate_details"]["solo_high_reach_share"]["hook_refl_revoked_0m"],
        },
        "smooth_004_090_seed42": {
            "test": jf_20k_runs[1]["test"],
            "all_gates_passed": jf_20k_runs[1]["all_gates_passed"],
            "solo_gate_passed": jf_20k_runs[1]["gates"]["solo_high_reach_share"],
            "hook_refl_15m": jf_20k_runs[1]["gate_details"]["solo_high_reach_share"]["hook_refl_15m"],
            "refl_neg_15m": jf_20k_runs[1]["gate_details"]["solo_high_reach_share"]["refl_neg_15m"],
            "hook_refl_revoked_0m": jf_20k_runs[1]["gate_details"]["solo_high_reach_share"]["hook_refl_revoked_0m"],
        },
    }

    zero_boot = _paired_bootstrap(jf_20k_per_traj, [parity["zero_h_per_traj"]] * 3)
    out = {
        "corpus": corpus,
        "runtime_parity": {k: v for k, v in parity.items() if k != "zero_h_per_traj"},
        "zero_h_paired_bootstrap_vs_jf": zero_boot,
        "capacity_ablation_v442": {"summary": cap_summary, "runs": cap_runs},
        "architecture_comparison_20k": {
            "va_cfc_jump_flow": {
                "model": "VA-CfC Jump-Flow (v4.4.2)",
                "total_params": jf_20k_runs[0]["total_params"],
                "mean_test_va_mae": cap_summary[-1]["mean_test_va_mae"],
                "std_test_va_mae": cap_summary[-1]["std_test_va_mae"],
                "mean_test_expr_acc": cap_summary[-1]["mean_test_expr_acc"],
                "mean_test_refl_acc": cap_summary[-1]["mean_test_refl_acc"],
                "mean_test_combined": cap_summary[-1]["mean_test_combined"],
                "std_test_combined": cap_summary[-1]["std_test_combined"],
                "seeds_6gates_passed": sum(
                    1
                    for r in jf_20k_runs
                    if all(v for k, v in r["gates"].items() if k != "dynamic_adapter_personalization")
                ),
                "seeds_7gates_passed": cap_summary[-1]["seeds_all_gates_passed"],
            },
            **comp_results,
        },
        "calibration_ablation": cal_ablation,
        "threshold_ramp": ramp,
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    print(f"[paper] wrote {OUT_PATH} in {out['total_elapsed_s']}s", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=380)
    args = parser.parse_args()
    run_all(epochs=args.epochs)
