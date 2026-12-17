"""PyTorch VA-CfC v4 network, matched recurrent baselines, batching, and loss."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / ".deps") not in sys.path:
    sys.path.insert(0, str(ROOT / ".deps"))

from ncps.torch import CfCCell

from v4.state import (
    AffectStateV4,
    BACKBONE_UNITS,
    DEFAULT_THRESHOLD,
    HIDDEN_DIM,
    INPUT_DIM,
    SLEEP_WINDOW_DEFAULT,
    URGE_IN_DIM,
)


class LiquidCfCCellV4(nn.Module):
    def __init__(self, input_size: int = INPUT_DIM, hidden_size: int = HIDDEN_DIM, backbone_units: int = BACKBONE_UNITS) -> None:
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
            hx = x.new_zeros((x.size(0), self.hidden_size))
        z = self.backbone(torch.cat([x, hx], dim=-1))
        f1 = torch.tanh(self.ff1(z))
        f2 = torch.tanh(self.ff2(z))
        rate = F.softplus(self.time_a(z))
        t_interp = torch.sigmoid(rate * dt + self.time_b(z))
        decay = torch.exp(-rate * dt)
        return decay * hx + (1.0 - decay) * (f1 * (1.0 - t_interp) + f2 * t_interp)


class VACfCV4Net(nn.Module):
    """Dual-axis continuous-time VA-CfC v4 with unified expression and native reflection heads."""

    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = LiquidCfCCellV4(INPUT_DIM, hidden_dim, BACKBONE_UNITS)
        self.affect_head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 2),
        )
        self.urge_head = nn.Sequential(
            nn.Linear(URGE_IN_DIM, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 2),
        )

    def read(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        va = torch.tanh(self.affect_head(h))
        urge = torch.sigmoid(self.urge_head(torch.cat((h, va, x[:, 6:10]), dim=-1)))
        return torch.cat((va, urge), dim=-1)

    def forward_batch(self, batch: Tuple[torch.Tensor, ...], force_zero_h: bool = False) -> torch.Tensor:
        x, dt, mask, px, pdt, bi, hi = batch[:7]
        h = x.new_zeros((x.shape[0], self.hidden_dim))
        states = [h]
        for j in range(x.shape[1]):
            h = torch.where(mask[:, j], self.cell(x[:, j], h, dt[:, j]), h)
            states.append(h)
        ph = torch.stack(states, dim=1)[bi, hi]
        if force_zero_h:
            ph = torch.zeros_like(ph)
        return self.read(self.cell(px, ph, pdt), px)


class V4Network(nn.Module):
    """Matched recurrent architecture wrapper for va_cfc, gru, and ncps cfc comparisons."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        if kind == "va_cfc":
            base = VACfCV4Net()
            self.cell = base.cell
            self.affect_head = base.affect_head
            self.urge_head = base.urge_head
        elif kind == "gru":
            self.cell = nn.GRUCell(INPUT_DIM + 1, HIDDEN_DIM)
            self.affect_head = nn.Sequential(nn.Linear(HIDDEN_DIM, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 2))
            self.urge_head = nn.Sequential(nn.Linear(URGE_IN_DIM, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 2))
        elif kind == "cfc":
            self.cell = CfCCell(INPUT_DIM, HIDDEN_DIM, backbone_units=BACKBONE_UNITS)
            self.affect_head = nn.Sequential(nn.Linear(HIDDEN_DIM, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 2))
            self.urge_head = nn.Sequential(nn.Linear(URGE_IN_DIM, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 2))
        else:
            raise ValueError(f"Unknown model kind: {kind}")

    def step(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if self.kind == "gru":
            return self.cell(torch.cat((x, dt), dim=-1), h)
        if self.kind == "cfc":
            return self.cell(x, h, dt)[0]
        return self.cell(x, h, dt)

    def read(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        va = torch.tanh(self.affect_head(h))
        urge = torch.sigmoid(self.urge_head(torch.cat((h, va, x[:, 6:10]), dim=-1)))
        return torch.cat((va, urge), dim=-1)

    def forward(self, batch: Tuple[torch.Tensor, ...], force_zero_h: bool = False) -> torch.Tensor:
        x, dt, mask, px, pdt, bi, hi = batch[:7]
        h = x.new_zeros((x.shape[0], HIDDEN_DIM))
        states = [h]
        for j in range(x.shape[1]):
            h = torch.where(mask[:, j], self.step(x[:, j], h, dt[:, j]), h)
            states.append(h)
        ph = torch.stack(states, dim=1)[bi, hi]
        if force_zero_h:
            ph = torch.zeros_like(ph)
        return self.read(self.step(px, ph, pdt), px)


def pack_v4(trajs: List[dict]) -> Tuple[Tuple[torch.Tensor, ...], List[Tuple[str, str]]]:
    events, probes, rows, targets, f_ranks, r_ranks = [], [], [], [], [], []
    for i, tr in enumerate(trajs):
        state = AffectStateV4(tr.get("sleep_window_local"))
        evs = []
        local: Dict[str, int] = {}
        for ev in tr["events"]:
            if ev["type"] == "probe":
                x, dt, _ = state.peek_probe(
                    ev["ts"],
                    clue_expires_ts=ev.get("clue_expires_ts"),
                    alarm_running=bool(ev.get("alarm_running", False)),
                    expressed=ev.get("expressed"),
                    waiting=ev.get("waiting"),
                )
                local[ev["ts"]] = len(probes)
                probes.append((x, dt, i, len(evs)))
                rows.append((tr["traj_id"], ev["ts"]))
                raw_t = tr.get("targets", {}).get(ev["ts"], [0.0, 0.0, 0.0, 0.0])
                targets.append([float("nan") if v is None else float(v) for v in raw_t])
            else:
                x, dt = state.apply_real_event(ev)
                evs.append((x, dt))
        events.append(evs)
        order = tr.get("followup_order", [])
        if len(order) == 4 and all(t in local for t in order):
            f_ranks.append([local[t] for t in order])
        r_order = tr.get("reflection_order", [])
        if len(r_order) == 3 and all(t in local for t in r_order):
            r_ranks.append([local[t] for t in r_order])

    max_len = max((len(e) for e in events), default=0)
    x = torch.zeros(len(trajs), max_len, INPUT_DIM, dtype=torch.float32)
    dt = torch.zeros(len(trajs), max_len, 1, dtype=torch.float32)
    mask = torch.zeros(len(trajs), max_len, 1, dtype=torch.bool)
    for i, evs in enumerate(events):
        for j, (feat, delta) in enumerate(evs):
            x[i, j] = torch.tensor(feat, dtype=torch.float32)
            dt[i, j, 0] = float(delta)
            mask[i, j] = True
    px = torch.tensor([p[0] for p in probes], dtype=torch.float32)
    pdt = torch.tensor([[p[1]] for p in probes], dtype=torch.float32)
    bi = torch.tensor([p[2] for p in probes], dtype=torch.long)
    hi = torch.tensor([p[3] for p in probes], dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.float32)
    fr = torch.tensor(f_ranks, dtype=torch.long).reshape(-1, 4)
    rr = torch.tensor(r_ranks, dtype=torch.long).reshape(-1, 3)
    return (x, dt, mask, px, pdt, bi, hi, y, fr, rr), rows


def loss_v4(pred: torch.Tensor, batch: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    y, f_ranks, r_ranks = batch[7:10]
    va = 1.5 * F.smooth_l1_loss(pred[:, :2], y[:, :2], reduction="sum")
    u_pred = pred[:, 2:].clamp(1e-5, 1.0 - 1e-5)
    u_true = y[:, 2:]
    valid = ~torch.isnan(u_true)
    safe_true = torch.where(valid, u_true, torch.zeros_like(u_true))
    urge = (F.binary_cross_entropy(u_pred, safe_true, reduction="none") * valid.float()).sum()
    rank_loss = pred.new_zeros(())
    denom = 2 * len(y) + int(valid.sum().item())
    if len(f_ranks):
        p = pred[f_ranks]
        margins = pred.new_tensor([[0.12, 0.08], [0.10, 0.08], [0.30, 0.35]])
        diffs = p[:, :-1, 1:3] - p[:, 1:, 1:3]
        rank_loss = rank_loss + 5.0 * F.relu(margins - diffs).sum()
        denom += 6 * len(f_ranks)
    if len(r_ranks):
        rp = pred[r_ranks]  # [N, 3, 4]: [early, trigger, post_reflect_cooldown]
        u_early = rp[:, 0, 3]
        u_trig = rp[:, 1, 3]
        u_cool = rp[:, 2, 3]
        rank_loss = rank_loss + 0.8 * (F.relu(0.35 - (u_trig - u_early)) + F.relu(0.35 - (u_trig - u_cool))).sum()
        denom += 2 * len(r_ranks)
    return (va + urge + rank_loss) / max(1, denom)


def export_weights_dict(
    model: nn.Module,
    thr_expression: float = DEFAULT_THRESHOLD,
    thr_reflection: float = DEFAULT_THRESHOLD,
) -> Dict[str, object]:
    sd = model.state_dict()
    return {
        "version": "va_cfc_v4_unified_reflection",
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "backbone_units": BACKBONE_UNITS,
        "thr_expression": thr_expression,
        "thr_reflection": thr_reflection,
        "thr_followup": thr_expression,
        "thr_recall": thr_reflection,
        "sleep_window_local": list(SLEEP_WINDOW_DEFAULT),
        "event_impulse_dt_floor_hours": 0.25,
        "num_params": sum(p.numel() for p in model.parameters()),
        "weights": {k: v.detach().cpu().tolist() for k, v in sd.items()},
    }
