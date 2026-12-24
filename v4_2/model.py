"""PyTorch VA-CfC v4.2 network (100% v4.1 warm-start + 225-param expect_head) and batching."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from v4.model import LiquidCfCCellV4
from v4.state import (
    BACKBONE_UNITS,
    DEFAULT_THRESHOLD,
    HIDDEN_DIM,
    INPUT_DIM,
    SLEEP_WINDOW_DEFAULT,
    URGE_IN_DIM,
)
from v4_2.state import AffectStateV42, EXPECT_HEAD_UNITS


class VACfCV42Net(nn.Module):
    """VA-CfC v4.2: continuous VA + learned reply_expectation head + unified expression & reflection urges."""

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
        self.expect_head = nn.Sequential(
            nn.Linear(hidden_dim, EXPECT_HEAD_UNITS),
            nn.LayerNorm(EXPECT_HEAD_UNITS),
            nn.GELU(),
            nn.Linear(EXPECT_HEAD_UNITS, 1),
        )
        self.urge_head = nn.Sequential(
            nn.Linear(URGE_IN_DIM, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 2),
        )

    def read(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        va = torch.tanh(self.affect_head(h))
        exp = torch.sigmoid(self.expect_head(h))
        urge = torch.sigmoid(self.urge_head(torch.cat((h, va, exp, x[:, 7:10]), dim=-1)))
        return torch.cat((va, urge, exp), dim=-1)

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


def load_from_v41(path: Path) -> VACfCV42Net:
    """Warm-start cell, affect_head, and urge_head 100% from v4.1 weights; fresh expect_head."""
    net = VACfCV42Net()
    raw = json.loads(Path(path).read_text(encoding="utf8"))["weights"]
    state = net.state_dict()
    for k, v in raw.items():
        if k in state:
            state[k] = torch.tensor(v, dtype=state[k].dtype)
    net.load_state_dict(state)
    return net


def load_v42(path: Path) -> VACfCV42Net:
    net = VACfCV42Net()
    raw = json.loads(Path(path).read_text(encoding="utf8"))["weights"]
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in raw.items()})
    return net


def pack_v42(trajs: List[dict]) -> Tuple[Tuple[torch.Tensor, ...], List[Tuple[str, str]]]:
    events, probes, rows, targets, f_ranks, r_ranks = [], [], [], [], [], []
    for i, tr in enumerate(trajs):
        state = AffectStateV42(tr.get("sleep_window_local"))
        evs = []
        local: Dict[str, int] = {}
        for ev in tr["events"]:
            if ev["type"] == "probe":
                x, dt, _ = state.peek_probe(
                    ev["ts"],
                    clue_expires_ts=ev.get("clue_expires_ts"),
                    alarm_running=bool(ev.get("alarm_running", False)),
                    expressed=ev.get("expressed"),
                )
                local[ev["ts"]] = len(probes)
                probes.append((x, dt, i, len(evs)))
                rows.append((tr["traj_id"], ev["ts"]))
                raw_t = list(tr.get("targets", {}).get(ev["ts"], [0.0, 0.0, 0.0, 0.0, None]))
                if len(raw_t) == 4:
                    raw_t.append(None)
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


def export_weights_v42(net: VACfCV42Net, revision: str = "4.2.0", selected_epoch: int | None = None) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "version": "va_cfc_v4_2_learned_expectation",
        "revision": revision,
        "input_dim": INPUT_DIM,
        "hidden_dim": net.hidden_dim,
        "backbone_units": BACKBONE_UNITS,
        "expect_head_units": EXPECT_HEAD_UNITS,
        "thr_expression": DEFAULT_THRESHOLD,
        "thr_reflection": DEFAULT_THRESHOLD,
        "thr_followup": DEFAULT_THRESHOLD,
        "thr_recall": DEFAULT_THRESHOLD,
        "sleep_window_local": list(SLEEP_WINDOW_DEFAULT),
        "weights": {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()},
    }
    if selected_epoch is not None:
        payload["selected_epoch"] = selected_epoch
    return payload
