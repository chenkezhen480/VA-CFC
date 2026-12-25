"""PyTorch VA-CfC v4.3 pure 4-output dynamic-capacity network, batching, and export."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from v4.model import LiquidCfCCellV4
from v4.state import DEFAULT_THRESHOLD, INPUT_DIM, SLEEP_WINDOW_DEFAULT
from v4_3.state import AffectStateV43


class VACfCV43Net(nn.Module):
    """VA-CfC v4.3: continuous (valence, arousal) + unified (expression_urge, reflection_urge).

    Removes the standalone expect_head so partner expectation, solo sharing drive, and emotional
    pull live inside the continuous-time hidden state h driving expression_urge.
    """

    def __init__(self, hidden_dim: int = 32, backbone_units: int = 64, head_dim: int = 24) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.backbone_units = backbone_units
        self.head_dim = head_dim
        self.urge_in_dim = hidden_dim + 5  # h + [v, a, has_thought, ctx_v, ctx_u]
        self.cell = LiquidCfCCellV4(INPUT_DIM, hidden_dim, backbone_units)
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

    def read(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        va = torch.tanh(self.affect_head(h))
        urge = torch.sigmoid(self.urge_head(torch.cat((h, va, x[:, 7:10]), dim=-1)))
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


def load_v43(path: Path) -> VACfCV43Net:
    raw = json.loads(Path(path).read_text(encoding="utf8"))
    net = VACfCV43Net(
        hidden_dim=int(raw["hidden_dim"]),
        backbone_units=int(raw["backbone_units"]),
        head_dim=int(raw["head_dim"]),
    )
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in raw["weights"].items()})
    return net


def pack_v43(trajs: List[dict]) -> Tuple[Tuple[torch.Tensor, ...], List[Tuple[str, str]]]:
    events, probes, rows, targets, f_ranks, r_ranks = [], [], [], [], [], []
    for i, tr in enumerate(trajs):
        state = AffectStateV43(tr.get("sleep_window_local"))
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
                raw_t = list(tr.get("targets", {}).get(ev["ts"], [0.0, 0.0, 0.0, 0.0]))[:4]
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


def export_weights_v43(
    net: VACfCV43Net, revision: str = "4.3.0", selected_epoch: int | None = None
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "version": "va_cfc_v4_3_unified_expression",
        "revision": revision,
        "input_dim": INPUT_DIM,
        "hidden_dim": net.hidden_dim,
        "backbone_units": net.backbone_units,
        "head_dim": net.head_dim,
        "urge_in_dim": net.urge_in_dim,
        "thr_expression": DEFAULT_THRESHOLD,
        "thr_reflection": DEFAULT_THRESHOLD,
        "sleep_window_local": list(SLEEP_WINDOW_DEFAULT),
        "weights": {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()},
    }
    if selected_epoch is not None:
        payload["selected_epoch"] = selected_epoch
    return payload
