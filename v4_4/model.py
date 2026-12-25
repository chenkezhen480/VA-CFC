"""PyTorch batching and weight export for VA-CfC v4.4 Jump-Flow (reuses VACfCV43Net)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from v4.state import DEFAULT_THRESHOLD, INPUT_DIM, SLEEP_WINDOW_DEFAULT
from v4_3.model import VACfCV43Net, load_v43
from v4_4.state import AffectStateV44

load_v44 = load_v43


def pack_v44(trajs: List[dict]) -> Tuple[Tuple[torch.Tensor, ...], List[Tuple[str, str]]]:
    events, probes, rows, targets, f_ranks, r_ranks = [], [], [], [], [], []
    for i, tr in enumerate(trajs):
        state = AffectStateV44(tr.get("sleep_window_local"))
        evs: List[Tuple[List[float], float]] = []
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
                evs.extend(state.apply_real_event_steps(ev))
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


def export_weights_v44(
    net: VACfCV43Net, revision: str = "4.4.0", selected_epoch: int | None = None
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "version": "va_cfc_v4_4_jump_flow",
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
