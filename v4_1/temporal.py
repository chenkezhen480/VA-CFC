"""Fine-tune the shipped 12-input cell, keeping the v4 clock and both initiative heads."""
import json
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from v4.model import VACfCV4Net, export_weights_dict, pack_v4
from .dialogues import calibration, synthetic

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "v4/data"
BASE = V4 / "va_cfc_v4.json"
OUTPUT = HERE / "weights/va_cfc_v4_weights.json"


def legacy(split):
    return [r for r in map(json.loads, (V4 / "trajectories_v4.jsonl").read_text(encoding="utf8").splitlines())
            if r["split_hint"] == split]


def load(path):
    model = VACfCV4Net()
    model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(path.read_text())["weights"].items()})
    return model


def batches(model, split, samples, seed):
    old = pack_v4(legacy(split))[0]
    frozen = model.forward_batch(old).detach()
    new = pack_v4(list(synthetic(split, samples, seed, (7, 22))))[0]
    timing = pack_v4(list(calibration(seed, 12 * samples)))[0]
    return old, frozen, new, timing, model.forward_batch(timing).detach()


def objective(net, data):
    old, ref, new, timing, teacher = data
    p = net.forward_batch(old)
    q = net.forward_batch(new)
    # Retain old timing/ranking and guard behavior on the original short scenarios.
    replay = F.mse_loss(p[:, :2], old[7][:, :2]) + .65 * F.mse_loss(p[:, :2], ref[:, :2])
    preserve = F.binary_cross_entropy(p[:, 2:], ref[:, 2:])
    active = new[4][:, 0] == 0
    # Schedule reminders have no chat flags. They are rare and can resemble a time probe.
    events = new[0][new[5], new[6] - 1]
    reminder = active & (events[:, 2:6].sum(dim=1) == 0)
    va = (q[:, :2] - new[7][:, :2]).square().mean(dim=1)
    target = new[7][:, 2:]
    mask = target.isfinite()
    action = F.binary_cross_entropy(q[:, 2:], target.nan_to_num(), reduction="none")
    cues = net.forward_batch(timing)[:, 2:]
    continuity = F.binary_cross_entropy(cues, teacher[:, 2:])
    return (.18 * continuity + 5 * replay + .26 * preserve + va[active].mean() + .7 * va[~active].mean()
            + .045 * action[reminder].mean() + .05 * va[reminder].mean()
            + .06 * action[mask & active[:, None]].mean()
            + .055 * action[mask & ~active[:, None]].mean())


def fit(epochs=400):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    net = load(BASE)
    train, val = batches(net, "train", 18, 973), batches(net, "val", 5, 257)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss = objective(net, train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if epoch % 5 == 0:
            with torch.no_grad():
                score = objective(net, val).item()
                if score < best:
                    best, selected, checkpoint = score, epoch, deepcopy(net.state_dict())
                if epoch % 100 == 0:
                    print(epoch, loss.item(), score, flush=True)
    net.load_state_dict(checkpoint)
    return {**export_weights_dict(net), "revision": "4.1.0", "selected_epoch": selected}


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(fit(), separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
