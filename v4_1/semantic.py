"""Adapt the 6,386-parameter readout, leaving Qwen and clue prototypes frozen."""
from copy import deepcopy
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .voices import HEAD, OUTPUT, VECTORS, digest, examples, prompts


def dataset():
    rows = list(examples())
    with np.load(VECTORS) as archive:
        if archive["digest"].item() != digest(prompts(rows)):
            raise ValueError("Corpus changed. Run v4_1.encode first.")
        x = F.normalize(torch.from_numpy(archive["x"]), dim=1)
    y = torch.tensor([[r["v"], r["a"]] for r in rows])
    return rows, x, y


def fit():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    rows, x, y = dataset()
    raw = json.loads(HEAD.read_text(encoding="utf8"))
    net = nn.Sequential(nn.Linear(raw["mrl_dim"], raw["hidden_dim"]), nn.LayerNorm(raw["hidden_dim"]),
                        nn.GELU(), nn.Dropout(.12), nn.Linear(raw["hidden_dim"], 2), nn.Tanh())
    net.load_state_dict({key.removeprefix("net."): torch.tensor(w) for key, w in raw["weights"].items()})
    legacy = torch.tensor([r["split"] == "train" and r["source"] == "legacy" for r in rows])
    train = torch.tensor([r["split"] == "train" and r["source"] != "legacy" for r in rows])
    val = torch.tensor([r["split"] == "val" for r in rows])
    net.eval()
    # Retain responses around short inputs, including small encoder perturbations.
    teacher = deepcopy(net).requires_grad_(False)
    ref = teacher(x[legacy])
    anchors = F.normalize(torch.randn(2048, x.shape[1]), dim=1)
    outside = teacher(anchors)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.01)
    best = float("inf")
    for epoch in range(1, 241):
        net.train()
        opt.zero_grad()
        voice = F.mse_loss(net(x[train]), y[train])
        net.eval()
        old = net(x[legacy])
        nearby = F.normalize(x[legacy] + .018 * torch.randn_like(x[legacy]), dim=1)
        retain = F.mse_loss(net(nearby), teacher(nearby)) + .5 * F.mse_loss(net(anchors), outside)
        loss = voice + F.mse_loss(old, y[legacy]) + 2 * F.mse_loss(old, ref) + 2 * retain
        loss.backward()
        opt.step()
        with torch.no_grad():
            score = (net(x[val]) - y[val]).abs().mean().item()
            if score < best:
                best, selected, checkpoint = score, epoch, deepcopy(net.state_dict())
    print(f"validation VA MAE {best:.4f} at epoch {selected}")
    return {**raw, "version": "semantic_va_head_v4_5_ctx", "revision": "4.1.0", "selected_epoch": selected,
            "weights": {"net." + k: w.tolist() for k, w in checkpoint.items()}}


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(fit(), separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
