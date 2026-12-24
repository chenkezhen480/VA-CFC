"""Warm-start train VA-CfC v4.2 from v4.1.0 weights with real-chat timelines and 5-dim supervision."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

from v4_2.dataset import build_v42_trajectories, remap_v4_for_v42
from v4_2.model import VACfCV42Net, export_weights_v42, load_from_v41, pack_v42

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V41_WEIGHTS = ROOT / "v4_1" / "weights" / "va_cfc_v4_weights.json"
OUTPUT = HERE / "weights" / "va_cfc_v4_2_weights.json"


def _v42_loss(pred: torch.Tensor, batch: tuple, weight_va: float = 1.5, weight_expect: float = 1.4, weight_urge: float = 1.0) -> torch.Tensor:
    y, f_ranks, r_ranks = batch[7:10]
    va_loss = F.smooth_l1_loss(pred[:, :2], y[:, :2], beta=0.05)

    u_pred = pred[:, 2:4].clamp(1e-5, 1.0 - 1e-5)
    u_true = y[:, 2:4]
    u_mask = torch.isfinite(u_true)
    u_safe = torch.where(u_mask, u_true, torch.zeros_like(u_true))
    urge_loss = (F.binary_cross_entropy(u_pred, u_safe, reduction="none") * u_mask.float()).sum() / u_mask.float().sum().clamp_min(1.0)

    e_pred = pred[:, 4].clamp(1e-5, 1.0 - 1e-5)
    e_true = y[:, 4]
    e_mask = torch.isfinite(e_true)
    e_safe = torch.where(e_mask, e_true, torch.zeros_like(e_true))
    exp_loss = (F.binary_cross_entropy(e_pred, e_safe, reduction="none") * e_mask.float()).sum() / e_mask.float().sum().clamp_min(1.0)

    rank_loss = pred.new_zeros(())
    if f_ranks.numel() > 0:
        fp = u_pred[f_ranks, 0]
        rank_loss = rank_loss + (
            F.relu(fp[:, 1] - fp[:, 0] + 0.05).mean()
            + F.relu(fp[:, 2] - fp[:, 1] + 0.05).mean()
            + F.relu(fp[:, 3] - fp[:, 2] + 0.05).mean()
        )
    if r_ranks.numel() > 0:
        rp = u_pred[r_ranks, 1]
        rank_loss = rank_loss + (
            F.relu(rp[:, 0] - rp[:, 1] + 0.10).mean()
            + F.relu(rp[:, 2] - rp[:, 1] + 0.10).mean()
        )

    return weight_va * va_loss + weight_urge * urge_loss + weight_expect * exp_loss + 0.25 * rank_loss


def fit(epochs: int = 480, seed: int = 17) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    net = load_from_v41(V41_WEIGHTS)
    # Build split-isolated datasets
    train_legacy = pack_v42(remap_v4_for_v42("train"))[0]
    val_legacy = pack_v42(remap_v4_for_v42("val"))[0]
    train_v42 = pack_v42(build_v42_trajectories("train", seed=973, repeats=14, lengths=(5, 22)))[0]
    val_v42 = pack_v42(build_v42_trajectories("val", seed=257, repeats=5, lengths=(6, 22)))[0]

    # Stage 1: warm up expect_head for 60 epochs with backbone frozen so random expect_head
    # gradients never destabilize the v4.1 cell and affect_head.
    for name, p in net.named_parameters():
        p.requires_grad = name.startswith("expect_head.")
    opt_warm = torch.optim.AdamW(net.expect_head.parameters(), lr=0.015, weight_decay=1e-4)
    for _ in range(60):
        opt_warm.zero_grad()
        loss = _v42_loss(net.forward_batch(train_v42), train_v42, weight_va=0.0, weight_urge=0.3, weight_expect=2.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.expect_head.parameters(), 1.0)
        opt_warm.step()

    # Stage 2: joint fine-tuning with cosine schedule and strong legacy + new balance
    for p in net.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in net.named_parameters() if not n.startswith("expect_head.")], "lr": 0.0028},
            {"params": list(net.expect_head.parameters()), "lr": 0.0060},
        ],
        weight_decay=0.001,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)

    best_score = float("inf")
    selected = 0
    best_state = deepcopy(net.state_dict())

    def eval_val() -> float:
        with torch.no_grad():
            l_leg = _v42_loss(net.forward_batch(val_legacy), val_legacy, weight_va=3.0, weight_urge=1.2, weight_expect=0.8)
            l_new = _v42_loss(net.forward_batch(val_v42), val_v42, weight_va=2.5, weight_urge=1.4, weight_expect=1.8)
            return float((l_leg + 1.5 * l_new).item())

    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        l_leg = _v42_loss(net.forward_batch(train_legacy), train_legacy, weight_va=3.0, weight_urge=1.2, weight_expect=0.8)
        l_new = _v42_loss(net.forward_batch(train_v42), train_v42, weight_va=2.5, weight_urge=1.4, weight_expect=1.8)
        loss = l_leg + 1.5 * l_new
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if epoch % 5 == 0:
            score = eval_val()
            if score < best_score:
                best_score = score
                selected = epoch
                best_state = deepcopy(net.state_dict())
            if epoch % 100 == 0:
                print(f"epoch={epoch} train={loss.item():.4f} val={score:.4f} best={best_score:.4f}@{selected}", flush=True)

    net.load_state_dict(best_state)
    return export_weights_v42(net, revision="4.2.0", selected_epoch=selected)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = fit()
    OUTPUT.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
    print(f"Saved {OUTPUT} ({OUTPUT.stat().st_size} bytes, epoch={payload['selected_epoch']})")
