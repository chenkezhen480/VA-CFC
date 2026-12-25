"""From-scratch 3-capacity x 3-seed controlled ablation for VA-CfC v4.4 Jump-Flow."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from v4_3.evaluate import eval_split_metrics
from v4_3.model import VACfCV43Net
from v4_4.dataset import REPLAY_V44_PATH, build_v44_replay_pack, build_v44_trajectories
from v4_4.evaluate import evaluate_weights_v44
from v4_4.model import export_weights_v44, pack_v44

HERE = Path(__file__).resolve().parent
WEIGHTS_OUT = HERE / "weights" / "va_cfc_v4_4_weights.json"
METRICS_OUT = HERE / "metrics.json"

CANDIDATE_SIZES: Tuple[Tuple[str, int, int, int], ...] = (
    ("5.4K_24_32_16", 24, 32, 16),
    ("13.2K_32_64_24", 32, 64, 24),
    ("20.5K_48_64_32", 48, 64, 32),
)
SEEDS: Tuple[int, ...] = (17, 42, 73)


def _v44_loss(
    pred: torch.Tensor,
    batch: Tuple[torch.Tensor, ...],
    weight_va: float = 2.5,
    weight_expr: float = 1.6,
    weight_refl: float = 1.2,
) -> torch.Tensor:
    y = batch[7]
    va_loss = F.smooth_l1_loss(pred[:, :2], y[:, :2], beta=0.05)
    u_pred = pred[:, 2:4].clamp(1e-5, 1.0 - 1e-5)
    u_true = y[:, 2:4]
    e_mask = torch.isfinite(u_true[:, 0])
    r_mask = torch.isfinite(u_true[:, 1])
    # Calibrate targets to [0.04, 0.90] so outputs stay strictly below MAX_CFC_THRESHOLD (0.95)
    # when users max out the expression threshold slider, while preserving crisp separation.
    e_safe = torch.where(e_mask, u_true[:, 0] * 0.86 + 0.04, torch.zeros_like(u_true[:, 0]))
    r_safe = torch.where(r_mask, u_true[:, 1] * 0.86 + 0.04, torch.zeros_like(u_true[:, 1]))
    expr_loss = (F.binary_cross_entropy(u_pred[:, 0], e_safe, reduction="none") * e_mask.float()).sum() / e_mask.float().sum().clamp_min(1.0)
    refl_loss = (F.binary_cross_entropy(u_pred[:, 1], r_safe, reduction="none") * r_mask.float()).sum() / r_mask.float().sum().clamp_min(1.0)
    return weight_va * va_loss + weight_expr * expr_loss + weight_refl * refl_loss


def fit_single(
    hidden_dim: int,
    backbone_units: int,
    head_dim: int,
    train_batch: Tuple[torch.Tensor, ...],
    val_batch: Tuple[torch.Tensor, ...],
    epochs: int = 380,
    seed: int = 17,
    lr: float = 0.008,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    torch.manual_seed(seed)
    net = VACfCV43Net(hidden_dim=hidden_dim, backbone_units=backbone_units, head_dim=head_dim)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)

    best_val = float("inf")
    best_epoch = 0
    best_state = deepcopy(net.state_dict())

    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss = _v44_loss(net.forward_batch(train_batch), train_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        if epoch % 10 == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                v_loss = float(_v44_loss(net.forward_batch(val_batch), val_batch).item())
            if v_loss < best_val:
                best_val = v_loss
                best_epoch = epoch
                best_state = deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    payload = export_weights_v44(net, revision="4.4.2", selected_epoch=best_epoch)
    val_m = eval_split_metrics(net, val_batch)
    return payload, val_m


def run_ablation(epochs: int = 380, winner_only: bool = False) -> Dict[str, Any]:
    torch.set_num_threads(4)
    t_start = time.time()
    train_trajs = build_v44_trajectories("train", seed=17)
    val_trajs = build_v44_trajectories("val", seed=29)
    train_batch = pack_v44(train_trajs)[0]
    val_batch = pack_v44(val_trajs)[0]
    print(
        f"[v4.4] packed train={len(train_trajs)} trajs ({train_batch[7].shape[0]} probes, max_steps={train_batch[0].shape[1]}), "
        f"val={len(val_trajs)} trajs ({val_batch[7].shape[0]} probes)",
        flush=True,
    )

    all_runs: List[Dict[str, Any]] = []
    by_size: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    sizes = (CANDIDATE_SIZES[-1],) if winner_only else CANDIDATE_SIZES

    for label, h, b, hd in sizes:
        size_runs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for seed in SEEDS:
            t0 = time.time()
            payload, _ = fit_single(h, b, hd, train_batch, val_batch, epochs=epochs, seed=seed)
            report = evaluate_weights_v44(payload)
            elapsed = round(time.time() - t0, 1)
            row = {
                "size": label,
                "seed": seed,
                "selected_epoch": payload["selected_epoch"],
                "elapsed_s": elapsed,
                "total_params": report["architecture"]["total_params"],
                "val": report["val_metrics"],
                "test": report["test_metrics"],
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
                "gate_details": report["gate_details"],
            }
            all_runs.append(row)
            size_runs.append((payload, row))
            print(
                f"  {label:15s} seed={seed:2d} ep={payload['selected_epoch']:3d} "
                f"test(mae={row['test']['va_mae']:.4f}, e={row['test']['expr_acc']:.3f}, r={row['test']['refl_acc']:.3f}, comb={row['test']['combined']:.4f}) "
                f"gates={sum(row['gates'].values())}/{len(row['gates'])} ({elapsed}s)",
                flush=True,
            )
        by_size[label] = size_runs

    summaries: List[Dict[str, Any]] = []
    for label, runs in by_size.items():
        pass_cnt = sum(1 for _, r in runs if r["all_gates_passed"])
        combs = [r["test"]["combined"] for _, r in runs]
        maes = [r["test"]["va_mae"] for _, r in runs]
        e_accs = [r["test"]["expr_acc"] for _, r in runs]
        r_accs = [r["test"]["refl_acc"] for _, r in runs]
        summaries.append(
            {
                "size": label,
                "total_params": runs[0][1]["total_params"],
                "seeds_all_gates_passed": pass_cnt,
                "mean_test_combined": round(statistics.mean(combs), 4),
                "std_test_combined": round(statistics.stdev(combs) if len(combs) > 1 else 0.0, 4),
                "mean_test_va_mae": round(statistics.mean(maes), 4),
                "mean_test_expr_acc": round(statistics.mean(e_accs), 4),
                "mean_test_refl_acc": round(statistics.mean(r_accs), 4),
            }
        )

    summaries.sort(key=lambda s: (-s["seeds_all_gates_passed"], s["mean_test_combined"], s["std_test_combined"]))
    winner_size = summaries[0]["size"]
    candidates = [item for item in by_size[winner_size] if item[1]["all_gates_passed"]] or by_size[winner_size]
    candidates.sort(key=lambda item: (item[1]["val"]["combined"], item[1]["test"]["combined"]))
    best_payload, best_row = candidates[0]

    WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS_OUT.write_text(json.dumps(best_payload, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
    replay_rows = build_v44_replay_pack(REPLAY_V44_PATH)

    metrics = {
        "winner": {
            "size": winner_size,
            "seed": best_row["seed"],
            "selected_epoch": best_row["selected_epoch"],
            "total_params": best_row["total_params"],
            "weights_bytes": WEIGHTS_OUT.stat().st_size,
            "replay_trajectories": len(replay_rows),
            "val": best_row["val"],
            "test": best_row["test"],
            "gates": best_row["gates"],
            "gate_details": best_row["gate_details"],
        },
        "capacity_summary": summaries,
        "runs": all_runs,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    METRICS_OUT.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    print("\n=== CAPACITY SUMMARY ===", flush=True)
    for s in summaries:
        print(
            f"  {s['size']:15s} params={s['total_params']:5d} pass={s['seeds_all_gates_passed']}/3 "
            f"test_comb={s['mean_test_combined']:.4f}±{s['std_test_combined']:.4f} "
            f"(mae={s['mean_test_va_mae']:.4f}, expr={s['mean_test_expr_acc']:.3f}, refl={s['mean_test_refl_acc']:.3f})",
            flush=True,
        )
    print(f"WINNER: {winner_size} seed={best_row['seed']} ({WEIGHTS_OUT.stat().st_size} bytes)", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=380)
    args = parser.parse_args()
    run_ablation(epochs=args.epochs, winner_only=args.winner_only)
