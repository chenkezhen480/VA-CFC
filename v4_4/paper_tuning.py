"""Validation-only hyperparameter grid search + 3-seed test evaluation for Preprint v3 comparators.

Eliminates the shared-hyperparameter caveat in Table 6 by tuning (lr, weight_decay)
independently on the validation split (zero test leakage) for:
  - Standard CfC (ncps, Jump-Flow, H=48, 19,940 params)
  - GRU + time (Jump-Flow, H=64, 19,748 params — parameter-matched)
  - VA-CfC Single-Step (v4.3 step rule, H=48, 20,068 params)

Writes v4_4/paper_tuning.json without touching exported v4.4.2 weights or replay files.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from v4_3.evaluate import eval_split_metrics
from v4_3.model import VACfCV43Net, pack_v43
from v4_4.dataset import build_v44_trajectories
from v4_4.model import load_v44, pack_v44
from v4_4.paper_benchmarks import (
    ComparatorNetV44,
    TorchRuntimeEngine,
    _eval_6_behavioral_gates,
    _paired_bootstrap,
    _per_traj_va_mae,
)
from v4_4.train import SEEDS, fit_single

HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = HERE / "weights" / "va_cfc_v4_4_weights.json"
OUT_PATH = HERE / "paper_tuning.json"

GRID: Tuple[Tuple[float, float], ...] = (
    (0.0015, 0.0005),
    (0.0015, 0.0015),
    (0.0040, 0.0005),
    (0.0040, 0.0015),
    (0.0080, 0.0005),
    (0.0080, 0.0015),
)


def _train_with_hp(
    net: nn.Module,
    train_batch: Tuple[torch.Tensor, ...],
    val_batch: Tuple[torch.Tensor, ...],
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Tuple[nn.Module, int]:
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=max(0.0001, lr * 0.025))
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
        e_safe = torch.where(e_mask, u_true[:, 0] * 0.86 + 0.04, torch.zeros_like(u_true[:, 0]))
        r_safe = torch.where(r_mask, u_true[:, 1] * 0.86 + 0.04, torch.zeros_like(u_true[:, 1]))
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


def run_tuning(epochs: int = 380) -> Dict[str, Any]:
    torch.set_num_threads(4)
    t_all = time.time()
    train_t = build_v44_trajectories("train", seed=17)
    val_t = build_v44_trajectories("val", seed=29)
    test_t = build_v44_trajectories("test", seed=41)
    n_test = len(test_t)

    train_jf, val_jf, test_jf = pack_v44(train_t)[0], pack_v44(val_t)[0], pack_v44(test_t)[0]
    train_ss, val_ss, test_ss = pack_v43(train_t)[0], pack_v43(val_t)[0], pack_v43(test_t)[0]

    # Reference 3-seed VA-CfC Jump-Flow per-traj MAE (reuse exported seed 42 + train seeds 17, 73)
    jf_pt: List[List[float]] = []
    for seed in SEEDS:
        if seed == 42:
            net_jf = load_v44(WEIGHTS_PATH)
            net_jf.eval()
        else:
            payload, _ = fit_single(48, 64, 32, train_jf, val_jf, epochs=epochs, seed=seed)
            net_jf = VACfCV43Net(48, 64, 32)
            net_jf.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in payload["weights"].items()})
            net_jf.eval()
        with torch.no_grad():
            jf_pt.append(_per_traj_va_mae(net_jf.forward_batch(test_jf), test_jf[7], test_jf[5], n_test))
    print("[tune] JF 3-seed reference ready", flush=True)

    specs: List[Tuple[str, Callable[[], nn.Module], bool, Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = [
        ("cfc_tuned", lambda: ComparatorNetV44("cfc", 48, 64, 32), True, train_jf, val_jf, test_jf),
        ("gru64_tuned", lambda: ComparatorNetV44("gru", 64, 64, 32), True, train_jf, val_jf, test_jf),
        ("va_cfc_single_tuned", lambda: VACfCV43Net(48, 64, 32), False, train_ss, val_ss, test_ss),
    ]

    results: Dict[str, Any] = {}
    for name, make_net, is_jf, b_tr, b_va, b_te in specs:
        n_params = sum(p.numel() for p in make_net().parameters())
        grid_rows: List[Dict[str, Any]] = []
        best_hp = GRID[0]
        best_val_comb = float("inf")
        best_seed17_net: nn.Module | None = None
        best_seed17_ep = 0

        for lr, wd in GRID:
            t0 = time.time()
            torch.manual_seed(SEEDS[0])
            net = make_net()
            net, ep = _train_with_hp(net, b_tr, b_va, epochs=epochs, lr=lr, weight_decay=wd)
            val_m = eval_split_metrics(net, b_va)  # type: ignore[arg-type]
            el = round(time.time() - t0, 1)
            grid_rows.append({"lr": lr, "weight_decay": wd, "seed": SEEDS[0], "selected_epoch": ep, "val": val_m, "elapsed_s": el})
            print(f"  [grid] {name:20s} lr={lr:.4f} wd={wd:.4f} val_mae={val_m['va_mae']:.4f} val_comb={val_m['combined']:.4f} ({el}s)", flush=True)
            if val_m["combined"] < best_val_comb:
                best_val_comb = val_m["combined"]
                best_hp = (lr, wd)
                best_seed17_net = net
                best_seed17_ep = ep

        best_lr, best_wd = best_hp
        print(f"  [pick] {name:20s} best_hp=(lr={best_lr}, wd={best_wd}, val_comb={best_val_comb:.4f})", flush=True)

        seed_rows: List[Dict[str, Any]] = []
        per_traj: List[List[float]] = []
        for idx_s, seed in enumerate(SEEDS):
            t0 = time.time()
            if idx_s == 0 and best_seed17_net is not None:
                net = best_seed17_net
                ep = best_seed17_ep
            else:
                torch.manual_seed(seed)
                net = make_net()
                net, ep = _train_with_hp(net, b_tr, b_va, epochs=epochs, lr=best_lr, weight_decay=best_wd)
            val_m = eval_split_metrics(net, b_va)  # type: ignore[arg-type]
            test_m = eval_split_metrics(net, b_te)  # type: ignore[arg-type]
            with torch.no_grad():
                per_traj.append(_per_traj_va_mae(net.forward_batch(b_te), b_te[7], b_te[5], n_test))  # type: ignore[operator]
            g5, d5 = _eval_6_behavioral_gates(lambda n=net, jf=is_jf: TorchRuntimeEngine(n, jump_flow=jf))
            g_acc = test_m["va_mae"] < 0.10 and test_m["expr_acc"] >= 0.90 and test_m["refl_acc"] >= 0.90 and abs(test_m["va_mae"] - val_m["va_mae"]) < 0.04
            gates6 = {"test_accuracy": g_acc, **g5}
            el = round(time.time() - t0, 1)
            seed_rows.append({"seed": seed, "selected_epoch": ep, "elapsed_s": el, "val": val_m, "test": test_m, "gates6": gates6, "all_6gates_passed": all(gates6.values()), "gate_details": d5})
            print(
                f"  [eval] {name:20s} seed={seed:2d} test_mae={test_m['va_mae']:.4f} e={test_m['expr_acc']:.4f} "
                f"gates6={sum(gates6.values())}/6 drop={d5['long_horizon_and_rapid_jump']['rapid30s_drop']} ({el}s)",
                flush=True,
            )

        drops = [r["gate_details"]["long_horizon_and_rapid_jump"]["rapid30s_drop"] for r in seed_rows]
        results[name] = {
            "total_params": n_params,
            "selected_lr": best_lr,
            "selected_weight_decay": best_wd,
            "grid_val_results": grid_rows,
            "mean_test_va_mae": round(statistics.mean(r["test"]["va_mae"] for r in seed_rows), 4),
            "std_test_va_mae": round(statistics.pstdev(r["test"]["va_mae"] for r in seed_rows), 4),
            "mean_test_expr_acc": round(statistics.mean(r["test"]["expr_acc"] for r in seed_rows), 4),
            "mean_test_refl_acc": round(statistics.mean(r["test"]["refl_acc"] for r in seed_rows), 4),
            "mean_test_combined": round(statistics.mean(r["test"]["combined"] for r in seed_rows), 4),
            "std_test_combined": round(statistics.pstdev(r["test"]["combined"] for r in seed_rows), 4),
            "seeds_6gates_passed": sum(1 for r in seed_rows if r["all_6gates_passed"]),
            "mean_30s_drop": [round(statistics.mean(x[0] for x in drops), 3), round(statistics.mean(x[1] for x in drops), 3)],
            "paired_bootstrap_vs_jf": _paired_bootstrap(jf_pt, per_traj),
            "runs": seed_rows,
        }

    out = {"grid": [{"lr": lr, "weight_decay": wd} for lr, wd in GRID], "tuned_comparators": results, "total_elapsed_s": round(time.time() - t_all, 1)}
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    print(f"[tune] wrote {OUT_PATH} in {out['total_elapsed_s']}s", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=380)
    args = parser.parse_args()
    run_tuning(epochs=args.epochs)
