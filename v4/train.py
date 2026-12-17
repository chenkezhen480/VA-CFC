"""3-seed training for VA-CfC v4 and matched baselines (GRU, standard CfC), plus weight export."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from v4.dataset import V4_DATA
from v4.model import V4Network, export_weights_dict, loss_v4, pack_v4
from v4.state import PurePythonVACfCEngineV4

ROOT = Path(__file__).resolve().parents[1]
OUT_RESULTS = ROOT / "v4" / "results"
OUT_WEIGHTS = ROOT / "v4" / "data" / "va_cfc_v4.json"
MODELS = ("va_cfc", "gru", "cfc")
SEEDS = (42, 102, 202)
FIELDS = ("model", "seed", "traj_id", "ts", "v", "a", "u_expr", "u_refl")

torch.set_num_threads(1)


def fit_one(kind: str, seed: int, batches: Dict[str, tuple], epochs: int) -> Tuple[V4Network, dict]:
    random.seed(seed)
    torch.manual_seed(seed)
    model = V4Network(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0004)
    best = float("inf")
    best_epoch = 0
    best_train = float("inf")
    best_state = None
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = loss_v4(model(batches["train"]), batches["train"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = loss_v4(model(batches["val"]), batches["val"]).item()
        if val < best:
            best = val
            best_epoch = epoch
            best_train = loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    elapsed = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "model": kind,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "selectedEpoch": best_epoch,
        "validationLoss": best,
        "trainingLossBeforeSelectedStep": best_train,
        "seconds": round(elapsed, 3),
    }


def verify_and_dump_factory(weights: dict, test_trajs: List[dict]) -> float:
    batch, rows = pack_v4(test_trajs)
    net = V4Network("va_cfc")
    net.load_state_dict({k: torch.tensor(v) for k, v in weights["weights"].items()})
    net.eval()
    with torch.no_grad():
        pt_vals = net(batch).tolist()
        zero_vals = net(batch, force_zero_h=True).tolist()

    py_rows = []
    max_err = 0.0
    idx = 0
    for tr in test_trajs:
        eng = PurePythonVACfCEngineV4(weights, tr.get("sleep_window_local"))
        for ev in tr["events"]:
            if ev["type"] == "probe":
                feat, dt_h, _ = eng.state.peek_probe(
                    ev["ts"],
                    clue_expires_ts=ev.get("clue_expires_ts"),
                    alarm_running=bool(ev.get("alarm_running", False)),
                    expressed=ev.get("expressed"),
                    waiting=ev.get("waiting"),
                )
                rv, ra, rue, rur, _ = eng.step_net(feat, eng.h, dt_h)
                err = max(abs(a - b) for a, b in zip(pt_vals[idx], [rv, ra, rue, rur]))
                if err > max_err:
                    max_err = err
                p = eng.probe(
                    ev["ts"],
                    clue_expires_ts=ev.get("clue_expires_ts"),
                    alarm_running=bool(ev.get("alarm_running", False)),
                    expressed=ev.get("expressed"),
                    waiting=ev.get("waiting"),
                )
                py_rows.append({
                    "traj_id": tr["traj_id"],
                    "ts": ev["ts"],
                    "v": p["valence"],
                    "a": p["arousal"],
                    "u_expr": p["expression_urge"],
                    "u_refl": p["reflection_urge"],
                    "action": p["action"],
                    "blocked_by": p["blocked_by"] or "",
                    "clue_id": p["clue_id"] or "",
                })
                idx += 1
            else:
                eng.on_event(ev)

    assert max_err < 1e-5, f"PyTorch vs pure-Python parity error too large: {max_err}"
    with (OUT_RESULTS / "factory_v4_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["traj_id", "ts", "v", "a", "u_expr", "u_refl", "action", "blocked_by", "clue_id"])
        w.writeheader()
        w.writerows(py_rows)
    with (OUT_RESULTS / "ablation_v4_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for (tid, ts), vals in zip(rows, zero_vals):
            w.writerow(dict(zip(FIELDS, ("zero_h", "na", tid, ts, *vals))))
    return max_err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=260)
    args = parser.parse_args()

    data = [json.loads(s) for s in V4_DATA.read_text(encoding="utf-8").splitlines() if s.strip()]
    splits = {k: [tr for tr in data if tr["split_hint"] == k] for k in ("train", "val", "test")}
    batches = {k: pack_v4(v)[0] for k, v in splits.items()}
    _, test_rows = pack_v4(splits["test"])

    (OUT_RESULTS / "checkpoints").mkdir(parents=True, exist_ok=True)
    OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    info = {
        "epochs": args.epochs,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "splitCounts": {k: len(v) for k, v in splits.items()},
        "runs": [],
    }
    all_preds = []
    best_va_cfc = None
    best_va_val = float("inf")

    for kind in MODELS:
        for seed in SEEDS:
            model, run = fit_one(kind, seed, batches, args.epochs)
            torch.save(model.state_dict(), OUT_RESULTS / "checkpoints" / f"{kind}_{seed}.pt")
            with torch.no_grad():
                vals = model(batches["test"]).tolist()
            all_preds.extend(dict(zip(FIELDS, (kind, seed, tid, ts, *p))) for (tid, ts), p in zip(test_rows, vals))
            info["runs"].append(run)
            print(run, flush=True)
            if kind == "va_cfc" and run["validationLoss"] < best_va_val:
                best_va_val = run["validationLoss"]
                best_va_cfc = model

    assert best_va_cfc is not None
    weights = export_weights_dict(best_va_cfc)
    OUT_WEIGHTS.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    max_err = verify_and_dump_factory(weights, splits["test"])
    info["bestFactoryValLoss"] = best_va_val
    info["pytorchVsPurePythonMaxError"] = max_err
    print(f"Exported {OUT_WEIGHTS} ({weights['num_params']} params), parity max_err={max_err:.2e}", flush=True)

    (OUT_RESULTS / "training.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    with (OUT_RESULTS / "learned_v4_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_preds)


if __name__ == "__main__":
    main()
