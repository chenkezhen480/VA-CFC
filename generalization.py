"""Leave-one-scenario-out evaluation using the unchanged matched training recipe."""
import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from evaluate import score
from learned import ROOT, MODELS, SEEDS, FIELDS, fit_one, pack

EPOCHS = 200


def run_fold(task):
    scenario, corpus = task
    train = [t for t in corpus if t["scenario_type"] != scenario and t["split_hint"] == "train"]
    val = [t for t in corpus if t["scenario_type"] != scenario and t["split_hint"] == "val"]
    test = [t for t in corpus if t["scenario_type"] == scenario and t["split_hint"] == "test"]
    batches = {"train": pack(train)[0], "val": pack(val)[0]}
    test_batch, keys = pack(test)
    rows, runs = [], []
    for kind in MODELS:
        for seed in SEEDS:
            model, run = fit_one(kind, seed, batches, EPOCHS)
            with torch.no_grad():
                values = model(test_batch).tolist()
            rows.extend(dict(zip(FIELDS, (kind, seed, tid, ts, *p))) for (tid, ts), p in zip(keys, values))
            runs.append(run)
    return rows, {"scenario": scenario, "trainTrajectories": len(train),
                  "validationTrajectories": len(val), "testTrajectories": len(test),
                  "testProbes": len(keys), "runs": runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    corpus = [json.loads(line) for line in (ROOT / "data/trajectories.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scenarios = sorted({t["scenario_type"] for t in corpus})
    targets = {(t["traj_id"], ts): v for t in corpus if t["split_hint"] == "test" for ts, v in t["targets"].items()}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_fold, [(s, corpus) for s in scenarios]))
    rows = [row for fold_rows, _ in results for row in fold_rows]
    scores = []
    for kind in MODELS:
        for seed in SEEDS:
            predictions = {(r["traj_id"], r["ts"]): [r[c] for c in FIELDS[4:]]
                           for r in rows if r["model"] == kind and r["seed"] == seed}
            assert predictions.keys() == targets.keys()
            scores.append({"model": kind, "seed": seed, **score(predictions, targets)})
    averages = {kind: {key: statistics.mean(s[key] for s in scores if s["model"] == kind)
                       for key in scores[0] if key not in ("model", "seed")}
                for kind in MODELS}
    summary = {"epochs": EPOCHS, "workers": args.workers, "threadsPerWorker": 1,
               "seconds": time.perf_counter() - start, "testProbes": len(targets),
               "folds": [info for _, info in results], "scores": scores, "meanScores": averages}
    out = ROOT / "results"
    with (out / "generalization_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "generalization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("va_mae", "followup_f1", "recall_f1")} for k, v in averages.items()}, indent=2))


if __name__ == "__main__":
    main()
