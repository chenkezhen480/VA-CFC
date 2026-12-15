"""Common held-out probe evaluation. Targets are [v,a,followup,recall].
Metrics pool probes; uncertainty resamples whole trajectories, averaging seed
losses per trajectory first. Zero division in classification metrics gives 0.
"""
import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from reference.dsh_semantic_va_cfc_pure import PurePythonVACfCEngineV3

DATA = Path("data")
RESULTS = Path("results")
HEADER = ["model", "seed", "traj_id", "ts", "v", "a", "uf", "ur"]
EXPECTED = {(m, "na") for m in ("factory", "zero_h", "fixed", "exponential")} | {
    (m, str(s)) for m in ("va_cfc", "gru", "cfc") for s in (42, 102, 202)
}


def write_predictions(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


def factory_predictions(trajectories):
    outputs = {"factory": [], "zero_h": []}
    for trajectory in trajectories:
        for model, rows in outputs.items():
            engine = PurePythonVACfCEngineV3(DATA / "factory.json", trajectory["sleep_window_local"])
            for event in trajectory["events"]:
                if model == "zero_h":
                    engine.h = [0.0] * engine.hidden_dim
                if event["type"] == "probe":
                    p = engine.probe(event["ts"])
                    rows.append([model, "na", trajectory["traj_id"], event["ts"],
                                 p["valence"], p["arousal"], p["followup_urge"], p["recall_urge"]])
                else:
                    engine.on_event(event)
    write_predictions(RESULTS / "factory_predictions.csv", outputs["factory"])
    write_predictions(RESULTS / "ablation_predictions.csv", outputs["zero_h"])


def load_predictions(paths, targets):
    models = defaultdict(dict)
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != HEADER:
                raise ValueError(f"{path}: invalid header {reader.fieldnames}")
            for row in reader:
                model = row["model"], row["seed"]
                key = row["traj_id"], row["ts"]
                if model not in EXPECTED or key not in targets or key in models[model]:
                    raise ValueError(f"{path}: unexpected or duplicate {model} {key}")
                values = []
                for i, col in enumerate(HEADER[4:]):
                    if model[0] == "fixed" and i < 2 and row[col] == "":
                        values.append(None)
                        continue
                    value = float(row[col])
                    if not math.isfinite(value) or not (-1 <= value <= 1 if i < 2 else 0 <= value <= 1):
                        raise ValueError(f"{path}: invalid {col} {value}")
                    values.append(value)
                models[model][key] = values
    for model, predictions in models.items():
        if predictions.keys() != targets.keys():
            raise ValueError(f"{model}: missing {len(targets.keys() - predictions.keys())} probes")
    return models


def score(predictions, targets):
    n = len(targets)
    result = {}
    for i, name in enumerate(("v", "a")):
        result[name + "_mae"] = (sum(abs(predictions[k][i] - t[i]) for k, t in targets.items()) / n
                                  if all(p[i] is not None for p in predictions.values()) else None)
    result["va_mae"] = ((result["v_mae"] + result["a_mae"]) / 2
                        if result["v_mae"] is not None and result["a_mae"] is not None else None)
    for i, name in ((2, "followup"), (3, "recall")):
        tp = fp = fn = tn = 0
        for k, t in targets.items():
            positive = predictions[k][i] >= 0.45
            actual = t[i] >= 0.45
            tp += positive and actual
            fp += positive and not actual
            fn += not positive and actual
            tn += not positive and not actual
        for label, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn),
                             ("precision", tp / (tp + fp) if tp + fp else 0),
                             ("recall", tp / (tp + fn) if tp + fn else 0),
                             ("f1", 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)):
            result[name + "_" + label] = value
    return result


def bootstrap(models, targets):
    # Equal weight per trajectory, independent of the number of probes.
    keys = defaultdict(list)
    for k in targets:
        keys[k[0]].append(k)
    losses = {}
    for model, predictions in models.items():
        if any(p[0] is None or p[1] is None for p in predictions.values()):
            continue
        losses[model] = {tid: statistics.mean(
            (abs(predictions[k][0] - targets[k][0]) + abs(predictions[k][1] - targets[k][1])) / 2
            for k in ks) for tid, ks in keys.items()}
    def averaged(name):
        entries = [v for (m, _), v in losses.items() if m == name]
        return {tid: statistics.mean(e[tid] for e in entries) for tid in keys} if entries else None
    reference = averaged("va_cfc")
    if reference is None:
        return {}
    rng = random.Random(20261215)
    ids = sorted(keys)
    comparisons = {}
    for name in sorted({m for m, _ in losses} - {"va_cfc"}):
        other = averaged(name)
        diffs = [reference[t] - other[t] for t in ids]
        samples = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
        comparisons[name] = {"difference": statistics.mean(diffs), "ci95": [samples[124], samples[4874]]}
    return comparisons


def corpus_audit(corpus):
    ids = [t["traj_id"] for t in corpus]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate trajectory IDs")
    for t in corpus:
        events = t["events"]
        if any(a["ts"] > b["ts"] for a, b in zip(events, events[1:])):
            raise ValueError(f"Unsorted events: {t['traj_id']}")
        if {e["ts"] for e in events if e["type"] == "probe"} != set(t["targets"]):
            raise ValueError(f"Probe/target mismatch: {t['traj_id']}")
    # This signature deliberately omits timing to measure template overlap.
    def signature(t):
        return tuple((e["type"], e.get("zone"), e.get("pulse_v"), e.get("pulse_a"))
                     for e in t["events"])
    train_signatures = {signature(t) for t in corpus if t["split_hint"] == "train"}
    test = [t for t in corpus if t["split_hint"] == "test"]
    return {"split_counts": dict(Counter(t["split_hint"] for t in corpus)),
            "scenario_counts_by_split": {s: dict(Counter(t["scenario_type"] for t in corpus
                                                        if t["split_hint"] == s))
                                         for s in sorted({t["split_hint"] for t in corpus})},
            "test_sharing_train_event_pulse_zone_signature": sum(signature(t) in train_signatures for t in test),
            "signature_omits_timing": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="Reuse generated factory predictions")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    corpus = [json.loads(line) for line in (DATA / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    test = [t for t in corpus if t["split_hint"] == "test"]
    targets = {(t["traj_id"], ts): value for t in test for ts, value in t["targets"].items()}
    if len(targets) != sum(len(t["targets"]) for t in test):
        raise ValueError("Duplicate target keys")
    if not args.reuse:
        factory_predictions(test)
    paths = [RESULTS / f"{name}_predictions.csv" for name in ("factory", "ablation", "learned", "baseline")]
    models = load_predictions(paths, targets)
    if args.strict and set(models) != EXPECTED:
        raise ValueError(f"Missing models: {EXPECTED - set(models)}")
    metrics = [{"model": m, "seed": s, **score(p, targets)} for (m, s), p in sorted(models.items())]
    with (RESULTS / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    aggregate = {}
    for name in sorted({m for m, _ in models}):
        rows = [r for r in metrics if r["model"] == name]
        aggregate[name] = {k: {"mean": statistics.mean(vals), "std": statistics.pstdev(vals)}
                           if (vals := [r[k] for r in rows if r[k] is not None]) else None
                           for k in rows[0] if k not in ("model", "seed")}
    summary = {"test_trajectories": len(test), "test_probes": len(targets),
               "corpus_audit": corpus_audit(corpus),
               "threshold": 0.45, "aggregation": "population std across seeds",
               "bootstrap": "va_cfc minus comparator, equal trajectory weighting, 5000 paired resamples, seed 20261215",
               "metrics": metrics, "aggregate": aggregate, "bootstrap_va_mae": bootstrap(models, targets)}
    (RESULTS / "metrics_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Evaluated {len(models)} model/seed pairs on {len(test)} trajectories, {len(targets)} probes")


if __name__ == "__main__":
    main()
