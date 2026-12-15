"""Verify held-out results, timing diagnostics and saved learned checkpoints."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from evaluate import HEADER, score

ROOT = Path(__file__).resolve().parents[1]
CORPUS = [json.loads(s) for s in (ROOT / "data/trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
TEST = [t for t in CORPUS if t["split_hint"] == "test"]
TARGETS = {(t["traj_id"], ts): v for t in TEST for ts, v in t["targets"].items()}
MODELS = ("va_cfc", "gru", "cfc")
SEEDS = (42, 102, 202)


class GeneralizationTests(unittest.TestCase):
    def test_held_out_results(self):
        report = json.loads((ROOT / "results/generalization_summary.json").read_text(encoding="utf-8"))
        folds = report["folds"]
        scenarios = {t["scenario_type"] for t in CORPUS}
        self.assertEqual(len(folds), len(scenarios))
        self.assertEqual({f["scenario"] for f in folds}, scenarios)
        for fold in folds:
            name = fold["scenario"]
            for field, split in (("trainTrajectories", "train"), ("validationTrajectories", "val")):
                self.assertEqual(fold[field], sum(t["scenario_type"] != name and t["split_hint"] == split for t in CORPUS))
            held = [t for t in TEST if t["scenario_type"] == name]
            self.assertEqual(fold["testTrajectories"], len(held))
            self.assertEqual(fold["testProbes"], sum(len(t["targets"]) for t in held))
            self.assertEqual({(r["model"], r["seed"]) for r in fold["runs"]},
                             {(m, s) for m in MODELS for s in SEEDS})
            self.assertEqual(len(fold["runs"]), 9)
            self.assertTrue(all(1 <= r["selectedEpoch"] <= report["epochs"] for r in fold["runs"]))
        predictions = {(m, s): {} for m in MODELS for s in SEEDS}
        with (ROOT / "results/generalization_predictions.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, HEADER)
            for row in reader:
                group = predictions[row["model"], int(row["seed"])]
                key = row["traj_id"], row["ts"]
                self.assertNotIn(key, group)
                group[key] = [float(row[k]) for k in HEADER[4:]]
        scores = {(r["model"], r["seed"]): r for r in report["scores"]}
        self.assertEqual(set(scores), set(predictions))
        for group, values in predictions.items():
            self.assertEqual(values.keys(), TARGETS.keys())
            for metric, value in score(values, TARGETS).items():
                self.assertAlmostEqual(value, scores[group][metric], places=12)
        for model in MODELS:
            for metric, value in report["meanScores"][model].items():
                self.assertAlmostEqual(value, sum(scores[model, s][metric] for s in SEEDS) / len(SEEDS), places=12)

    def test_timing_observations(self):
        runs = json.loads((ROOT / "results/timing.json").read_text(encoding="utf-8"))["runs"]
        by_mode = {mode: {r["start"]: r for r in runs if r["mode"] == mode}
                   for mode in ("original", "closed", "no_feedback")}
        self.assertEqual(len(runs), 39)
        self.assertTrue(all(len(r) == 13 for r in by_mode.values()))
        self.assertEqual(by_mode["original"].keys(), by_mode["closed"].keys())
        for start, original in by_mode["original"].items():
            closed = by_mode["closed"][start]
            self.assertEqual(original["first_latency_seconds"], closed["first_latency_seconds"])
            self.assertGreaterEqual(original["count_3h"], closed["count_3h"])
            if closed["first_latency_seconds"] is not None:
                self.assertEqual(closed["count_3h"], 1)
        at_three = next(s for s in by_mode["original"] if "T15:00:" in s)
        self.assertEqual(by_mode["original"][at_three]["first_latency_seconds"], 395)
        self.assertEqual(by_mode["original"][at_three]["count_3h"], 4)
        self.assertEqual(by_mode["closed"][at_three]["count_3h"], 1)

    def test_checkpoints_reproduce_main_predictions(self):
        from learned import predict
        with (ROOT / "results/learned_predictions.csv").open(encoding="utf-8", newline="") as f:
            saved = {(r["model"], int(r["seed"]), r["traj_id"], r["ts"]):
                     [float(r[k]) for k in HEADER[4:]] for r in csv.DictReader(f)}
        self.assertEqual(len(saved), len(TARGETS) * 9)
        for model in MODELS:
            for seed in SEEDS:
                rows = predict(model, seed, TEST)
                self.assertEqual({(r["traj_id"], r["ts"]) for r in rows}, TARGETS.keys())
                for row in rows:
                    expected = saved[model, seed, row["traj_id"], row["ts"]]
                    for col, value in zip(HEADER[4:], expected):
                        self.assertAlmostEqual(row[col], value, places=6)


if __name__ == "__main__":
    unittest.main()
