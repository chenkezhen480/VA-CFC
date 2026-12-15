"""Runtime and evaluation invariants for the supplied corpus."""
import copy
import json
import unittest
from pathlib import Path

from evaluate import EXPECTED, HEADER, corpus_audit, load_predictions
from reference.dsh_semantic_va_cfc_pure import PurePythonVACfCEngineV3

ROOT = Path(__file__).resolve().parents[1]
CORPUS = [json.loads(s) for s in (ROOT / "data/trajectories.jsonl").read_text(encoding="utf8").splitlines()]
TEST = [t for t in CORPUS if t["split_hint"] == "test"]


class RuntimeTests(unittest.TestCase):
    def engine(self):
        return PurePythonVACfCEngineV3(ROOT / "data/factory.json")

    def test_corpus(self):
        audit = corpus_audit(CORPUS)
        self.assertEqual(audit["split_counts"], {"train": 154, "val": 33, "test": 39})
        self.assertEqual(sum(len(t["targets"]) for t in TEST), 118)

    def test_probe_read_only_and_restart(self):
        engine = self.engine()
        hook = {"ts": "2026-11-19T15:00:00+08:00", "type": "self_emotional_hook"}
        engine.on_event(hook)
        state = copy.deepcopy(engine.dump_state())
        at = "2026-11-19T15:06:35+08:00"
        expected = engine.probe(at)
        engine.probe("2026-11-19T15:02:00+08:00")
        self.assertEqual(state, engine.dump_state())
        self.assertEqual(expected, engine.probe(at))
        restored = self.engine()
        restored.load_state(state)
        self.assertEqual(expected, restored.probe(at))
        event = {"ts": at, "type": "self_followup_sent", "expectsReply": False}
        engine.on_event(event)
        restored.on_event(event)
        self.assertEqual(engine.dump_state(), restored.dump_state())

    def test_future_events_do_not_change_earlier_predictions(self):
        import torch
        from learned import Network, pack
        torch.manual_seed(42)
        model = Network("va_cfc").eval()
        for trajectory in TEST:
            i = next(i for i, e in enumerate(trajectory["events"]) if e["type"] == "probe")
            prefix = dict(trajectory, events=trajectory["events"][:i + 1], followup_order=[])
            full_batch, _ = pack([trajectory])
            prefix_batch, _ = pack([prefix])
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(full_batch)[0], model(prefix_batch)[0], atol=1e-6))

    def test_predictions_complete(self):
        targets = {(t["traj_id"], ts): v for t in TEST for ts, v in t["targets"].items()}
        paths = [ROOT / "results" / (name + "_predictions.csv")
                 for name in ("factory", "ablation", "learned", "baseline")]
        self.assertEqual(set(load_predictions(paths, targets)), EXPECTED)

    def test_baseline_prefix_causality(self):
        from baselines import samples
        for trajectory in TEST:
            for i, event in enumerate(trajectory["events"]):
                if event["type"] != "probe":
                    continue
                prefix = dict(trajectory, events=trajectory["events"][:i + 1])
                full_samples = list(samples([trajectory], [60]))
                prefix_samples = list(samples([prefix], [60]))
                self.assertEqual(full_samples[len(prefix_samples) - 1], prefix_samples[-1])


if __name__ == "__main__":
    unittest.main()
