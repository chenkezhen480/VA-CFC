import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v4.dataset import build_v4_dataset, audit_v4_corpus


class V4DatasetTests(unittest.TestCase):
    def test_v4_dataset_covers_all_18_arcs_with_clean_splits_and_zero_leakage(self):
        trajs = build_v4_dataset(seed=20261217)
        audit = audit_v4_corpus(trajs)
        scenarios = set(audit["scenario_counts_by_split"].keys())
        for required in (
            "arc1_anxious_followup_to_fade",
            "arc10_clue_mood_matching",
            "arc13_spontaneous_reflection_calm",
            "arc14_reflection_to_expression",
            "arc15_reflection_low_energy_silent",
            "arc16_hook_and_reflection_coexist",
            "arc17_cooldown_and_interrupt_suppress",
            "arc18_reflection_delayed_expression",
        ):
            self.assertIn(required, scenarios)
            counts = audit["scenario_counts_by_split"][required]
            self.assertGreaterEqual(counts.get("train", 0), 6)
            self.assertGreaterEqual(counts.get("val", 0), 1)
            self.assertGreaterEqual(counts.get("test", 0), 1)
        self.assertEqual(audit["new_arc_test_signature_overlap"], 0)
        # Zero-clue spontaneous reflection positives exist in test split
        spont = [t for t in trajs if t["scenario_type"] == "arc13_spontaneous_reflection_calm" and t["split_hint"] == "test"]
        self.assertTrue(
            any(
                any(v[3] is not None and not math.isnan(v[3]) and v[3] >= 0.5 and v[2] < 0.5 for v in t["targets"].values())
                for t in spont
            )
        )
        # Low-energy silent reflection keeps expression target < 0.5
        low_e = [t for t in trajs if t["scenario_type"] == "arc15_reflection_low_energy_silent" and t["split_hint"] == "test"]
        self.assertTrue(all(all(v[2] < 0.5 for v in t["targets"].values()) for t in low_e))
