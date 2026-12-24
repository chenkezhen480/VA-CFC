"""Acceptance gate tests enforcing every requirement in Spec §3.3."""
import json
import unittest
from pathlib import Path

from v4_2.evaluate import WEIGHTS_PATH, METRICS_PATH, closed_loop_48h

HERE = Path(__file__).resolve().parent


class V42AcceptanceGatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WEIGHTS_PATH.exists() or not METRICS_PATH.exists():
            raise FileNotFoundError("Missing trained v4.2 weights or metrics.json")
        cls.metrics = json.loads(METRICS_PATH.read_text(encoding="utf8"))

    def test_gate1_legacy_v4_va_mae(self):
        self.assertLessEqual(self.metrics["legacy_v4"]["va_mae"], 0.030)

    def test_gate2_long_neutral_calm_and_zero_unexpected_actions(self):
        neu = self.metrics["long_dialogue"]["neutral"]
        self.assertGreaterEqual(neu["calm_rate"], 0.98)
        self.assertEqual(neu["unexpected_actions"], 0)

    def test_gate3_long_active_va_mae(self):
        self.assertLessEqual(self.metrics["long_dialogue"]["active_va_mae"], 0.035)

    def test_gate4_post_reflection_cooldown_zero_fpr(self):
        self.assertEqual(self.metrics["cooldown_fpr"], 0.0)

    def test_gate5_same_va_contrast_pair_accuracy(self):
        self.assertGreaterEqual(self.metrics["contrast_pairs"]["accuracy"], 0.95)

    def test_gate6_four_tier_expectation_monotonicity(self):
        self.assertGreaterEqual(self.metrics["four_tier_monotonicity"]["rate"], 0.95)

    def test_gate7_48h_closed_loop_natural_backoff(self):
        # Even if LLM keeps sending expect_reply=0.65 on every proactive followup,
        # real-human learned dynamics must self-dampen to 1-3 total proactive messages (zero spam) and enter reflection.
        sim = closed_loop_48h(WEIGHTS_PATH, followup_expect=0.65)
        total_outreach = sim["followup"] + sim["expression"]
        self.assertGreaterEqual(sim["followup"], 1, f"48h sim: {sim}")
        self.assertLessEqual(total_outreach, 3, f"48h sim: {sim}")
        self.assertGreaterEqual(sim["reflection"], 1, f"48h sim: {sim}")

    def test_gate8_partner_busy_free_agency(self):
        busy = self.metrics["partner_busy_free_agency"]
        self.assertEqual(busy["short_term_false_followups"], 0)
        self.assertGreaterEqual(busy["late_reflection_rate"], 0.90)


if __name__ == "__main__":
    unittest.main()
