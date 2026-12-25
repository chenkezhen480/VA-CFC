import unittest
from pathlib import Path

from v4_3.evaluate import evaluate_weights_v43

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "va_cfc_v4_3_weights.json"


class TestV43Gates(unittest.TestCase):
    def test_exported_v43_weights_pass_all_6_behavioral_and_safety_gates(self):
        self.assertTrue(WEIGHTS_PATH.exists(), f"Missing trained weights: {WEIGHTS_PATH}")
        report = evaluate_weights_v43(WEIGHTS_PATH)
        for gate_name, passed in report["gates"].items():
            self.assertTrue(passed, f"Gate failed: {gate_name} -> {report['gate_details'].get(gate_name)}")
        self.assertTrue(report["all_gates_passed"])
        self.assertLess(report["test_metrics"]["va_mae"], 0.12)
        self.assertGreaterEqual(report["test_metrics"]["expr_acc"], 0.90)
        self.assertGreaterEqual(report["test_metrics"]["refl_acc"], 0.90)


if __name__ == "__main__":
    unittest.main()
