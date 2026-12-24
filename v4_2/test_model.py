import json
import tempfile
import unittest
from pathlib import Path

import torch

from v4_2.model import VACfCV42Net, export_weights_v42, load_from_v41, pack_v42
from v4_2.state import EXPECT_FOLLOWUP_THRESHOLD, PurePythonVACfCEngineV42

V41_WEIGHTS = Path(__file__).resolve().parents[1] / "v4_1" / "weights" / "va_cfc_v4_weights.json"


class V42ModelTests(unittest.TestCase):
    def test_warm_start_preserves_v41_tensors_and_adds_225_params(self):
        net = load_from_v41(V41_WEIGHTS)
        total = sum(p.numel() for p in net.parameters())
        expect_params = sum(p.numel() for p in net.expect_head.parameters())
        self.assertEqual(expect_params, 225)
        self.assertEqual(total, 5444 + 225)

    def test_pytorch_and_pure_python_parity_under_1e5(self):
        torch.manual_seed(7)
        net = load_from_v41(V41_WEIGHTS).eval()
        traj = {
            "traj_id": "parity-1",
            "sleep_window_local": ["00:00", "07:00"],
            "events": [
                {"ts": "2026-12-24T12:00:00+08:00", "type": "partner_reply", "pulse_v": 0.35, "pulse_a": 0.20, "expect_reply": 0.65},
                {"ts": "2026-12-24T12:25:00+08:00", "type": "probe"},
                {"ts": "2026-12-24T12:25:00+08:00", "type": "self_followup_sent", "pulse_v": -0.05, "pulse_a": -0.15, "expect_reply": 0.30},
                {"ts": "2026-12-24T13:30:00+08:00", "type": "probe"},
                {"ts": "2026-12-24T14:00:00+08:00", "type": "partner_declared_busy", "pulse_v": -0.03, "pulse_a": -0.25},
                {"ts": "2026-12-24T16:30:00+08:00", "type": "probe"},
            ],
            "targets": {
                "2026-12-24T12:25:00+08:00": [0, 0, 0, 0, 0],
                "2026-12-24T13:30:00+08:00": [0, 0, 0, 0, 0],
                "2026-12-24T16:30:00+08:00": [0, 0, 0, 0, 0],
            },
        }
        batch, _ = pack_v42([traj])
        with torch.no_grad():
            pt_out = net.forward_batch(batch).tolist()
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "w.json"
            wp.write_text(json.dumps(export_weights_v42(net)), encoding="utf8")
            eng = PurePythonVACfCEngineV42(wp)
            py_out = []
            for ev in traj["events"]:
                if ev["type"] == "probe":
                    py_out.append(list(eng.probe_raw(ev["ts"])))
                    p = eng.probe(ev["ts"])
                    self.assertNotEqual(p["blocked_by"], "partner_busy")
                    self.assertIn("reply_expectation", p)
                else:
                    eng.on_event(ev)
        max_err = max(abs(a - b) for r1, r2 in zip(pt_out, py_out) for a, b in zip(r1, r2))
        self.assertLess(max_err, 1e-5)

    def test_select_action_has_no_partner_busy_or_waiting_gate(self):
        net = load_from_v41(V41_WEIGHTS).eval()
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "w.json"
            wp.write_text(json.dumps(export_weights_v42(net)), encoding="utf8")
            eng = PurePythonVACfCEngineV42(wp)
            eng.on_event({"ts": "2026-12-24T14:00:00+08:00", "type": "partner_declared_busy", "pulse_v": 0.0, "pulse_a": -0.2})
            p = eng.probe("2026-12-24T14:30:00+08:00")
            self.assertIsNone(p["blocked_by"])
            high_expr_high_exp = eng._select_action(0.1, 0.2, 0.8, 0.1, EXPECT_FOLLOWUP_THRESHOLD + 0.1, "2026-12-24T15:00:00+08:00")
            self.assertEqual(high_expr_high_exp["action"], "followup")
            high_expr_low_exp = eng._select_action(0.1, 0.2, 0.8, 0.1, EXPECT_FOLLOWUP_THRESHOLD - 0.1, "2026-12-24T15:00:00+08:00")
            self.assertEqual(high_expr_low_exp["action"], "expression")
            self.assertIsNone(high_expr_low_exp["clue_id"])
            # Stale reflection_ts must NOT leak when falling through to free expression
            eng.on_event({"ts": "2026-12-24T14:30:00+08:00", "type": "reflected", "pulse_v": 0.3, "pulse_a": 0.2, "clue_id": "m1", "clue_urgency": 0.7})
            free_after_expressed = eng._select_action(
                0.1, 0.2, 0.8, 0.1, 0.1, "2026-12-24T15:00:00+08:00", expressed="2026-12-24T14:30:00+08:00"
            )
            self.assertEqual(free_after_expressed["action"], "expression")
            self.assertIsNone(free_after_expressed["clue_id"])
            self.assertNotIn("reflection_ts", free_after_expressed)


if __name__ == "__main__":
    unittest.main()
