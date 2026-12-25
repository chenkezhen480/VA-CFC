import statistics
import unittest
from pathlib import Path

import torch

from v4_3.model import VACfCV43Net
from v4_4.dataset import build_v44_trajectories
from v4_4.evaluate import evaluate_weights_v44
from v4_4.model import export_weights_v44, pack_v44
from v4_4.state import JUMP_DT_HOURS, AffectStateV44, VACfCEngineV44

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "va_cfc_v4_4_weights.json"


class TestV44JumpFlow(unittest.TestCase):
    def test_jump_flow_step_encoding_continuity_and_control_events(self):
        st = AffectStateV44()
        # Cold start: only Jump(1.0), no Flow
        s1 = st.apply_real_event_steps(
            {"ts": "2026-12-25T11:00:00+08:00", "type": "partner_reply", "pulse_v": 0.22, "pulse_a": 0.18, "reach_impulse": 0.65}
        )
        self.assertEqual(len(s1), 1)
        self.assertAlmostEqual(s1[0][1], JUMP_DT_HOURS, places=6)
        self.assertEqual(s1[0][0][3], 1.0)

        # 30 seconds later: Flow(30s) + Jump(1.0)
        s2 = st.apply_real_event_steps(
            {"ts": "2026-12-25T11:00:30+08:00", "type": "partner_reply", "pulse_v": -0.45, "pulse_a": 0.40, "reach_impulse": 1.0}
        )
        self.assertEqual(len(s2), 2)
        self.assertAlmostEqual(s2[0][1], 30.0 / 3600.0, places=6)
        self.assertEqual(s2[0][0][:7], [0.0] * 7)
        self.assertAlmostEqual(s2[1][1], JUMP_DT_HOURS, places=6)
        self.assertAlmostEqual(s2[1][0][0], -0.45, places=6)

        # Control-only alarm_started: only Flow, no Jump
        s3 = st.apply_real_event_steps({"ts": "2026-12-25T11:03:30+08:00", "type": "alarm_started"})
        self.assertEqual(len(s3), 1)
        self.assertAlmostEqual(s3[0][1], 3.0 / 60.0, places=6)

    def test_pytorch_pack_v44_matches_pure_python_engine_all_sizes(self):
        for h, b, hd in ((24, 32, 16), (32, 64, 24), (48, 64, 32)):
            torch.manual_seed(11)
            net = VACfCV43Net(hidden_dim=h, backbone_units=b, head_dim=hd)
            net.eval()
            payload = export_weights_v44(net, revision="4.4.0-test")
            self.assertEqual(payload["version"], "va_cfc_v4_4_jump_flow")

            traj = {
                "traj_id": "parity-1",
                "events": [
                    {"ts": "2026-12-25T11:00:00+08:00", "type": "partner_reply", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65},
                    {"ts": "2026-12-25T11:00:30+08:00", "type": "partner_reply", "pulse_v": -0.45, "pulse_a": 0.40, "reach_impulse": 1.0},
                    {"ts": "2026-12-25T11:03:30+08:00", "type": "schedule_reminder", "pulse_v": 0.22, "pulse_a": 0.0, "reach_impulse": 0.0},
                    {"ts": "2026-12-25T11:25:00+08:00", "type": "probe"},
                ],
                "targets": {"2026-12-25T11:25:00+08:00": [0.0, 0.0, 0.0, 0.0]},
            }
            batch, _ = pack_v44([traj])
            with torch.no_grad():
                pt_out = net.forward_batch(batch)[0].tolist()

            eng = VACfCEngineV44(payload)
            for ev in traj["events"]:
                if ev["type"] != "probe":
                    eng.on_event(ev)
            py_out = eng.probe("2026-12-25T11:25:00+08:00")
            self.assertAlmostEqual(py_out["valence"], pt_out[0], delta=1e-4)
            self.assertAlmostEqual(py_out["arousal"], pt_out[1], delta=1e-4)
            self.assertAlmostEqual(py_out["expression_urge"], pt_out[2], delta=1e-4)
            self.assertAlmostEqual(py_out["reflection_urge"], pt_out[3], delta=1e-4)

    def test_v44_new_families_are_valence_balanced(self):
        tr = build_v44_trajectories("train", seed=17)
        for scen in ("long_active_chat_stability", "post_expression_recovery", "multi_cycle_evening"):
            vs = [t[0] for r in tr if r["scenario_type"] == scen for t in r["targets"].values()]
            self.assertGreater(len(vs), 200)
            self.assertLess(abs(statistics.mean(vs)), 0.08, f"{scen} valence mean biased: {statistics.mean(vs):+.3f}")

    def test_exported_v44_weights_pass_all_7_gates(self):
        if not WEIGHTS_PATH.exists():
            self.skipTest(f"Not yet trained: {WEIGHTS_PATH}")
        report = evaluate_weights_v44(WEIGHTS_PATH)
        for gate_name, passed in report["gates"].items():
            self.assertTrue(passed, f"Gate failed: {gate_name} -> {report['gate_details'].get(gate_name)}")
        self.assertTrue(report["all_gates_passed"])

    def test_revoked_or_expressed_reflection_thought_silences_expression(self):
        if not WEIGHTS_PATH.exists():
            self.skipTest(f"Not yet trained: {WEIGHTS_PATH}")
        eng = VACfCEngineV44(WEIGHTS_PATH)
        eng.on_event({"type": "self_emotional_hook", "ts": "2026-12-15T22:00:00+08:00"})
        at = "2026-12-15T23:00:00+08:00"
        eng.on_event({"type": "reflected", "ts": at, "pulse_v": -0.8, "pulse_a": 0.4, "clue_id": "own", "clue_urgency": 0.70})
        self.assertEqual(eng.probe(at)["action"], "expression")
        self.assertEqual(eng.probe(at, expressed=at)["action"], "none")
        self.assertEqual(eng.probe(at, can_read=lambda _: False)["action"], "none")
        self.assertEqual(eng.probe("2026-12-15T23:15:00+08:00", can_read=lambda _: False)["action"], "none")
        eng.thr_expression = 0.95
        self.assertEqual(eng.probe("2026-12-15T23:15:00+08:00")["action"], "none")


if __name__ == "__main__":
    unittest.main()
