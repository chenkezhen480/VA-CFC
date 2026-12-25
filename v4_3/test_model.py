import unittest

import torch

from v4_3.model import VACfCV43Net, export_weights_v43
from v4_3.state import AffectStateV43, VACfCEngineV43


class TestV43Model(unittest.TestCase):
    def test_feature_encoding_distinguishes_solo_alarm_group_and_minute_dt(self):
        st = AffectStateV43()
        f1, dt1 = st.apply_real_event(
            {
                "ts": "2026-12-25T11:06:00+08:00",
                "type": "partner_reply",
                "pulse_v": 0.22,
                "pulse_a": 0.18,
                "reach_impulse": 0.65,
            }
        )
        self.assertAlmostEqual(f1[2], 0.65, places=5)
        self.assertEqual(f1[3], 1.0)
        self.assertEqual(f1[6], 0.0)
        self.assertAlmostEqual(dt1, 0.25, places=5)

        f2, dt2 = st.apply_real_event(
            {
                "ts": "2026-12-25T11:09:00+08:00",
                "type": "schedule_reminder",
                "pulse_v": 0.22,
                "pulse_a": 0.0,
                "reach_impulse": 0.0,
            }
        )
        self.assertEqual(f2[3], 0.0)
        self.assertEqual(f2[6], 1.0)
        self.assertAlmostEqual(dt2, 3.0 / 60.0, places=6)

        # group_chat forces reach_impulse = 0.0 even if caller passes non-zero
        f3, dt3 = st.apply_real_event(
            {
                "ts": "2026-12-25T11:15:00+08:00",
                "type": "group_chat",
                "pulse_v": -0.22,
                "pulse_a": 0.18,
                "reach_impulse": 0.65,
            }
        )
        self.assertEqual(f3[2], 0.0)
        self.assertEqual(f3[3], 0.0)
        self.assertEqual(f3[6], 1.0)
        self.assertAlmostEqual(dt3, 6.0 / 60.0, places=6)

    def test_pytorch_and_pure_python_parity_all_sizes(self):
        for h, b, hd in ((24, 32, 16), (32, 64, 24), (48, 64, 32)):
            torch.manual_seed(7)
            net = VACfCV43Net(hidden_dim=h, backbone_units=b, head_dim=hd)
            net.eval()
            payload = export_weights_v43(net, revision="4.3.0-test")
            self.assertNotIn("expect_head.0.weight", payload["weights"])
            self.assertEqual(payload["hidden_dim"], h)
            self.assertEqual(payload["backbone_units"], b)
            self.assertEqual(payload["head_dim"], hd)
            self.assertEqual(payload["urge_in_dim"], h + 5)

            eng = VACfCEngineV43(payload)
            events = [
                {
                    "ts": "2026-12-25T11:06:00+08:00",
                    "type": "partner_reply",
                    "pulse_v": 0.22,
                    "pulse_a": 0.18,
                    "reach_impulse": 0.65,
                },
                {
                    "ts": "2026-12-25T11:09:00+08:00",
                    "type": "schedule_reminder",
                    "pulse_v": 0.22,
                    "pulse_a": 0.0,
                    "reach_impulse": 0.0,
                },
                {
                    "ts": "2026-12-25T11:15:00+08:00",
                    "type": "group_chat",
                    "pulse_v": -0.10,
                    "pulse_a": 0.12,
                    "reach_impulse": 0.0,
                },
            ]
            st = AffectStateV43()
            hx = torch.zeros(1, h)
            for ev in events:
                eng.on_event(ev)
                feat, dt = st.apply_real_event(ev)
                with torch.no_grad():
                    hx = net.cell(torch.tensor([feat]), hx, torch.tensor([[dt]]))

            probe_ts = "2026-12-25T11:30:00+08:00"
            p_py = eng.probe(probe_ts)
            pfeat, pdt, _ = st.peek_probe(probe_ts)
            with torch.no_grad():
                h_p = net.cell(torch.tensor([pfeat]), hx, torch.tensor([[pdt]]))
                out = net.read(h_p, torch.tensor([pfeat]))[0].tolist()

            self.assertAlmostEqual(p_py["valence"], out[0], delta=1e-4)
            self.assertAlmostEqual(p_py["arousal"], out[1], delta=1e-4)
            self.assertAlmostEqual(p_py["expression_urge"], out[2], delta=1e-4)
            self.assertAlmostEqual(p_py["reflection_urge"], out[3], delta=1e-4)
            self.assertNotIn("reply_expectation", p_py)
            self.assertIn(p_py["action"], ("none", "expression", "recall", "reflection"))

    def test_solo_high_reach_alarm_clears_stale_revoked_reflection(self):
        st = AffectStateV43()
        st.apply_real_event({"ts": "2026-12-25T10:00:00+08:00", "type": "calm_chat_closed", "pulse_v": 0.1, "pulse_a": -0.05})
        st.apply_real_event({"ts": "2026-12-25T12:00:00+08:00", "type": "reflected", "pulse_v": -0.35, "pulse_a": 0.20, "clue_id": "m1", "clue_urgency": 0.72})
        self.assertIsNotNone(st.thought)
        # Routine alarm (reach=0) preserves active reflection thought
        st.apply_real_event({"ts": "2026-12-25T12:10:00+08:00", "type": "schedule_reminder", "pulse_v": 0.1, "pulse_a": 0.0, "reach_impulse": 0.0})
        self.assertIsNotNone(st.thought)
        # Solo high-reach alarm (reach>=0.60) becomes fresh motivation and clears stale reflection thought
        st.apply_real_event({"ts": "2026-12-25T12:40:00+08:00", "type": "schedule_reminder", "pulse_v": 0.45, "pulse_a": 0.40, "reach_impulse": 0.65})
        self.assertIsNone(st.thought)


if __name__ == "__main__":
    unittest.main()
