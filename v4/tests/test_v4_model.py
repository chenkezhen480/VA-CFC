import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v4.state import AffectStateV4, INPUT_DIM, PurePythonVACfCEngineV4
from v4.model import VACfCV4Net, export_weights_dict, pack_v4


class V4ModelTests(unittest.TestCase):
    def test_feature_vector_has_12_factual_dims_and_zero_event_flags_on_probe(self):
        st = AffectStateV4()
        f1, dt1 = st.apply_real_event(
            {"ts": "2026-12-16T10:00:00+08:00", "type": "self_emotional_hook", "pulse_v": -0.2, "pulse_a": 0.5}
        )
        self.assertEqual(len(f1), INPUT_DIM)
        self.assertEqual(INPUT_DIM, 12)
        self.assertEqual(f1[2], 1.0)
        self.assertEqual(f1[6], 1.0)
        self.assertEqual(dt1, 0.25)
        fp, dtp, meta = st.peek_probe("2026-12-16T10:15:00+08:00")
        self.assertEqual(fp[:6], [0.0] * 6)
        self.assertEqual(fp[6], 1.0)
        self.assertEqual(fp[7], 0.0)
        self.assertAlmostEqual(dtp, 0.25, places=9)
        self.assertTrue(meta["waiting_reply"])

    def test_reflected_sets_event_flag_and_revoked_ref_hides_unexpressed_thought(self):
        st = AffectStateV4()
        st.apply_real_event({"ts": "2026-12-16T10:00:00+08:00", "type": "partner_reply", "pulse_v": 0.2, "pulse_a": -0.1})
        fr, _ = st.apply_real_event(
            {"ts": "2026-12-16T11:15:00+08:00", "type": "reflected", "pulse_v": 0.5, "pulse_a": 0.6, "clue_id": "m1", "clue_urgency": 0.8}
        )
        self.assertEqual(fr[5], 1.0)
        self.assertEqual(fr[7], 1.0)
        self.assertEqual(fr[9], 0.8)
        fp_ok, _, meta_ok = st.peek_probe("2026-12-16T11:20:00+08:00", can_read=lambda ref: ref == "m1")
        self.assertEqual(fp_ok[7], 1.0)
        self.assertTrue(meta_ok["has_unexpressed_thought"])
        fp_rev, _, meta_rev = st.peek_probe("2026-12-16T11:20:00+08:00", can_read=lambda _ref: False)
        self.assertEqual(fp_rev[7], 0.0)
        self.assertFalse(meta_rev["has_unexpressed_thought"])

    def test_pytorch_and_pure_python_engine_exact_parity(self):
        torch.manual_seed(7)
        net = VACfCV4Net()
        net.eval()
        weights = export_weights_dict(net)
        traj = {
            "traj_id": "T1",
            "sleep_window_local": ["00:00", "07:00"],
            "events": [
                {"ts": "2026-12-16T10:00:00+08:00", "type": "partner_reply", "pulse_v": 0.2, "pulse_a": -0.1},
                {"ts": "2026-12-16T11:10:00+08:00", "type": "probe"},
                {"ts": "2026-12-16T11:10:00+08:00", "type": "reflected", "pulse_v": 0.6, "pulse_a": 0.5, "clue_id": None, "clue_urgency": 0.4},
                {"ts": "2026-12-16T11:15:00+08:00", "type": "probe"},
                {"ts": "2026-12-16T11:15:00+08:00", "type": "expression_sent", "pulse_v": 0.1, "pulse_a": -0.2, "expectsReply": False},
                {"ts": "2026-12-16T11:30:00+08:00", "type": "probe"},
            ],
            "targets": {},
        }
        batch, _ = pack_v4([traj])
        with torch.no_grad():
            pt = net.forward_batch(batch).tolist()
        eng = PurePythonVACfCEngineV4(weights)
        py = []
        for ev in traj["events"]:
            if ev["type"] == "probe":
                p = eng.probe(ev["ts"])
                py.append([p["valence"], p["arousal"], p["expression_urge"], p["reflection_urge"]])
            else:
                eng.on_event(ev)
        max_err = max(abs(a - b) for r1, r2 in zip(pt, py) for a, b in zip(r1, r2))
        self.assertLess(max_err, 5e-5, f"max_err={max_err}")
