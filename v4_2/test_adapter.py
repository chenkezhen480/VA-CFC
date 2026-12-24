import copy
import json
import unittest
from pathlib import Path

import torch

from v4_2.adapter import (
    ADAPTER_BOUNDS_V2,
    ADAPTER_DIM,
    apply_adapter_v42,
    build_probe_feature,
    check_physiological_canaries_v42,
    fit_adapter_step_v42,
    step_backward_adapter,
    step_forward_cached,
    validate_adapter_v42,
)
from v4_2.model import VACfCV42Net
from v4_2.state import PurePythonVACfCEngineV42

WEIGHTS_PATH = Path(__file__).parent / "weights" / "va_cfc_v4_2_weights.json"


class V42AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_json = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))

    def test_bounds_and_validation_reject_corrupted_or_out_of_envelope(self) -> None:
        self.assertEqual(ADAPTER_DIM, 149)
        self.assertEqual(len(ADAPTER_BOUNDS_V2), 149)
        zeros = [0.0] * ADAPTER_DIM
        self.assertEqual(len(validate_adapter_v42(zeros)), 149)
        with self.assertRaises(ValueError):
            validate_adapter_v42([0.0] * 148)
        bad_nan = list(zeros)
        bad_nan[10] = float("nan")
        with self.assertRaises(ValueError):
            validate_adapter_v42(bad_nan)
        bad_inf = list(zeros)
        bad_inf[0] = float("inf")
        with self.assertRaises(ValueError):
            validate_adapter_v42(bad_inf)
        bad_bound = list(zeros)
        bad_bound[5] = 0.36  # head weight cap is 0.35
        with self.assertRaises(ValueError):
            validate_adapter_v42(bad_bound)
        bad_ff2 = list(zeros)
        bad_ff2[148] = -0.46  # ff2 cap is 0.45
        with self.assertRaises(ValueError):
            validate_adapter_v42(bad_ff2)

    def test_pure_python_backprop_matches_pytorch_autograd_under_1e6(self) -> None:
        eng = PurePythonVACfCEngineV42(WEIGHTS_PATH)
        eng.on_event({
            "ts": "2026-12-24T12:00:00+08:00",
            "type": "partner_reply",
            "pulse_v": 0.25,
            "pulse_a": 0.30,
            "expect_reply": 0.65,
        })
        anchor = eng.dump_state()
        feat, h_prev, dt_hours = build_probe_feature("2026-12-24T14:30:00+08:00", anchor)

        targets = {"v": -0.35, "a": 0.45, "expect": 0.78, "uExpr": 0.82, "uRefl": 0.30}
        fwd = step_forward_cached(self.base_json["weights"], feat, h_prev, dt_hours)
        grad = [0.0] * ADAPTER_DIM
        step_backward_adapter(
            self.base_json["weights"],
            fwd,
            {
                "dv": 2.0 * (fwd["v"] - targets["v"]),
                "da": 2.0 * (fwd["a"] - targets["a"]),
                "dExpect": fwd["expect"] - targets["expect"],
                "duExpr": fwd["uExpr"] - targets["uExpr"],
                "duRefl": fwd["uRefl"] - targets["uRefl"],
            },
            grad,
        )

        net = VACfCV42Net(hidden_dim=self.base_json["hidden_dim"]).double()
        sd = {k: torch.tensor(v, dtype=torch.float64) for k, v in self.base_json["weights"].items()}
        net.load_state_dict(sd, strict=True)
        net.zero_grad()

        x = torch.tensor(feat, dtype=torch.float64).unsqueeze(0)
        hx = torch.tensor(h_prev, dtype=torch.float64).unsqueeze(0)
        dt = torch.tensor([dt_hours], dtype=torch.float64)
        out = net.read(net.cell(x, hx, dt), x)
        v_t, a_t, ue_t, ur_t, ex_t = out[0, 0], out[0, 1], out[0, 2], out[0, 3], out[0, 4]

        eps = 1e-12
        bce = lambda p, y: -(y * torch.log(p.clamp(eps, 1 - eps)) + (1 - y) * torch.log((1 - p).clamp(eps, 1 - eps)))
        loss = (
            (v_t - targets["v"]) ** 2
            + (a_t - targets["a"]) ** 2
            + bce(ex_t, targets["expect"])
            + bce(ue_t, targets["uExpr"])
            + bce(ur_t, targets["uRefl"])
        )
        loss.backward()

        param_map = dict(net.named_parameters())
        pt_grad = (
            param_map["affect_head.3.bias"].grad.reshape(-1).tolist()
            + param_map["urge_head.3.bias"].grad.reshape(-1).tolist()
            + param_map["expect_head.3.bias"].grad.reshape(-1).tolist()
            + param_map["affect_head.3.weight"].grad.reshape(-1).tolist()
            + param_map["expect_head.3.weight"].grad.reshape(-1).tolist()
            + param_map["urge_head.3.weight"].grad.reshape(-1).tolist()
            + param_map["cell.time_a.bias"].grad.reshape(-1).tolist()
            + param_map["cell.time_b.bias"].grad.reshape(-1).tolist()
            + param_map["cell.ff2.bias"].grad.reshape(-1).tolist()
        )
        self.assertEqual(len(pt_grad), ADAPTER_DIM)
        max_err = max(abs(a - b) for a, b in zip(grad, pt_grad))
        self.assertLess(max_err, 1e-6, f"PyTorch autograd parity failed: max_err={max_err}")

    def test_engine_set_adapter_hot_swap_and_restore_without_mutating_hidden_state(self) -> None:
        eng = PurePythonVACfCEngineV42(WEIGHTS_PATH)
        eng.on_event({
            "ts": "2026-12-24T12:00:00+08:00",
            "type": "partner_reply",
            "pulse_v": 0.12,
            "pulse_a": 0.18,
            "expect_reply": 0.65,
        })
        before_state = copy.deepcopy(eng.dump_state())
        base_probe = eng.probe("2026-12-24T14:00:00+08:00")

        delta = [0.0] * ADAPTER_DIM
        delta[0] = 0.25
        delta[4] = 0.40
        delta[77] = -0.30
        delta[125] = 0.20
        eng.set_adapter(delta)
        adapted_probe = eng.probe("2026-12-24T14:00:00+08:00")
        self.assertNotEqual(adapted_probe["valence"], base_probe["valence"])
        self.assertNotEqual(adapted_probe["reply_expectation"], base_probe["reply_expectation"])
        self.assertEqual(eng.dump_state(), before_state)

        eng.set_adapter(None)
        self.assertEqual(eng.probe("2026-12-24T14:00:00+08:00"), base_probe)

    def test_physiological_canaries_and_huber_noise_resilience(self) -> None:
        ok, reason = check_physiological_canaries_v42(self.base_json)
        self.assertTrue(ok, reason)

        eng = PurePythonVACfCEngineV42(WEIGHTS_PATH)
        eng.on_event({
            "ts": "2026-12-24T12:00:00+08:00",
            "type": "partner_reply",
            "pulse_v": 0.12,
            "pulse_a": 0.18,
            "expect_reply": 0.65,
        })
        anchor = eng.dump_state()
        feat, h_prev, dt_hours = build_probe_feature("2026-12-24T12:45:00+08:00", anchor)
        base_out = step_forward_cached(self.base_json["weights"], feat, h_prev, dt_hours)
        anchors = [{"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "target": base_out}]
        lived = [
            {"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "weight": 1.0, "target": {"v": -0.45, "a": -0.30, "expect": 0.12, "uExpr": 0.14}},
            {"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "weight": 1.0, "target": {"v": -0.48, "a": -0.32, "expect": 0.14, "uExpr": 0.14}},
            {"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "weight": 1.0, "target": {"v": -0.42, "a": -0.28, "expect": 0.15, "uExpr": 0.14}},
            {"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "weight": 1.0, "target": {"v": 0.70, "a": 0.65, "expect": 0.95, "uExpr": 0.95}},
        ]
        delta, status = fit_adapter_step_v42(self.base_json, [0.0] * ADAPTER_DIM, lived, anchors)
        self.assertIsNotNone(delta, status)
        cand = apply_adapter_v42(self.base_json, delta)
        after = step_forward_cached(cand["weights"], feat, h_prev, dt_hours)
        self.assertLess(after["v"], base_out["v"], "3 sensitive samples must outweigh 1 inverted outlier")
        self.assertLess(after["expect"], base_out["expect"])

    def test_review_fix4_build_probe_feature_respects_active_clue_expiry(self) -> None:
        eng = PurePythonVACfCEngineV42(WEIGHTS_PATH)
        eng.on_event({
            "ts": "2026-12-24T12:00:00+08:00",
            "type": "memory_fragment_spark",
            "clue_id": "clue-1",
            "expires_ts": "2026-12-24T13:00:00+08:00",
            "clue_valence": -0.5,
            "clue_urgency": 0.8,
        })
        anchor = eng.dump_state()
        # Before expiry (12:30): clue is active -> feat[7] == 1.0
        f_valid, _, _ = build_probe_feature("2026-12-24T12:30:00+08:00", anchor)
        self.assertEqual(f_valid[7], 1.0)
        # After expiry (13:30): clue expired -> feat[7..9] == 0.0 (matching state.py)
        f_expired, _, _ = build_probe_feature("2026-12-24T13:30:00+08:00", anchor)
        self.assertEqual(f_expired[7:10], [0.0, 0.0, 0.0])
        # Whitespace-only clue_id -> feat[7..9] == 0.0
        ws_anchor = {**anchor, "activeClueId": "   ", "activeClueExpiresTs": None}
        f_ws, _, _ = build_probe_feature("2026-12-24T12:30:00+08:00", ws_anchor)
        self.assertEqual(f_ws[7:10], [0.0, 0.0, 0.0])

    def test_review_fix6_fit_adapter_enforces_joint_and_lived_objective_gate(self) -> None:
        eng = PurePythonVACfCEngineV42(WEIGHTS_PATH)
        eng.on_event({"ts": "2026-12-24T12:00:00+08:00", "type": "partner_reply", "pulse_v": 0.12, "pulse_a": 0.18, "expect_reply": 0.65})
        anchor = eng.dump_state()
        feat, h_prev, dt_hours = build_probe_feature("2026-12-24T12:45:00+08:00", anchor)
        base_out = step_forward_cached(self.base_json["weights"], feat, h_prev, dt_hours)
        anchors = [{"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "target": base_out}]
        # Lived target identical to base_out at delta=0 -> already at exact optimum, must reject (None)
        lived_exact = [{"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "weight": 1.0, "target": base_out}]
        delta, status = fit_adapter_step_v42(self.base_json, [0.0] * ADAPTER_DIM, lived_exact, anchors)
        self.assertIsNone(delta, f"Expected None when already at optimum, got status={status}")
        # Start at non-zero delta[0]=0.08 already matching lived target -> anchor+L2 degrades lived loss -> must reject
        start_delta = [0.0] * ADAPTER_DIM
        start_delta[0] = 0.08
        start_w = apply_adapter_v42(self.base_json, start_delta)["weights"]
        start_out = step_forward_cached(start_w, feat, h_prev, dt_hours)
        lived_at_start = [{"feat": feat, "h_prev": h_prev, "dt_hours": dt_hours, "weight": 1.0, "target": {"v": start_out["v"]}}]
        delta2, status2 = fit_adapter_step_v42(self.base_json, start_delta, lived_at_start, anchors)
        self.assertIsNone(delta2, f"Expected None when lived loss degrades, got status={status2}")


if __name__ == "__main__":
    unittest.main()
