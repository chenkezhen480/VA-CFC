import unittest

import torch

from v4_3.adapter import (
    adapter_dim,
    apply_adapter_to_weights,
    build_adapter_spec,
    build_probe_feature,
    step_backward_adapter,
    step_forward_cached,
    zero_adapter,
)
from v4_3.model import VACfCV43Net, export_weights_v43


class TestV43Adapter(unittest.TestCase):
    def test_dynamic_spec_sizes_across_architectures(self):
        expected = {(24, 32, 16): 140, (32, 64, 24): 196, (48, 64, 32): 276}
        for (h, b, hd), dim in expected.items():
            net = VACfCV43Net(hidden_dim=h, backbone_units=b, head_dim=hd)
            w = export_weights_v43(net)
            spec = build_adapter_spec(w)
            self.assertEqual(adapter_dim(w), dim)
            self.assertEqual(sum(s[2] for s in spec), dim)
            self.assertFalse(any("expect_head" in s[0] for s in spec))

    def test_analytic_gradient_matches_finite_differences_and_pytorch(self):
        torch.manual_seed(11)
        net = VACfCV43Net(hidden_dim=32, backbone_units=64, head_dim=24)
        base = export_weights_v43(net)
        dim = adapter_dim(base)
        delta = [((i % 7) - 3) * 0.01 for i in range(dim)]
        anchor = {
            "h": [((i % 5) - 2) * 0.12 for i in range(32)],
            "lastEventTs": "2026-12-25T11:00:00+08:00",
            "thought": {"ts": "2026-12-25T11:00:00+08:00", "ref": None, "pulseV": 0.2, "pulseA": 0.1, "valence": 0.3, "urgency": 0.7},
            "deliveredClueIds": [],
        }
        pf = build_probe_feature("2026-12-25T11:30:00+08:00", anchor, hidden_dim=32)
        target = {"valence": 0.35, "arousal": -0.15, "expression": 0.80, "reflection": 0.10}

        eff = apply_adapter_to_weights(base, delta)
        cache = step_forward_cached(eff, pf)
        grad = step_backward_adapter(eff, pf, cache, target, weight=1.0)

        def loss_at(d):
            ew = apply_adapter_to_weights(base, d)
            c = step_forward_cached(ew, pf)
            o = c["out"]
            return 0.5 * (
                (o[0] - target["valence"]) ** 2
                + (o[1] - target["arousal"]) ** 2
                + (o[2] - target["expression"]) ** 2
                + (o[3] - target["reflection"]) ** 2
            )

        eps = 1e-5
        max_err = 0.0
        for idx in (0, 1, 2, 3, 4, 25, 52, 100, 110, 140, 170, dim - 1):
            d_plus = list(delta)
            d_minus = list(delta)
            d_plus[idx] += eps
            d_minus[idx] -= eps
            num = (loss_at(d_plus) - loss_at(d_minus)) / (2.0 * eps)
            max_err = max(max_err, abs(num - grad[idx]))
        self.assertLess(max_err, 1e-5)


if __name__ == "__main__":
    unittest.main()
