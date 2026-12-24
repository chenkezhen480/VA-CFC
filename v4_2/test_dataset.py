import json
import unittest
from pathlib import Path

from v4_2.dataset import EXPECT_LEVELS, build_v42_trajectories, remap_v4_for_v42

DATA_SKELETONS = Path(__file__).resolve().parent / "data" / "dyad_skeletons.json"


class V42DatasetTests(unittest.TestCase):
    def test_dyad_skeletons_split_disjoint_and_anonymized(self):
        raw = json.loads(DATA_SKELETONS.read_text(encoding="utf8"))
        self.assertEqual(set(raw.keys()), {"source", "splits"})
        splits = raw["splits"]
        self.assertEqual(set(splits.keys()), {"train", "val", "test"})
        ids = {k: {d["dyad_id"] for d in splits[k]} for k in ("train", "val", "test")}
        self.assertEqual(len(ids["train"] & ids["val"]), 0)
        self.assertEqual(len(ids["train"] & ids["test"]), 0)
        self.assertEqual(len(ids["val"] & ids["test"]), 0)
        self.assertGreaterEqual(len(ids["train"]), 8)
        self.assertGreaterEqual(len(ids["val"]), 3)
        self.assertGreaterEqual(len(ids["test"]), 3)
        for dyads in splits.values():
            for d in dyads:
                self.assertNotIn("messages", d)
                self.assertNotIn("mail_hash", d)
                self.assertTrue(d["sessions"])

    def test_v42_trajectories_cover_all_6_families_and_5d_targets(self):
        rows = build_v42_trajectories("val", seed=257, repeats=3)
        families = {r["scenario_type"] for r in rows}
        self.assertTrue({
            "tier0_calm_close",
            "tier1_casual_share",
            "tier2_question_wait_to_fade",
            "tier3_urgent_hook_and_backoff",
            "contrast_same_va_pairs",
            "partner_busy_free_agency",
        }.issubset(families))
        for r in rows:
            for ts, target in r["targets"].items():
                self.assertEqual(len(target), 5, f"{r['traj_id']} {ts}")
                v, a, ex, rf, ep = target
                self.assertTrue(-1.0 <= v <= 1.0 and -1.0 <= a <= 1.0)
                if ep is not None:
                    self.assertTrue(0.0 <= ep <= 1.0)

    def test_same_va_contrast_pairs_share_history_and_differ_only_in_expect(self):
        rows = [r for r in build_v42_trajectories("test", seed=90827, repeats=4)
                if r["scenario_type"] == "contrast_same_va_pairs"]
        self.assertGreaterEqual(len(rows), 8)
        self.assertEqual(len(rows) % 2, 0)
        for lo, hi in zip(rows[::2], rows[1::2]):
            ev_lo = [e for e in lo["events"] if e["type"] != "probe"]
            ev_hi = [e for e in hi["events"] if e["type"] != "probe"]
            self.assertEqual(len(ev_lo), len(ev_hi))
            self.assertEqual(ev_lo[:-1], ev_hi[:-1])
            self.assertAlmostEqual(ev_lo[-1]["pulse_v"], ev_hi[-1]["pulse_v"])
            self.assertAlmostEqual(ev_lo[-1]["pulse_a"], ev_hi[-1]["pulse_a"])
            self.assertEqual(ev_lo[-1]["expect_reply"], 0.0)
            self.assertIn(ev_hi[-1]["expect_reply"], (EXPECT_LEVELS[2], EXPECT_LEVELS[3]))

    def test_remap_legacy_v4_produces_5d_targets(self):
        rows = remap_v4_for_v42("test")
        self.assertGreater(len(rows), 50)
        for r in rows:
            for target in r["targets"].values():
                self.assertEqual(len(target), 5)


if __name__ == "__main__":
    unittest.main()
