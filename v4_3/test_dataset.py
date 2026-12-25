import unittest

from v4_3.dataset import build_v43_trajectories


class TestV43Dataset(unittest.TestCase):
    def test_v43_splits_cover_all_6_families_and_4dim_targets(self):
        tr = build_v43_trajectories("train", seed=17)
        va = build_v43_trajectories("val", seed=29)
        te = build_v43_trajectories("test", seed=41)
        self.assertGreaterEqual(len(tr), 400)
        self.assertGreaterEqual(len(va), 120)
        self.assertGreaterEqual(len(te), 120)
        scenarios = {r["scenario_type"] for r in tr}
        for req in (
            "real_multiturn_chat",
            "same_va_reach_contrast",
            "alarm_during_partner_wait",
            "solo_high_reach_share",
            "backoff_and_anti_spam",
            "busy_free_agency_and_reflection",
        ):
            self.assertIn(req, scenarios)

        wait_rows = [r for r in tr if r["scenario_type"] == "alarm_during_partner_wait"]
        self.assertTrue(
            any(any(e["type"] in ("schedule_reminder", "group_chat") for e in r["events"]) for r in wait_rows)
        )
        for r in tr[:30]:
            for t in r["targets"].values():
                self.assertEqual(len(t), 4)


if __name__ == "__main__":
    unittest.main()
