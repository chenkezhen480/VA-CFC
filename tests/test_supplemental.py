import json
import unittest
from pathlib import Path

from supplemental import run


class SupplementalReplay(unittest.TestCase):
    def test_replay(self):
        result = run()
        self.assertEqual(result, json.loads(Path("results/supplemental.json").read_text(encoding="utf-8")))
        support = result["support"]
        self.assertEqual(len(support), 12)
        self.assertEqual(sum(r["testFollowupPositives"] for r in support.values()), 13)
        self.assertEqual(sum(r["testRecallPositives"] for r in support.values()), 10)
        self.assertEqual(support["arc1"]["trainRankSequencesRemaining"], 0)
        self.assertEqual(support["arc1"]["vaFollowupHitsBySeed"], [4, 4, 4])
        self.assertEqual(support["arc10"]["vaRecallHitsBySeed"], [0, 0, 0])
        models = result["heldOut"]
        self.assertAlmostEqual(models["fixed"]["raw"]["recall_f1"], .8)
        for name in ("va_cfc", "gru", "cfc", "fixed"):
            self.assertAlmostEqual(models[name]["guarded"]["followup_f1"], 5 / 11)
