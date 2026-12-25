import unittest

from v4_3.corpora import (
    fit_emotion_da_priors,
    normalize_cped_rows,
    normalize_dailydialog_rows,
)


class TestCorpora(unittest.TestCase):
    def test_normalize_cped_groups_two_speaker_dialogues(self):
        rows = [
            {"Dialogue_ID": "32_000", "Speaker": "A", "Emotion": "happy", "DA": "question", "Utterance": "吃了吗"},
            {"Dialogue_ID": "32_000", "Speaker": "B", "Emotion": "neutral", "DA": "answer", "Utterance": "刚吃完"},
            {"Dialogue_ID": "32_000", "Speaker": "A", "Emotion": "happy", "DA": "statement-opinion", "Utterance": "真好"},
            {"Dialogue_ID": "32_001", "Speaker": "A", "Emotion": "neutral", "DA": "statement", "Utterance": "独白"},
        ]
        out = normalize_cped_rows(rows, split="train", min_turns=3)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["id"], "cped:32_000")
        self.assertEqual(out[0]["source"], "cped")
        self.assertEqual(len(out[0]["turns"]), 3)
        self.assertEqual(out[0]["turns"][0]["da"], "question")
        self.assertEqual(out[0]["turns"][0]["speaker"], "A")

    def test_normalize_dailydialog_groups_multiturn_prefixes(self):
        rows = [
            {
                "dialog": ["Hi!", "Hey, how are you?", "Doing great, thanks!", "Want coffee?"],
                "act_label_text": "question",
                "emotion_label_text": "happiness",
            },
            {
                "dialog": ["Short."],
                "act_label_text": "inform",
                "emotion_label_text": "no emotion",
            },
        ]
        out = normalize_dailydialog_rows(rows, split="val", min_turns=3)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["source"], "dailydialog")
        self.assertEqual(out[0]["turns"][-1]["da"], "question")
        self.assertEqual(out[0]["turns"][-1]["emotion"], "happiness")
        self.assertEqual(len(out[0]["turns"]), 4)

    def test_fit_emotion_da_priors_aggregates_and_clamps(self):
        calibrated = [
            {
                "turns": [
                    {"emotion": "happy", "da": "question", "pulse_v": 0.45, "pulse_a": 0.18, "reach_impulse": 0.65},
                    {"emotion": "happy", "da": "question", "pulse_v": 0.22, "pulse_a": 0.0, "reach_impulse": 0.65},
                    {"emotion": "neutral", "da": "answer", "pulse_v": 0.0, "pulse_a": -0.15, "reach_impulse": 0.0},
                ]
            }
        ]
        priors = fit_emotion_da_priors(calibrated)
        self.assertAlmostEqual(priors["happy|question"][0], 0.335, places=4)
        self.assertAlmostEqual(priors["happy|question"][1], 0.09, places=4)
        self.assertAlmostEqual(priors["happy|question"][2], 0.65, places=4)
        self.assertAlmostEqual(priors["neutral|answer"][2], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
