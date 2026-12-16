"""Offline compatibility checks for the supplied semantic assets."""
import json
import unittest
from collections import Counter
from pathlib import Path

from reference.dsh_semantic_va_cfc_pure import PurePythonSemanticVACfCPipeline

DATA = Path(__file__).resolve().parents[1] / "data"


class SemanticTests(unittest.TestCase):
    def test_head_and_recurrent_state(self):
        pipeline = PurePythonSemanticVACfCPipeline(
            DATA / "semantic_va_head_v4_4_ctx_qwen3_mrl128.json", DATA / "factory.json"
        )
        head = pipeline.head
        self.assertEqual(head.version, "semantic_va_head_v4_4_ctx")
        self.assertEqual(head.backbone, "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(head.mrl_dim, 128)
        self.assertEqual(pipeline.format_for_embedding("上句", "没事"), head.instruction + "Prev: 上句\nCurr: 没事")
        light = head.clue_prototypes["lighthearted"]
        care = head.clue_prototypes["caring_urgent"]
        self.assertEqual((len(light), len(care)), (128, 128))
        self.assertEqual(head.predict_clue_tone(light), (0.8, 0.12))
        self.assertEqual(head.predict_clue_tone(care), (-0.8, 0.8949))
        pulse = pipeline.on_embedded_message(care, "2026-12-14T15:00:00+08:00")
        self.assertAlmostEqual(pulse["pulse_v"], 0.17353354)
        self.assertAlmostEqual(pulse["pulse_a"], 0.01210898)
        state = pipeline.probe("2026-12-14T15:05:00+08:00")
        self.assertEqual((state["valence"], state["arousal"]), (0.214, 0.0544))

    def test_corpus_splits(self):
        with (DATA / "09_contextual_bilingual_va_corpus_v4_4.jsonl").open(encoding="utf-8") as rows:
            examples = [json.loads(row) for row in rows]
        self.assertEqual(Counter(r["split"] for r in examples),
                         {"train": 395, "test_single": 40, "test_minimal_pair": 24})
        pairs = Counter(r["pair"] for r in examples if r["split"] == "test_minimal_pair")
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {2})
