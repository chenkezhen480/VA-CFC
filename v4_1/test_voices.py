"""Checks on the frozen public features and exported semantic head."""
import os
import unittest

import numpy as np

from reference.dsh_semantic_va_cfc_pure import PurePythonSemanticVAHead
from .voices import HEAD, OUTPUT, VECTORS, digest, examples, prompts


class VoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = PurePythonSemanticVAHead(HEAD)
        cls.model = PurePythonSemanticVAHead(os.environ.get("TEST_HEAD", OUTPUT))
        cls.rows = list(examples())
        with np.load(VECTORS) as archive:
            cls.x = archive["x"]
            cls.checksum = archive["digest"].item()

    def test_inputs(self):
        self.assertEqual(self.checksum, digest(prompts(self.rows)))
        self.assertEqual(self.x.shape, (len(self.rows), 128))
        np.testing.assert_allclose(np.linalg.norm(self.x, axis=1), 1, atol=1e-6)
        self.assertEqual(self.model.instruction, self.base.instruction)
        self.assertEqual(self.model.clue_prototypes, self.base.clue_prototypes)
        groups = {}
        for r in self.rows:
            if r["source"] == "legacy":
                continue
            self.assertEqual(groups.setdefault(r["curr"], r["split"]), r["split"])
            self.assertLessEqual(len(r["curr"]), 64)

    def test_validation_direction_and_error(self):
        indices = [i for i, r in enumerate(self.rows) if r["source"] == "voice" and r["split"] == "val"]
        y = np.array([self.rows[i]["v"] for i in indices])
        p = np.array([self.model.predict_va(self.x[i])[0] for i in indices])
        self.assertGreaterEqual((y*p > 0).mean(), .8)
        self.assertLess(np.abs(y-p).mean(), .29)
        original = np.array([self.base.predict_va(self.x[i])[0] for i in indices])
        self.assertLess(np.abs(y-p).mean(), np.abs(y-original).mean())
