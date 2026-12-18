"""Run against either the factory or the newly exported weights."""
import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from v4.state import PurePythonVACfCEngineV4

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("TEST_ENGINE", HERE / "weights/va_cfc_v4_weights.json"))


def dialogue(pulses, hour=17, every=3):
    clock = datetime.fromisoformat(f"2026-06-03T{hour:02}:17:00+08:00")
    model = PurePythonVACfCEngineV4(WEIGHTS)
    for i, (v, a) in enumerate(pulses):
        ts = (clock + timedelta(seconds=i * 57)).isoformat()
        kind = "partner_reply" if i % every == 0 else "self_emotional_hook"
        model.on_event(dict(ts=ts, type=kind, pulse_v=v, pulse_a=a))
        yield model.probe(ts)


class DialogueTests(unittest.TestCase):
    def test_neutral_stays_neutral(self):
        for hour in (8, 13, 18, 22):
            for every in (1, 2, 5):
                with self.subTest(hour=hour, every=every):
                    out = list(dialogue([(0, 0)] * 40, hour, every))
                    self.assertEqual(set(p["mood_label"] for p in out), {"calm"})
                    self.assertEqual(set(p["action"] for p in out), {"none"})

    def test_both_reversals(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                out = list(dialogue([(-.34 * direction, -.06)] * 12 + [(.54 * direction, .4)] * 3))
                self.assertLess(direction * out[11]["valence"], -.14)
                self.assertGreater(direction * out[12]["valence"], 0)
                self.assertGreater(direction * out[14]["valence"], .25)

    def test_pleasant_wait_is_possible(self):
        out = list(dialogue([(.4, .25)] * 24))
        self.assertTrue(all(p["valence"] > .14 for p in out))
        self.assertTrue(all(p["action"] == "none" for p in out))

    def test_important_negative_signal_survives(self):
        out = list(dialogue([(0, 0)] * 30 + [(-.65, .65)]))
        self.assertLess(out[-1]["valence"], -.25)
        self.assertGreater(out[-1]["arousal"], .25)

    def test_quiet_and_unanswered_are_different(self):
        for wait in (False, True):
            with self.subTest(wait=wait):
                model = PurePythonVACfCEngineV4(WEIGHTS)
                start = datetime.fromisoformat("2026-08-01T12:00:00+08:00")
                for i in range(20):
                    ts = (start - timedelta(minutes=19-i)).isoformat()
                    kind = "self_emotional_hook" if (i % 3 == 0 or i == 19 and wait) else "partner_reply"
                    model.on_event(dict(ts=ts, type=kind, pulse_v=.03, pulse_a=.02))
                def at(minutes):
                    return model.probe((start + timedelta(minutes=minutes)).isoformat())
                early, mid, late = at(2), at(40), at(135)
                self.assertEqual(early["action"], "none")
                self.assertGreater(late["reflection_urge"], early["reflection_urge"])
                if wait:
                    self.assertLess(mid["valence"], early["valence"] - .09)
                    self.assertEqual(mid["action"], "followup")
                    self.assertLess(late["valence"], -.14)
                    self.assertEqual(at(40), mid)
                    ts = (start + timedelta(minutes=41)).isoformat()
                    model.on_event(dict(ts=ts, type="partner_reply", pulse_v=.62, pulse_a=.34))
                    self.assertGreater(model.probe(ts)["valence"], .14)
                    self.assertEqual(model.probe(ts)["action"], "none")
                else:
                    self.assertEqual(late["action"], "reflection")
                    self.assertLess(late["arousal"], early["arousal"] - .07)
                    self.assertGreater(late["valence"], -.14)
                    self.assertLess(late["expression_urge"], .45)

    def test_unavailable_partner(self):
        model = PurePythonVACfCEngineV4(WEIGHTS)
        model.on_event(dict(ts="2026-07-13T14:00:00+08:00", type="self_emotional_hook"))
        model.on_event(dict(ts="2026-07-13T14:01:00+08:00", type="partner_declared_busy"))
        for ts in ("14:30", "15:30", "16:30"):
            p = model.probe(f"2026-07-13T{ts}:00+08:00")
            self.assertEqual(p["action"], "none")
            self.assertEqual(p["blocked_by"], "partner_busy")
            self.assertGreater(p["valence"], -.14)


    def test_reminder_during_active_wait_does_not_cause_immediate_followup(self):
        start = datetime.fromisoformat("2026-08-01T15:00:00+08:00")
        for v, a in ((0, 0), (.41, .31), (-.35, .42)):
            with self.subTest(pulse=(v, a)):
                model = PurePythonVACfCEngineV4(WEIGHTS)
                for i in range(32):
                    ts = (start + timedelta(minutes=i)).isoformat()
                    model.on_event(dict(ts=ts, type="self_emotional_hook", pulse_v=v, pulse_a=a))
                ts = (start + timedelta(minutes=32)).isoformat()
                model.on_event(dict(ts=ts, type="schedule_reminder", pulse_v=0, pulse_a=0))
                self.assertEqual(model.probe(ts)["action"], "none")
