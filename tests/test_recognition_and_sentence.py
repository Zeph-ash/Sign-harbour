"""
Deterministic offline regression tests for GestureRecognizer, SentenceFormer, and TTSEngine.
Covers two-hand disambiguation, alphabet collisions, hold vs pause repetition,
timeout independent of detection, grammar rules, and serialized TTS behavior.
"""

import unittest
from unittest.mock import MagicMock

from modules.gesture_recognizer import GestureRecognizer
from modules.sentence_former import SentenceFormer
from modules.tts_engine import TTSEngine


class FakeClock:
    def __init__(self, initial=100.0):
        self.now = float(initial)

    def __call__(self):
        return self.now

    def advance(self, seconds: float):
        self.now += seconds


def _make_hand(
    thumb=False,
    index=False,
    middle=False,
    ring=False,
    pinky=False,
    palm=(0.5, 0.5),
    label="Right",
    index_tip=(0.5, 0.3),
    index_mcp=(0.5, 0.55),
    middle_tip=(0.54, 0.3),
    wrist=(0.5, 0.8),
):
    landmarks = [{"x": 0.5, "y": 0.7, "z": 0.0} for _ in range(21)]
    landmarks[0] = {"x": wrist[0], "y": wrist[1], "z": 0.0}
    landmarks[4] = {"x": 0.35, "y": 0.55, "z": 0.0}
    landmarks[5] = {"x": index_mcp[0], "y": index_mcp[1], "z": 0.0}
    landmarks[8] = {"x": index_tip[0], "y": index_tip[1], "z": 0.0}
    landmarks[9] = {"x": index_mcp[0] + 0.04, "y": index_mcp[1], "z": 0.0}
    landmarks[12] = {"x": middle_tip[0], "y": middle_tip[1], "z": 0.0}
    landmarks[17] = {"x": index_mcp[0] + 0.14, "y": index_mcp[1], "z": 0.0}

    return {
        "label": label,
        "landmarks": landmarks,
        "features": {
            "finger_states": {
                "thumb": thumb,
                "index": index,
                "middle": middle,
                "ring": ring,
                "pinky": pinky,
            },
            "palm_center": palm,
            "hand_openness": 0.25,
            "wrist": wrist,
            "fingertips": {
                "thumb": (0.35, 0.55),
                "index": index_tip,
                "middle": middle_tip,
                "ring": (0.58, 0.35),
                "pinky": (0.62, 0.4),
            },
        },
    }


class TestGestureRecognizerFixes(unittest.TestCase):
    def test_static_two_open_hands_do_not_trigger_emergency_or_help(self):
        rec = GestureRecognizer()
        rec.set_mode("sentence")

        left = _make_hand(True, True, True, True, True, palm=(0.25, 0.5), label="Left")
        right = _make_hand(True, True, True, True, True, palm=(0.75, 0.5), label="Right")

        for _ in range(5):
            out = rec.recognize([left, right])
            self.assertIsNone(out["gesture"])

    def test_clapping_motion_triggers_school(self):
        rec = GestureRecognizer()
        rec.set_mode("sentence")

        # Oscillate two close open palms inward/outward above MOTION_THRESHOLD
        positions = [(0.42, 0.58), (0.48, 0.52), (0.41, 0.59), (0.48, 0.52)]
        last_out = None
        for lx, rx in positions:
            left = _make_hand(True, True, True, True, True, palm=(lx, 0.5), label="Left")
            right = _make_hand(True, True, True, True, True, palm=(rx, 0.5), label="Right")
            last_out = rec.recognize([left, right])

        self.assertEqual(last_out["gesture"], "SCHOOL")

    def test_stabilize_never_fabricates_held_gesture_on_none(self):
        rec = GestureRecognizer()
        rec.set_mode("sentence")
        good_hand = _make_hand(thumb=True, palm=(0.5, 0.6))
        self.assertEqual(rec.recognize([good_hand])["gesture"], "GOOD")

        # Unrecognized / missing frame must immediately return None
        self.assertIsNone(rec.recognize([])["gesture"])
        g, conf = rec._stabilize(None, 0.0)
        self.assertIsNone(g)
        self.assertEqual(conf, 0.0)

    def test_alphabet_ti_collision_resolved_and_digit_5_removed(self):
        rec = GestureRecognizer()
        rec.set_mode("alphabet")

        # Vertical index + thumb -> L
        hand_l = _make_hand(thumb=True, index=True, index_mcp=(0.5, 0.6), index_tip=(0.5, 0.25))
        self.assertEqual(rec._recognize_alphabet(hand_l)[0], "L")

        # Horizontal index + thumb -> G
        hand_g = _make_hand(thumb=True, index=True, index_mcp=(0.4, 0.5), index_tip=(0.75, 0.5))
        self.assertEqual(rec._recognize_alphabet(hand_g)[0], "G")

        # Diagonal/ambiguous TI___ -> None (unknown)
        hand_diag = _make_hand(thumb=True, index=True, index_mcp=(0.4, 0.6), index_tip=(0.6, 0.4))
        self.assertIsNone(rec._recognize_alphabet(hand_diag)[0])

        # Open non-C palm in alphabet mode must not return "5"
        hand_open = _make_hand(True, True, True, True, True)
        # Move thumb tip far from index tip so ratio > 1.3 (not C)
        hand_open["landmarks"][4] = {"x": 0.15, "y": 0.5, "z": 0.0}
        hand_open["landmarks"][8] = {"x": 0.5, "y": 0.2, "z": 0.0}
        hand_open["landmarks"][5] = {"x": 0.48, "y": 0.55, "z": 0.0}
        hand_open["landmarks"][17] = {"x": 0.6, "y": 0.55, "z": 0.0}
        self.assertIsNone(rec._recognize_alphabet(hand_open)[0])


class TestSentenceFormerFixes(unittest.TestCase):
    def test_hold_does_not_duplicate_but_pause_allows_repetition(self):
        clock = FakeClock()
        sf = SentenceFormer(time_fn=clock, buffer_duration=10.0, gesture_hold_time=0.2, pause_threshold=0.5)
        sf.start_recording()

        # First hold of "L" across 1 second should confirm once
        sf.add_gesture("L", 0.95, "alphabet")
        self.assertEqual(sf.confirmed_gestures, [])
        clock.advance(0.25)
        sf.add_gesture("L", 0.95, "alphabet")
        self.assertEqual(sf.confirmed_gestures, ["L"])

        # Keep holding "L" -> still only 1 "L"
        clock.advance(0.8)
        sf.add_gesture("L", 0.95, "alphabet")
        self.assertEqual(sf.confirmed_gestures, ["L"])

        # Momentary 0.1s drop (< pause_threshold) must NOT reset hold
        clock.advance(0.1)
        sf.notify_no_gesture()
        clock.advance(0.25)
        sf.add_gesture("L", 0.95, "alphabet")
        self.assertEqual(sf.confirmed_gestures, ["L"])

        # Full release pause (>= 0.5s) resets hold so second intentional "L" confirms
        clock.advance(0.1)
        sf.notify_no_gesture()
        clock.advance(0.55)
        sf.notify_no_gesture()
        sf.add_gesture("L", 0.95, "alphabet")
        clock.advance(0.25)
        sf.add_gesture("L", 0.95, "alphabet")
        self.assertEqual(sf.confirmed_gestures, ["L", "L"])

    def test_timeout_finalizes_once_even_with_no_hands(self):
        clock = FakeClock()
        sf = SentenceFormer(time_fn=clock, buffer_duration=3.0, gesture_hold_time=0.2, pause_threshold=0.5)
        sf.start_recording()

        clock.advance(3.1)
        res1 = sf.check_timeout()
        self.assertIsNotNone(res1)
        self.assertTrue(res1["completed"])
        self.assertFalse(sf.is_recording)

        # Subsequent timeout checks do not re-finalize
        self.assertIsNone(sf.check_timeout())

    def test_grammar_rules_wired_into_sentence_formation(self):
        clock = FakeClock()
        sf = SentenceFormer(time_fn=clock)
        sf.confirmed_gestures = ["I", "AM", "A", "S", "H"]
        self.assertEqual(sf.form_sentence(), "I am Ash.")

    def test_accepts_vit_threshold_confidence_and_preserves_intentional_repeat_numbers(self):
        clock = FakeClock()
        sf = SentenceFormer(time_fn=clock, gesture_hold_time=0.2, pause_threshold=0.5, min_confidence=0.45)
        sf.start_recording()

        # 0.47 >= 0.45 (HF_CONFIDENCE_THRESHOLD) must be accepted
        sf.add_gesture("5", 0.47, "ai_isl")
        clock.advance(0.25)
        sf.add_gesture("5", 0.47, "ai_isl")
        self.assertEqual(sf.confirmed_gestures, ["5"])

        # Pause >= 0.5s then repeat "5"
        clock.advance(0.1)
        sf.notify_no_gesture()
        clock.advance(0.55)
        sf.notify_no_gesture()
        sf.add_gesture("5", 0.85, "ai_isl")
        clock.advance(0.25)
        sf.add_gesture("5", 0.85, "ai_isl")
        self.assertEqual(sf.confirmed_gestures, ["5", "5"])

        # Intentional repeated digits must NOT be deleted by grammar formatting
        self.assertEqual(sf.form_sentence(), "5 5.")

        # Undo removes last confirmed gesture cleanly
        self.assertEqual(sf.undo_last(), "5")
        self.assertEqual(sf.confirmed_gestures, ["5"])


class TestTTSEngineFixes(unittest.TestCase):
    def test_translation_exact_phrase_only_no_corrupt_substrings(self):
        tts = TTSEngine(init_pyttsx=False)

        text, ok = tts.translate_with_status("Thank you.", "hi")
        self.assertTrue(ok)
        self.assertEqual(text, "धन्यवाद")

        # Unmapped word must NOT claim translation succeeded or corrupt substrings
        raw, ok_unknown = tts.translate_with_status("Goodness", "hi")
        self.assertFalse(ok_unknown)
        self.assertEqual(raw, "Goodness")

    def test_speak_reports_unavailable_cleanly(self):
        tts = TTSEngine(init_pyttsx=False)
        tts.pyttsx_engine = None
        with unittest.mock.patch("modules.tts_engine.GTTS_AVAILABLE", False):
            res = tts.speak("Hello", language="English")
            self.assertEqual(res["status"], "unavailable")
            self.assertEqual(res["engine"], "none")

    def test_speak_with_mock_pyttsx_and_stop(self):
        tts = TTSEngine(init_pyttsx=False)
        fake_engine = MagicMock()
        tts.pyttsx_engine = fake_engine

        res = tts.speak("Hello", language="English", blocking=True)
        self.assertEqual(res["status"], "started")
        self.assertEqual(res["engine"], "pyttsx3")
        fake_engine.say.assert_called_once_with("Hello")
        fake_engine.runAndWait.assert_called_once()

        tts.stop()
        fake_engine.stop.assert_called()

    def test_gtts_synthesis_failure_reports_error_synchronously_for_fallback(self):
        tts = TTSEngine(init_pyttsx=False)
        tts.pyttsx_engine = None
        with unittest.mock.patch("modules.tts_engine.GTTS_AVAILABLE", True), \
             unittest.mock.patch("modules.tts_engine.PYGAME_AVAILABLE", True), \
             unittest.mock.patch.object(tts, "_synthesize_gtts", side_effect=RuntimeError("Offline 403")):
            res = tts.speak("Hello", language="English")
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["engine"], "none")
            self.assertIn("Offline 403", res["error"])


if __name__ == "__main__":
    unittest.main()
