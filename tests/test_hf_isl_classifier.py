"""
Tests for Hugging Face pretrained ISL classifier integration and hybrid GestureRecognizer.
"""

import unittest
import numpy as np
from PIL import Image

import config
from modules.hf_isl_classifier import HFISLClassifier
from modules.gesture_recognizer import GestureRecognizer


class TestHFISLClassifier(unittest.TestCase):
    def test_compute_hands_bbox_two_hands(self):
        """Verify combined bounding box covers both hands for two-handed ISL signs."""
        hands_data = [
            {
                "label": "Left",
                "landmarks": [{"x": 0.2, "y": 0.3, "z": 0.0}, {"x": 0.35, "y": 0.5, "z": 0.0}],
            },
            {
                "label": "Right",
                "landmarks": [{"x": 0.45, "y": 0.35, "z": 0.0}, {"x": 0.6, "y": 0.6, "z": 0.0}],
            },
        ]
        bbox = HFISLClassifier.compute_hands_bbox(hands_data, (480, 640, 3), padding=20)
        self.assertIsNotNone(bbox)
        x1, y1, x2, y2 = bbox
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 640)
        self.assertLessEqual(y2, 480)
        # Should encompass both hands (0.2*640=128 to 0.6*640=384)
        self.assertLessEqual(x1, 128)
        self.assertGreaterEqual(x2, 384)

    def test_pretrained_model_loads_and_predicts(self):
        """Load Hemg/Indian-sign-language-classification and run inference on a dummy frame."""
        clf = HFISLClassifier(model_id=config.HF_ISL_MODEL_ID)
        loaded = clf.load()
        self.assertTrue(loaded, f"Model failed to load: {clf.load_error}")
        self.assertTrue(clf.is_ready)

        # Synthetic 224x224 RGB image
        dummy_bgr = np.full((300, 300, 3), 128, dtype=np.uint8)
        res_all = clf.predict_from_frame(dummy_bgr)
        self.assertIsNotNone(res_all)
        self.assertIn("label", res_all)
        self.assertGreater(res_all["confidence"], 0.0)
        self.assertLessEqual(res_all["confidence"], 1.0)
        self.assertEqual(len(res_all["top_k"]), 3)

        # Filtered alphabet prediction
        res_alpha = clf.predict_from_frame(dummy_bgr, filter_type="alphabet")
        self.assertIsNotNone(res_alpha)
        self.assertTrue(res_alpha["label"].isalpha())

        # Filtered number prediction
        res_num = clf.predict_from_frame(dummy_bgr, filter_type="numbers")
        self.assertIsNotNone(res_num)
        self.assertTrue(res_num["label"].isdigit())

    def test_hybrid_recognizer_with_pretrained_model(self):
        """Ensure GestureRecognizer integrates with HFISLClassifier in ai_isl mode."""
        clf = HFISLClassifier(model_id=config.HF_ISL_MODEL_ID)
        self.assertTrue(clf.load(), f"Model failed to load: {clf.load_error}")

        recognizer = GestureRecognizer(hf_classifier=clf)
        recognizer.set_mode("ai_isl")

        dummy_bgr = np.full((480, 640, 3), 120, dtype=np.uint8)
        mock_hands = [
            {
                "label": "Right",
                "landmarks": [{"x": 0.4, "y": 0.4, "z": 0.0}, {"x": 0.6, "y": 0.7, "z": 0.0}],
                "features": {
                    "finger_states": {
                        "thumb": True,
                        "index": True,
                        "middle": True,
                        "ring": True,
                        "pinky": True,
                    },
                    "palm_center": (0.5, 0.5),
                    "hand_openness": 0.2,
                },
            }
        ]
        # Run 3 frames to satisfy stabilization
        out = None
        for _ in range(3):
            out = recognizer.recognize(mock_hands, raw_frame=dummy_bgr)

        self.assertIsNotNone(out)
        self.assertEqual(out["mode"], "ai_isl")
        self.assertIn("bbox", out)


if __name__ == "__main__":
    unittest.main()
