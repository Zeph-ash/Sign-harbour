"""
Offline deterministic tests for HFISLClassifier ROI cropping, logit filtering,
and GestureRecognizer AI integration (no network or model weight downloads).
"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import config
from modules.gesture_recognizer import GestureRecognizer
from modules.hf_isl_classifier import HFISLClassifier


class FakeProcessor:
    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((1, 3, 224, 224), dtype=torch.float32)}


class FakeViTModel:
    def __init__(self):
        # Classes: 0 -> "1", 1 -> "2", 2 -> "A", 3 -> "B"
        self.config = SimpleNamespace(id2label={0: "1", 1: "2", 2: "A", 3: "B"})
        # Highest logit on index 1 ("2"), second highest on index 2 ("A")
        self._logits = torch.tensor([[0.1, 4.0, 2.5, 0.2]], dtype=torch.float32)

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        return SimpleNamespace(logits=self._logits)


class TestHFISLClassifierOffline(unittest.TestCase):
    def _make_loaded_classifier(self):
        clf = HFISLClassifier(model_id=config.HF_ISL_MODEL_ID)
        clf._torch = torch
        clf.device = "cpu"
        clf.processor = FakeProcessor()
        clf.model = FakeViTModel()
        clf.is_ready = True
        return clf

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
        self.assertLessEqual(x1, 128)
        self.assertGreaterEqual(x2, 384)

    def test_load_uses_mocked_transformers_offline(self):
        """Verify load() handles local_files_only without hitting network."""
        clf = HFISLClassifier(model_id="mock/model")
        fake_proc = FakeProcessor()
        fake_mod = FakeViTModel()

        with patch("transformers.AutoImageProcessor.from_pretrained", return_value=fake_proc) as p_mock, \
             patch("transformers.AutoModelForImageClassification.from_pretrained", return_value=fake_mod) as m_mock:
            self.assertTrue(clf.load())
            self.assertTrue(clf.is_ready)
            p_mock.assert_called_once_with("mock/model", local_files_only=True)
            m_mock.assert_called_once_with("mock/model", local_files_only=True)

    def test_predict_filters_alphabet_and_numbers(self):
        """Verify filter_type cleanly isolates letters vs digits."""
        clf = self._make_loaded_classifier()
        dummy_bgr = np.full((300, 300, 3), 128, dtype=np.uint8)

        res_all = clf.predict_from_frame(dummy_bgr)
        self.assertEqual(res_all["label"], "2")
        self.assertEqual(len(res_all["top_k"]), 3)

        res_alpha = clf.predict_from_frame(dummy_bgr, filter_type="alphabet")
        self.assertEqual(res_alpha["label"], "A")
        self.assertTrue(res_alpha["label"].isalpha())

        res_num = clf.predict_from_frame(dummy_bgr, filter_type="numbers")
        self.assertEqual(res_num["label"], "2")
        self.assertTrue(res_num["label"].isdigit())

    def test_hybrid_recognizer_with_injected_classifier(self):
        """Ensure GestureRecognizer integrates with HFISLClassifier in ai_isl mode."""
        clf = self._make_loaded_classifier()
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
        out = recognizer.recognize(mock_hands, raw_frame=dummy_bgr)
        self.assertEqual(out["mode"], "ai_isl")
        self.assertEqual(out["source"], "huggingface_vit")
        self.assertEqual(out["gesture"], "2")
        self.assertIsNotNone(out["bbox"])


if __name__ == "__main__":
    unittest.main()
