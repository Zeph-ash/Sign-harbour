"""
Hugging Face Pretrained Indian Sign Language (ISL) Classifier
Uses Hemg/Indian-sign-language-classification (ViT-base) with MediaPipe hand-crop ROI.
"""

import threading
from typing import Dict, List, Optional, Tuple

import cv2
from PIL import Image

import config


class HFISLClassifier:
    """
    Wrapper around Hugging Face ViT model for Indian Sign Language (1-9, A-Z).

    Supports non-blocking background loading and two-hand MediaPipe bounding-box
    cropping so the Vision Transformer receives clean hand regions.
    """

    def __init__(self, model_id: str = config.HF_ISL_MODEL_ID):
        self.model_id = model_id
        self.processor = None
        self.model = None
        self.device = "cpu"
        self.is_loading = False
        self.is_ready = False
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._torch = None

    def load(self) -> bool:
        """Synchronously load the pretrained Hugging Face processor and model."""
        with self._lock:
            if self.is_ready:
                return True
            if self.is_loading:
                return False
            self.is_loading = True
            self.load_error = None

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                processor = AutoImageProcessor.from_pretrained(self.model_id, local_files_only=True)
                model = AutoModelForImageClassification.from_pretrained(self.model_id, local_files_only=True)
            except Exception:
                processor = AutoImageProcessor.from_pretrained(self.model_id)
                model = AutoModelForImageClassification.from_pretrained(self.model_id)
            model.to(device)
            model.eval()

            with self._lock:
                self._torch = torch
                self.device = device
                self.processor = processor
                self.model = model
                self.is_ready = True
                self.is_loading = False
            return True
        except Exception as exc:
            with self._lock:
                self.load_error = str(exc)
                self.is_loading = False
                self.is_ready = False
            return False

    def load_async(self, on_ready=None, on_error=None) -> None:
        """Load the Hugging Face model in a daemon thread without blocking the UI."""
        if self.is_ready:
            if on_ready:
                on_ready(self.device)
            return
        if self.is_loading:
            return

        def _worker():
            ok = self.load()
            if ok and on_ready:
                on_ready(self.device)
            elif not ok and on_error:
                on_error(self.load_error or "Failed to load model")

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    @staticmethod
    def compute_hands_bbox(
        hands_data: List[Dict],
        frame_shape: Tuple[int, ...],
        padding: int = config.HF_CROP_PADDING,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Compute a single square-ish bounding box covering all detected hands (1 or 2).
        Important for ISL where most signs use two hands together.
        """
        if not hands_data:
            return None

        h, w = frame_shape[:2]
        xs = []
        ys = []
        for hand in hands_data:
            for lm in hand.get("landmarks", []):
                xs.append(lm["x"] * w)
                ys.append(lm["y"] * h)

        if not xs or not ys:
            return None

        x_min = max(0, int(min(xs)) - padding)
        y_min = max(0, int(min(ys)) - padding)
        x_max = min(w, int(max(xs)) + padding)
        y_max = min(h, int(max(ys)) + padding)

        # Expand shorter side slightly toward a square crop (matches ViT 224x224)
        box_w = x_max - x_min
        box_h = y_max - y_min
        if box_w <= 0 or box_h <= 0:
            return None

        if box_w < box_h:
            diff = (box_h - box_w) // 2
            x_min = max(0, x_min - diff)
            x_max = min(w, x_max + diff)
        elif box_h < box_w:
            diff = (box_w - box_h) // 2
            y_min = max(0, y_min - diff)
            y_max = min(h, y_max + diff)

        return (x_min, y_min, x_max, y_max)

    def predict_pil(
        self,
        pil_image: Image.Image,
        filter_type: Optional[str] = None,
        top_k: int = 3,
    ) -> Optional[Dict]:
        """Run ViT classification directly on a PIL RGB image."""
        if not self.is_ready or self.model is None or self.processor is None:
            return None

        torch = self._torch
        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]
            probs = torch.softmax(logits, dim=-1)

        id2label = self.model.config.id2label
        candidates = []
        for idx, prob_tensor in enumerate(probs):
            label = str(id2label.get(idx, id2label.get(str(idx), idx)))
            if filter_type == "alphabet" and not (len(label) == 1 and label.isalpha()):
                continue
            if filter_type == "numbers" and not label.isdigit():
                continue
            candidates.append((label, float(prob_tensor.item())))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[1], reverse=True)
        best_label, best_conf = candidates[0]
        return {
            "label": best_label,
            "confidence": best_conf,
            "top_k": candidates[:top_k],
        }

    def predict_from_frame(
        self,
        frame_bgr,
        hands_data: Optional[List[Dict]] = None,
        filter_type: Optional[str] = None,
        padding: int = config.HF_CROP_PADDING,
    ) -> Optional[Dict]:
        """
        Crop the hand region from a raw BGR OpenCV frame and classify with ViT.
        If hands_data is omitted, falls back to classifying the full frame.
        """
        if not self.is_ready or frame_bgr is None:
            return None

        bbox = None
        crop_bgr = frame_bgr
        if hands_data:
            bbox = self.compute_hands_bbox(hands_data, frame_bgr.shape, padding=padding)
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                if x2 > x1 and y2 > y1:
                    crop_bgr = frame_bgr[y1:y2, x1:x2]

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        result = self.predict_pil(pil_img, filter_type=filter_type)
        if result is None:
            return None

        result["bbox"] = bbox
        return result
