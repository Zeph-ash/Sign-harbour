"""
FastAPI Web Server for Indian Sign Language (ISL) Recognition System.
Supports both local server webcam mode and Hugging Face Spaces cloud mode
(per-visitor isolated sessions + browser getUserMedia frame inference).
"""

import base64
import hmac
import io
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

import config
from modules.gesture_recognizer import GESTURE_GUIDE, GestureRecognizer
from modules.hand_detector import HandDetector
from modules.hf_isl_classifier import HFISLClassifier
from modules.logger import SessionLogger
from modules.sentence_former import SentenceFormer
from modules.tts_engine import TTSEngine

try:
    from modules.bis_compliance import (
        CameraSystemSafety,
        ResourceManager,
        SafetyMonitor,
        generate_compliance_report,
        get_compliance_info,
    )
    BIS_COMPLIANCE_AVAILABLE = True
except ImportError:
    BIS_COMPLIANCE_AVAILABLE = False

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_SESSIONS = 200
SESSION_TTL_SECONDS = 3600.0


class ModeRequest(BaseModel):
    mode: str


class LanguageRequest(BaseModel):
    language: str


class SpeakRequest(BaseModel):
    text: Optional[str] = None


@dataclass
class VisitorSession:
    """Isolated per-visitor recognition, buffer, and telemetry state."""

    session_id: str
    gesture_recognizer: GestureRecognizer
    sentence_former: SentenceFormer
    last_seen: float
    current_mode: str = config.MODE_AI_ISL
    current_language: str = "English"
    current_gesture: Optional[str] = None
    current_confidence: float = 0.0
    current_top_k: List[dict] = field(default_factory=list)
    current_source: str = "mediapipe_rules"
    final_output: str = ""
    logs: List[dict] = field(default_factory=list)


def _sanitize_session_id(raw: Optional[str]) -> str:
    cleaned = (raw or "").strip()
    if cleaned and SESSION_ID_RE.match(cleaned):
        return cleaned
    return "default"


class ISLWebService:
    """Thread-safe coordinator for MediaPipe, HF ViT, per-visitor sessions, and camera/TTS."""

    def __init__(
        self,
        hf_classifier: Optional[HFISLClassifier] = None,
        hand_detector: Optional[HandDetector] = None,
        tts_engine: Optional[TTSEngine] = None,
        time_fn: Optional[Callable[[], float]] = None,
        video_capture_factory: Optional[Callable[[int], object]] = None,
        auto_load_hf: bool = True,
        cloud_mode: Optional[bool] = None,
    ):
        self.lock = threading.RLock()
        self._camera_lifecycle_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._camera_stop_event = threading.Event()
        self._time = time_fn or time.time
        self._video_capture_factory = video_capture_factory or cv2.VideoCapture
        self._auto_load_hf = auto_load_hf
        self.cloud_mode = (
            bool(cloud_mode)
            if cloud_mode is not None
            else (
                config.CLOUD_MODE
                or os.getenv("ISL_CLOUD_MODE", "False").lower() in ("true", "1", "t")
                or bool(os.getenv("SPACE_ID", ""))
            )
        )

        self.safety_monitor = SafetyMonitor() if BIS_COMPLIANCE_AVAILABLE else None
        self.resource_manager = ResourceManager() if BIS_COMPLIANCE_AVAILABLE else None
        self.camera_safety = CameraSystemSafety() if BIS_COMPLIANCE_AVAILABLE else None

        self.hand_detector: Optional[HandDetector] = hand_detector
        self.hf_classifier = hf_classifier if hf_classifier is not None else HFISLClassifier()
        self.tts_engine = tts_engine if tts_engine is not None else TTSEngine(
            init_pyttsx=not self.cloud_mode
        )
        self.logger = SessionLogger()

        if self.resource_manager:
            if self.hand_detector is not None:
                self.resource_manager.register("hand_detector", self.hand_detector)
            self.resource_manager.register("tts_engine", self.tts_engine)

        self._sessions: Dict[str, VisitorSession] = {}
        self._default_session = self._create_session("default")
        self._sessions["default"] = self._default_session

        self.is_running = False
        self.camera_active = False
        self.camera_error: Optional[str] = None
        self.cap = None
        self.camera_thread: Optional[threading.Thread] = None

        self.ai_status_text = (
            f"HF ViT Ready ({self.hf_classifier.device.upper()})"
            if self.hf_classifier.is_ready
            else "Loading Hugging Face ViT..."
        )
        self.fps = 0.0

        self.latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self.frame_event = threading.Condition()

    def _create_session(self, session_id: str) -> VisitorSession:
        recognizer = GestureRecognizer(hf_classifier=self.hf_classifier)
        recognizer.set_mode(config.MODE_AI_ISL)
        return VisitorSession(
            session_id=session_id,
            gesture_recognizer=recognizer,
            sentence_former=SentenceFormer(time_fn=self._time),
            last_seen=self._time(),
        )

    def _get_session(self, session_id: Optional[str] = None) -> VisitorSession:
        sid = _sanitize_session_id(session_id)
        now = self._time()
        with self.lock:
            if sid in self._sessions:
                sess = self._sessions[sid]
                sess.last_seen = now
                return sess

            # Evict expired non-default sessions if pool grows
            if len(self._sessions) >= MAX_SESSIONS:
                expired = [
                    k for k, v in self._sessions.items()
                    if k != "default" and (now - v.last_seen) > SESSION_TTL_SECONDS
                ]
                for k in expired:
                    del self._sessions[k]
                if len(self._sessions) >= MAX_SESSIONS:
                    oldest = min(
                        (v for k, v in self._sessions.items() if k != "default"),
                        key=lambda v: v.last_seen,
                        default=None,
                    )
                    if oldest is not None:
                        del self._sessions[oldest.session_id]

            sess = self._create_session(sid)
            self._sessions[sid] = sess
            return sess

    # Backward-compatible properties delegating to the default local session
    @property
    def sentence_former(self) -> SentenceFormer:
        return self._default_session.sentence_former

    @property
    def gesture_recognizer(self) -> GestureRecognizer:
        return self._default_session.gesture_recognizer

    @property
    def current_mode(self) -> str:
        return self._default_session.current_mode

    @property
    def current_language(self) -> str:
        return self._default_session.current_language

    @property
    def current_gesture(self) -> Optional[str]:
        return self._default_session.current_gesture

    @property
    def final_output(self) -> str:
        return self._default_session.final_output

    def _ensure_hand_detector(self) -> HandDetector:
        if self.hand_detector is None:
            self.hand_detector = HandDetector()
            if self.resource_manager:
                self.resource_manager.register("hand_detector", self.hand_detector)
        return self.hand_detector

    def start(self, start_camera: bool = True):
        """Initialize background HF model loading and optional local webcam stream."""
        self.is_running = True
        if self._auto_load_hf and not self.hf_classifier.is_ready:
            self._load_hf_model_async()
        elif self.hf_classifier.is_ready:
            with self.lock:
                self.ai_status_text = f"HF ViT Ready ({self.hf_classifier.device.upper()})"
        if start_camera and not self.cloud_mode:
            self.start_camera()

    def stop(self):
        """Shut down camera, models, and local audit report cleanly."""
        self.is_running = False
        self.stop_camera()

        if self.resource_manager:
            self.resource_manager.release_all()
        else:
            if self.hand_detector is not None:
                self.hand_detector.release()
            self.tts_engine.cleanup()

        if self.safety_monitor and BIS_COMPLIANCE_AVAILABLE and not self.cloud_mode:
            try:
                report = generate_compliance_report()
                report_path = os.path.join(config.LOGS_DIR, "compliance_report.txt")
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(report)
            except Exception:
                pass

    def _load_hf_model_async(self):
        def on_ready(device):
            with self.lock:
                self.ai_status_text = f"HF ViT Ready ({device.upper()})"
            if self.safety_monitor:
                self.safety_monitor.report_info(
                    "HFISLClassifier",
                    f"Loaded {config.HF_ISL_MODEL_ID} on {device}",
                )

        def on_error(err):
            with self.lock:
                self.ai_status_text = "Rule Fallback (Model Unavailable)"
            if self.safety_monitor:
                self.safety_monitor.report_error(
                    "HFISLClassifier",
                    Exception(f"Failed to load HF model: {err}"),
                    recoverable=True,
                )

        self.hf_classifier.load_async(on_ready=on_ready, on_error=on_error)

    def start_camera(self) -> bool:
        """Open local server webcam and start a single worker loop (race-safe)."""
        if self.cloud_mode:
            return False

        with self._camera_lifecycle_lock:
            if self.camera_thread is not None and self.camera_thread.is_alive():
                return True

            with self.lock:
                self.camera_error = None

            self._ensure_hand_detector()
            cap = self._video_capture_factory(config.CAMERA_INDEX)
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
            except Exception:
                pass

            if self.camera_safety:
                is_valid, status_msg = self.camera_safety.validate_camera_initialization(cap)
                if not is_valid:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    with self.lock:
                        self.camera_active = False
                        self.camera_error = status_msg
                    return False

            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                with self.lock:
                    self.camera_active = False
                    self.camera_error = "Webcam not detected or busy"
                return False

            self._camera_stop_event.clear()
            with self.lock:
                self.cap = cap
                self.camera_active = True
                self.camera_error = None

            thread = threading.Thread(target=self._camera_loop, args=(cap,), daemon=True)
            self.camera_thread = thread
            thread.start()
            return True

    def stop_camera(self):
        """Stop webcam worker first, wait boundedly for exit, then release capture."""
        with self._camera_lifecycle_lock:
            self._camera_stop_event.set()
            with self.lock:
                self.camera_active = False
                cap = self.cap
                self.cap = None
                self.fps = 0.0
            thread = self.camera_thread

            with self.frame_event:
                self.frame_event.notify_all()

            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=2.0)

            if thread is None or not thread.is_alive():
                self.camera_thread = None

            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def _camera_loop(self, cap):
        frame_count = 0
        last_hands_data = None
        last_recognition = None
        fps_start = self._time()
        fps_frames = 0
        consecutive_failures = 0
        session = self._default_session

        try:
            while self.is_running and not self._camera_stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    consecutive_failures += 1
                    with self.lock:
                        timeout_res = session.sentence_former.check_timeout()
                        if timeout_res and timeout_res.get("completed"):
                            self._finalize_recording_locked(session, timeout_res.get("sentence", ""))
                    if consecutive_failures >= 30:
                        with self.lock:
                            self.camera_error = "Camera disconnected or stopped returning frames"
                            self.camera_active = False
                        break
                    time.sleep(0.02)
                    continue

                consecutive_failures = 0
                frame_count += 1
                fps_frames += 1
                now = self._time()
                if now - fps_start >= 1.0:
                    with self.lock:
                        self.fps = round(fps_frames / (now - fps_start), 1)
                    fps_start = now
                    fps_frames = 0

                frame = cv2.flip(frame, 1)
                raw_frame = frame.copy()

                if self.camera_safety and frame_count % 15 == 1:
                    self.camera_safety.validate_frame(raw_frame)

                detector = self._ensure_hand_detector()
                if frame_count % config.FRAME_SKIP == 0:
                    with self._detector_lock:
                        result = detector.detect(frame)
                    last_hands_data = result["hands"]
                    display_frame = result["frame"]
                else:
                    display_frame = frame
                    if last_hands_data:
                        for hand in last_hands_data:
                            detector._draw_landmarks(
                                display_frame, hand["landmarks"], hand["features"]
                            )

                if last_hands_data:
                    with self.lock:
                        mode = session.current_mode
                        ai_ready = self.hf_classifier.is_ready

                    is_ai_mode = ai_ready and mode in ("ai_isl", "alphabet", "numbers")
                    should_infer = (
                        not is_ai_mode
                        or last_recognition is None
                        or (frame_count % config.HF_INFERENCE_INTERVAL == 0)
                    )

                    if should_infer:
                        last_recognition = session.gesture_recognizer.recognize(
                            last_hands_data, raw_frame=raw_frame
                        )

                    rec = last_recognition or {}
                    gesture = rec.get("gesture")
                    confidence = float(rec.get("confidence") or 0.0)
                    bbox = rec.get("bbox")
                    top_k = rec.get("top_k") or []
                    source = rec.get("source") or "mediapipe_rules"

                    if bbox:
                        x1, y1, x2, y2 = bbox
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (124, 92, 255), 2)
                        if gesture:
                            cv2.putText(
                                display_frame,
                                f"ViT-ISL: {gesture} ({confidence:.0%})",
                                (x1, max(26, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.72,
                                (124, 92, 255),
                                2,
                            )

                    with self.lock:
                        session.current_gesture = gesture
                        session.current_confidence = confidence
                        session.current_top_k = [
                            {"label": lbl, "confidence": round(float(score), 4)}
                            for lbl, score in top_k
                        ]
                        session.current_source = source

                        if session.sentence_former.is_recording:
                            if gesture:
                                rec_result = session.sentence_former.add_gesture(
                                    gesture, confidence, session.current_mode
                                )
                            else:
                                rec_result = session.sentence_former.notify_no_gesture()
                            if rec_result.get("completed"):
                                self._finalize_recording_locked(session, rec_result.get("sentence", ""))
                else:
                    last_recognition = None
                    with self.lock:
                        session.current_gesture = None
                        session.current_confidence = 0.0
                        session.current_top_k = []
                        if session.sentence_former.is_recording:
                            rec_result = session.sentence_former.notify_no_gesture()
                            if rec_result.get("completed"):
                                self._finalize_recording_locked(session, rec_result.get("sentence", ""))

                ok, buffer = cv2.imencode(".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    with self.frame_event:
                        self.latest_jpeg = buffer.tobytes()
                        self._frame_seq += 1
                        self.frame_event.notify_all()

                time.sleep(0.005)
        finally:
            with self.frame_event:
                self.frame_event.notify_all()

    def _record_log_locked(
        self,
        session: VisitorSession,
        mode: str,
        gestures: List[str],
        output: str,
        confidence: float,
    ):
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "language": session.current_language,
            "gestures": ",".join(gestures),
            "output": output,
            "confidence": round(float(confidence), 2),
        }
        session.logs.append(entry)
        if len(session.logs) > 20:
            session.logs.pop(0)

        if not self.cloud_mode:
            self.logger.log_recognition(
                mode=mode,
                language=session.current_language,
                gestures=gestures,
                output=output,
                confidence=confidence,
            )

    def _finalize_recording_locked(self, session: VisitorSession, sentence: str, auto_speak: bool = True):
        if sentence:
            session.final_output = sentence
            self._record_log_locked(
                session=session,
                mode=session.current_mode,
                gestures=session.sentence_former.confirmed_gestures,
                output=sentence,
                confidence=session.current_confidence,
            )
            if auto_speak and not self.cloud_mode:
                self.tts_engine.speak(sentence, language=session.current_language)

    def set_mode(self, mode: str, session_id: Optional[str] = None):
        valid = {config.MODE_AI_ISL, config.MODE_ALPHABET, config.MODE_NUMBERS, config.MODE_SENTENCE}
        if mode not in valid:
            raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
        session = self._get_session(session_id)
        with self.lock:
            session.current_mode = mode
            session.gesture_recognizer.set_mode(mode)
            session.sentence_former.clear()
            session.current_gesture = None
            session.current_confidence = 0.0
            session.current_top_k = []

    def set_language(self, language: str, session_id: Optional[str] = None):
        if language not in config.LANGUAGES:
            raise HTTPException(status_code=400, detail=f"Unsupported language: {language}")
        session = self._get_session(session_id)
        with self.lock:
            session.current_language = language
            if not self.cloud_mode:
                self.tts_engine.set_language(language)

    def toggle_recording(self, session_id: Optional[str] = None):
        session = self._get_session(session_id)
        with self.lock:
            if session.sentence_former.is_recording:
                sentence = session.sentence_former.stop_recording()
                self._finalize_recording_locked(session, sentence)
            else:
                session.sentence_former.start_recording()
                session.final_output = ""

    def clear_output(self, session_id: Optional[str] = None):
        session = self._get_session(session_id)
        with self.lock:
            session.sentence_former.clear()
            session.final_output = ""
            session.current_gesture = None
            session.current_confidence = 0.0
            session.current_top_k = []

    def undo_last(self, session_id: Optional[str] = None) -> Optional[str]:
        session = self._get_session(session_id)
        with self.lock:
            removed = session.sentence_former.undo_last()
            if removed is not None and not session.sentence_former.is_recording:
                session.final_output = session.sentence_former.last_completed_sentence
            return removed

    def speak(self, text: Optional[str] = None, session_id: Optional[str] = None) -> dict:
        session = self._get_session(session_id)
        with self.lock:
            target = (text or session.final_output or session.current_gesture or "").strip()
            lang = session.current_language

        if not target:
            return {
                "spoken": "",
                "translated_text": "",
                "translation_used": False,
                "status": "empty",
                "engine": "none",
                "played_by": "none",
                "fallback_recommended": False,
                "error": "Nothing to speak yet.",
            }

        if self.cloud_mode:
            lang_code = config.LANGUAGES.get(lang, "en")
            if hasattr(self.tts_engine, "translate_with_status"):
                translated_text, translation_used = self.tts_engine.translate_with_status(target, lang_code)
            else:
                translated_text, translation_used = target, (lang_code == "en")
            effective_lang = lang_code if translation_used else "en"
            return {
                "spoken": target,
                "translated_text": translated_text,
                "translation_used": translation_used,
                "language": effective_lang,
                "status": "cloud_client_tts",
                "engine": "browser",
                "played_by": "none",
                "fallback_recommended": True,
                "error": None,
            }

        tts_res = self.tts_engine.speak(target, language=lang)
        status = tts_res.get("status", "error")
        played_by_backend = status == "started"

        return {
            "spoken": tts_res.get("spoken", target),
            "translated_text": tts_res.get("translated_text", target),
            "translation_used": bool(tts_res.get("translation_used", True)),
            "language": tts_res.get("language", "en"),
            "status": status,
            "engine": tts_res.get("engine", "none"),
            "played_by": "backend" if played_by_backend else "none",
            "fallback_recommended": status in ("unavailable", "error"),
            "error": tts_res.get("error"),
        }

    def validate_and_decode_image(self, image_bytes: bytes) -> np.ndarray:
        """Validate decoded image dimensions, pixel count, and convert safely to BGR ndarray."""
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        prev_max_pixels = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS
        try:
            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                width, height = pil_img.size
                if width <= 0 or height <= 0:
                    raise HTTPException(status_code=400, detail="Invalid image dimensions")
                if width > config.MAX_IMAGE_WIDTH or height > config.MAX_IMAGE_HEIGHT:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Image dimensions {width}x{height} exceed maximum "
                            f"{config.MAX_IMAGE_WIDTH}x{config.MAX_IMAGE_HEIGHT}"
                        ),
                    )
                if width * height > config.MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Image pixel count exceeds {config.MAX_IMAGE_PIXELS} limit",
                    )
                pil_img.verify()

            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                rgb = pil_img.convert("RGB")
                frame = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        except HTTPException:
            raise
        except Image.DecompressionBombError:
            raise HTTPException(
                status_code=413,
                detail=f"Image pixel count exceeds {config.MAX_IMAGE_PIXELS} limit",
            )
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid or unsupported image file")
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max_pixels

        if frame is None or frame.size == 0:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file")
        return frame

    def predict_browser_frame(self, image_bytes: bytes, session_id: Optional[str] = None) -> dict:
        """Process a single webcam frame uploaded from a visitor's browser getUserMedia."""
        session = self._get_session(session_id)
        frame = self.validate_and_decode_image(image_bytes)
        raw_frame = frame.copy()

        detector = self._ensure_hand_detector()
        with self._detector_lock:
            try:
                detection = detector.detect(frame, smooth=False)
            except TypeError:
                detection = detector.detect(frame)

        hands = detection.get("hands", [])
        h, w = raw_frame.shape[:2]

        if hands:
            rec = session.gesture_recognizer.recognize(hands, raw_frame=raw_frame)
            gesture = rec.get("gesture")
            confidence = float(rec.get("confidence") or 0.0)
            bbox = rec.get("bbox")
            top_k = rec.get("top_k") or []
            source = rec.get("source") or "mediapipe_rules"

            with self.lock:
                session.current_gesture = gesture
                session.current_confidence = confidence
                session.current_top_k = [
                    {"label": lbl, "confidence": round(float(score), 4)}
                    for lbl, score in top_k
                ]
                session.current_source = source

                if session.sentence_former.is_recording:
                    if gesture:
                        rec_result = session.sentence_former.add_gesture(
                            gesture, confidence, session.current_mode
                        )
                    else:
                        rec_result = session.sentence_former.notify_no_gesture()
                    if rec_result.get("completed"):
                        self._finalize_recording_locked(
                            session,
                            rec_result.get("sentence", ""),
                            auto_speak=False,
                        )
        else:
            gesture = None
            confidence = 0.0
            bbox = None
            top_k = []
            source = "mediapipe_rules"
            with self.lock:
                session.current_gesture = None
                session.current_confidence = 0.0
                session.current_top_k = []
                if session.sentence_former.is_recording:
                    rec_result = session.sentence_former.notify_no_gesture()
                    if rec_result.get("completed"):
                        self._finalize_recording_locked(
                            session,
                            rec_result.get("sentence", ""),
                            auto_speak=False,
                        )

        serialized_hands = [
            {
                "label": hand.get("label", "Right"),
                "landmarks": [
                    {"x": round(float(lm["x"]), 4), "y": round(float(lm["y"]), 4)}
                    for lm in hand.get("landmarks", [])
                ],
                "finger_states": (hand.get("features") or {}).get("finger_states", {}),
            }
            for hand in hands
        ]

        return {
            "gesture": gesture,
            "confidence": round(confidence, 4),
            "bbox": list(bbox) if bbox else None,
            "frame_size": [w, h],
            "hands": serialized_hands,
            "top_k": [
                {"label": lbl, "confidence": round(float(score), 4)}
                for lbl, score in top_k
            ],
            "source": source,
            "state": self.get_state(session.session_id),
        }

    def predict_uploaded_image(self, image_bytes: bytes, session_id: Optional[str] = None) -> dict:
        session = self._get_session(session_id)
        if self.hf_classifier.is_loading:
            raise HTTPException(
                status_code=503,
                detail="Pretrained ISL model is still loading. Please retry shortly.",
                headers={"Retry-After": "2"},
            )
        if not self.hf_classifier.is_ready:
            if self.hf_classifier.load_error:
                raise HTTPException(
                    status_code=503,
                    detail=f"Pretrained ISL model unavailable: {self.hf_classifier.load_error}",
                )
            if self._auto_load_hf:
                self._load_hf_model_async()
            raise HTTPException(
                status_code=503,
                detail="Pretrained ISL model is initializing. Please retry in a moment.",
                headers={"Retry-After": "2"},
            )

        frame = self.validate_and_decode_image(image_bytes)
        annotated = frame.copy()
        detector = self._ensure_hand_detector()
        with self._detector_lock:
            try:
                detection = detector.detect(annotated, smooth=False)
            except TypeError:
                detection = detector.detect(annotated)
        hands = detection.get("hands", [])

        with self.lock:
            mode = session.current_mode

        filter_type = None
        if mode == config.MODE_ALPHABET:
            filter_type = "alphabet"
        elif mode == config.MODE_NUMBERS:
            filter_type = "numbers"

        pred = self.hf_classifier.predict_from_frame(frame, hands_data=hands, filter_type=filter_type)
        if not pred:
            raise HTTPException(status_code=422, detail="Could not classify image")

        hands_detected = len(hands)
        reliable = hands_detected > 0
        warning = (
            None
            if reliable
            else "No hands detected by MediaPipe; full-frame prediction on non-hand photos is unreliable."
        )

        bbox = pred.get("bbox")
        if bbox:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (124, 92, 255), 3)
            cv2.putText(
                annotated,
                f"ViT-ISL: {pred['label']} ({pred['confidence']:.0%})",
                (x1, max(30, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (124, 92, 255),
                2,
            )

        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

        with self.lock:
            if reliable:
                session.final_output = pred["label"]
            self._record_log_locked(
                session=session,
                mode=f"{mode}:image",
                gestures=[pred["label"]],
                output=pred["label"] if reliable else f"{pred['label']} (no hand detected)",
                confidence=pred["confidence"],
            )

        return {
            "label": pred["label"],
            "confidence": round(float(pred["confidence"]), 4),
            "hands_detected": hands_detected,
            "reliable": reliable,
            "warning": warning,
            "top_k": [
                {"label": lbl, "confidence": round(float(score), 4)}
                for lbl, score in pred["top_k"]
            ],
            "preview_data_url": f"data:image/jpeg;base64,{preview_b64}" if preview_b64 else None,
        }

    def get_state(self, session_id: Optional[str] = None) -> dict:
        session = self._get_session(session_id)
        with self.lock:
            timeout_res = session.sentence_former.check_timeout()
            if timeout_res and timeout_res.get("completed"):
                self._finalize_recording_locked(session, timeout_res.get("sentence", ""))

            progress = session.sentence_former.get_recording_progress()
            logs = (
                list(reversed(session.logs[-12:]))
                if (self.cloud_mode or session.session_id != "default")
                else self.logger.get_recent_entries(12)[::-1]
            )
            return {
                "cloud_mode": self.cloud_mode,
                "ai_ready": self.hf_classifier.is_ready,
                "ai_loading": self.hf_classifier.is_loading,
                "ai_error": self.hf_classifier.load_error,
                "ai_status": self.ai_status_text,
                "model_id": config.HF_ISL_MODEL_ID,
                "device": self.hf_classifier.device,
                "camera_active": self.camera_active,
                "camera_error": self.camera_error,
                "fps": self.fps,
                "mode": session.current_mode,
                "language": session.current_language,
                "current_gesture": session.current_gesture,
                "confidence": round(session.current_confidence, 4),
                "top_k": session.current_top_k,
                "source": session.current_source,
                "is_recording": progress["is_recording"],
                "elapsed_time": round(progress["elapsed"], 2),
                "buffer_duration": session.sentence_former.buffer_duration,
                "progress": round(progress["progress"], 4),
                "confirmed_gestures": list(session.sentence_former.confirmed_gestures),
                "final_output": session.final_output,
                "logs": logs,
                "guide": GESTURE_GUIDE,
                "auth_required": bool(os.getenv("ISL_API_TOKEN", config.ISL_API_TOKEN).strip()),
                "upload_limits": {
                    "max_bytes": config.MAX_UPLOAD_BYTES,
                    "max_width": config.MAX_IMAGE_WIDTH,
                    "max_height": config.MAX_IMAGE_HEIGHT,
                },
            }


async def _read_bounded_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file incrementally and abort immediately if max_bytes is exceeded."""
    chunks = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_image_upload_header(file: UploadFile) -> None:
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    ext = os.path.splitext(file.filename or "")[1].lower()
    if content_type in ALLOWED_IMAGE_CONTENT_TYPES:
        return
    if content_type in ("", "application/octet-stream") and ext in ALLOWED_IMAGE_EXTENSIONS:
        return
    raise HTTPException(
        status_code=415,
        detail="Unsupported file type. Upload a JPEG, PNG, WEBP, or BMP image.",
    )


def _require_api_token(
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    expected = os.getenv("ISL_API_TOKEN", config.ISL_API_TOKEN).strip()
    if not expected:
        return
    provided = (x_api_token or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


def create_app(
    start_camera_on_boot: bool = True,
    auto_load_hf: bool = True,
    hf_classifier: Optional[HFISLClassifier] = None,
    hand_detector: Optional[HandDetector] = None,
    tts_engine: Optional[TTSEngine] = None,
    time_fn: Optional[Callable[[], float]] = None,
    video_capture_factory: Optional[Callable[[int], object]] = None,
    cloud_mode: Optional[bool] = None,
) -> FastAPI:
    service = ISLWebService(
        hf_classifier=hf_classifier,
        hand_detector=hand_detector,
        tts_engine=tts_engine,
        time_fn=time_fn,
        video_capture_factory=video_capture_factory,
        auto_load_hf=auto_load_hf,
        cloud_mode=cloud_mode,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.start(start_camera=start_camera_on_boot)
        yield
        service.stop()

    app = FastAPI(title=config.APP_NAME, version=config.APP_VERSION, lifespan=lifespan)
    app.state.isl_service = service

    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/state")
    def get_state(x_session_id: Optional[str] = Header(default=None)):
        return service.get_state(session_id=x_session_id)

    @app.get("/api/health")
    def get_health():
        compliance = get_compliance_info() if BIS_COMPLIANCE_AVAILABLE else {"available": False}
        return {
            "status": "operational",
            "app": config.APP_NAME,
            "version": config.APP_VERSION,
            "cloud_mode": service.cloud_mode,
            "model_id": config.HF_ISL_MODEL_ID,
            "ai_ready": service.hf_classifier.is_ready,
            "bis_compliance": compliance,
        }

    @app.get("/api/video_feed")
    def video_feed():
        def frame_generator():
            last_seq = -1
            while service.is_running and service.camera_active:
                with service.frame_event:
                    if service._frame_seq == last_seq:
                        service.frame_event.wait(timeout=0.5)
                    if service._frame_seq != last_seq and service.latest_jpeg:
                        last_seq = service._frame_seq
                        jpg = service.latest_jpeg
                    else:
                        jpg = None
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                else:
                    time.sleep(0.02)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.post("/api/mode", dependencies=[Depends(_require_api_token)])
    def set_mode(req: ModeRequest, x_session_id: Optional[str] = Header(default=None)):
        service.set_mode(req.mode, session_id=x_session_id)
        return service.get_state(session_id=x_session_id)

    @app.post("/api/language", dependencies=[Depends(_require_api_token)])
    def set_language(req: LanguageRequest, x_session_id: Optional[str] = Header(default=None)):
        service.set_language(req.language, session_id=x_session_id)
        return service.get_state(session_id=x_session_id)

    @app.post("/api/record/toggle", dependencies=[Depends(_require_api_token)])
    def toggle_recording(x_session_id: Optional[str] = Header(default=None)):
        service.toggle_recording(session_id=x_session_id)
        return service.get_state(session_id=x_session_id)

    @app.post("/api/clear", dependencies=[Depends(_require_api_token)])
    def clear_output(x_session_id: Optional[str] = Header(default=None)):
        service.clear_output(session_id=x_session_id)
        return service.get_state(session_id=x_session_id)

    @app.post("/api/undo", dependencies=[Depends(_require_api_token)])
    def undo_last(x_session_id: Optional[str] = Header(default=None)):
        service.undo_last(session_id=x_session_id)
        return service.get_state(session_id=x_session_id)

    @app.post("/api/speak", dependencies=[Depends(_require_api_token)])
    def speak_output(req: SpeakRequest, x_session_id: Optional[str] = Header(default=None)):
        return service.speak(req.text, session_id=x_session_id)

    @app.post("/api/camera/toggle", dependencies=[Depends(_require_api_token)])
    def toggle_camera(x_session_id: Optional[str] = Header(default=None)):
        if service.camera_active:
            service.stop_camera()
        else:
            service.start_camera()
        return service.get_state(session_id=x_session_id)

    @app.post("/api/predict-frame", dependencies=[Depends(_require_api_token)])
    async def predict_frame(
        file: UploadFile = File(...),
        x_session_id: Optional[str] = Header(default=None),
    ):
        _validate_image_upload_header(file)
        content = await _read_bounded_upload(file, config.MAX_UPLOAD_BYTES)
        if not content:
            raise HTTPException(status_code=400, detail="Empty frame uploaded")
        return service.predict_browser_frame(content, session_id=x_session_id)

    @app.post("/api/predict-image", dependencies=[Depends(_require_api_token)])
    async def predict_image(
        file: UploadFile = File(...),
        x_session_id: Optional[str] = Header(default=None),
    ):
        _validate_image_upload_header(file)
        content = await _read_bounded_upload(file, config.MAX_UPLOAD_BYTES)
        if not content:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        return service.predict_uploaded_image(content, session_id=x_session_id)

    return app


app = create_app(start_camera_on_boot=True)
