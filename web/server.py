"""
FastAPI Web Server for Indian Sign Language (ISL) Recognition System.
Streams live MediaPipe + Hugging Face ViT inference to a DevHarbour-inspired web UI.
"""

import base64
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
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


class ModeRequest(BaseModel):
    mode: str


class LanguageRequest(BaseModel):
    language: str


class SpeakRequest(BaseModel):
    text: Optional[str] = None


class ISLWebService:
    """Thread-safe coordinator for camera capture, MediaPipe, HF ViT, TTS, and logging."""

    def __init__(self):
        self.lock = threading.Lock()
        self.safety_monitor = SafetyMonitor() if BIS_COMPLIANCE_AVAILABLE else None
        self.resource_manager = ResourceManager() if BIS_COMPLIANCE_AVAILABLE else None
        self.camera_safety = CameraSystemSafety() if BIS_COMPLIANCE_AVAILABLE else None

        self.hand_detector: Optional[HandDetector] = None
        self.hf_classifier = HFISLClassifier()
        self.gesture_recognizer = GestureRecognizer(hf_classifier=self.hf_classifier)
        self.gesture_recognizer.set_mode(config.MODE_AI_ISL)
        self.sentence_former = SentenceFormer()
        self.tts_engine = TTSEngine()
        self.logger = SessionLogger()

        if self.resource_manager:
            self.resource_manager.register("tts_engine", self.tts_engine)

        self.is_running = False
        self.camera_active = False
        self.camera_error: Optional[str] = None
        self.cap = None
        self.camera_thread: Optional[threading.Thread] = None

        self.current_mode = config.MODE_AI_ISL
        self.current_language = "English"
        self.current_gesture: Optional[str] = None
        self.current_confidence: float = 0.0
        self.current_top_k = []
        self.current_source = "mediapipe_rules"
        self.final_output = ""
        self.ai_status_text = "Loading Hugging Face ViT..."
        self.fps = 0.0

        self.latest_jpeg: Optional[bytes] = None
        self.frame_event = threading.Condition()

    def _ensure_hand_detector(self) -> HandDetector:
        if self.hand_detector is None:
            self.hand_detector = HandDetector()
            if self.resource_manager:
                self.resource_manager.register("hand_detector", self.hand_detector)
        return self.hand_detector

    def start(self, start_camera: bool = True):
        """Initialize background HF model loading and optional webcam stream."""
        self.is_running = True
        self._ensure_hand_detector()
        self._load_hf_model_async()
        if start_camera:
            self.start_camera()

    def stop(self):
        """Shut down camera, models, and generate compliance report."""
        self.is_running = False
        self.stop_camera()

        if self.resource_manager:
            self.resource_manager.release_all()
        else:
            if self.hand_detector is not None:
                self.hand_detector.release()
            self.tts_engine.cleanup()

        if self.safety_monitor and BIS_COMPLIANCE_AVAILABLE:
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
                self.ai_status_text = "Rule Fallback (Offline)"
            if self.safety_monitor:
                self.safety_monitor.report_error(
                    "HFISLClassifier",
                    Exception(f"Failed to load HF model: {err}"),
                    recoverable=True,
                )

        self.hf_classifier.load_async(on_ready=on_ready, on_error=on_error)

    def start_camera(self) -> bool:
        """Open webcam and start inference loop."""
        with self.lock:
            if self.camera_active:
                return True
            self.camera_error = None

        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

        if self.camera_safety:
            is_valid, status_msg = self.camera_safety.validate_camera_initialization(cap)
            if not is_valid:
                cap.release()
                with self.lock:
                    self.camera_active = False
                    self.camera_error = status_msg
                return False

        if not cap.isOpened():
            cap.release()
            with self.lock:
                self.camera_active = False
                self.camera_error = "Webcam not detected or busy"
            return False

        with self.lock:
            self.cap = cap
            self.camera_active = True
            self.camera_error = None

        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        return True

    def stop_camera(self):
        """Stop webcam capture cleanly."""
        with self.lock:
            self.camera_active = False
            cap = self.cap
            self.cap = None

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _camera_loop(self):
        frame_count = 0
        last_hands_data = None
        last_recognition = None
        fps_start = time.time()
        fps_frames = 0

        while self.is_running and self.camera_active:
            cap = self.cap
            if cap is None:
                break

            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            frame_count += 1
            fps_frames += 1
            now = time.time()
            if now - fps_start >= 1.0:
                with self.lock:
                    self.fps = round(fps_frames / (now - fps_start), 1)
                fps_start = now
                fps_frames = 0

            frame = cv2.flip(frame, 1)
            raw_frame = frame.copy()

            if frame_count % config.FRAME_SKIP == 0:
                result = self.hand_detector.detect(frame)
                last_hands_data = result["hands"]
                display_frame = result["frame"]
            else:
                display_frame = frame
                if last_hands_data:
                    for hand in last_hands_data:
                        self.hand_detector._draw_landmarks(
                            display_frame, hand["landmarks"], hand["features"]
                        )

            if last_hands_data:
                with self.lock:
                    mode = self.current_mode
                    ai_ready = self.hf_classifier.is_ready

                is_ai_mode = ai_ready and mode in ("ai_isl", "alphabet", "numbers")
                should_infer = (
                    not is_ai_mode
                    or last_recognition is None
                    or (frame_count % config.HF_INFERENCE_INTERVAL == 0)
                )

                if should_infer:
                    last_recognition = self.gesture_recognizer.recognize(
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
                    self.current_gesture = gesture
                    self.current_confidence = confidence
                    self.current_top_k = [
                        {"label": lbl, "confidence": round(float(score), 4)}
                        for lbl, score in top_k
                    ]
                    self.current_source = source

                    if gesture and self.sentence_former.is_recording:
                        rec_result = self.sentence_former.add_gesture(
                            gesture, confidence, self.current_mode
                        )
                        if rec_result.get("completed"):
                            self._finalize_recording_locked(rec_result.get("sentence", ""))
            else:
                last_recognition = None
                with self.lock:
                    self.current_gesture = None
                    self.current_confidence = 0.0
                    self.current_top_k = []

            ok, buffer = cv2.imencode(".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                with self.frame_event:
                    self.latest_jpeg = buffer.tobytes()
                    self.frame_event.notify_all()

            time.sleep(0.005)

    def _finalize_recording_locked(self, sentence: str):
        if sentence:
            self.final_output = sentence
            self.logger.log_recognition(
                mode=self.current_mode,
                language=self.current_language,
                gestures=self.sentence_former.confirmed_gestures,
                output=sentence,
                confidence=self.current_confidence,
            )
            self.tts_engine.speak(sentence)

    def set_mode(self, mode: str):
        valid = {config.MODE_AI_ISL, config.MODE_ALPHABET, config.MODE_NUMBERS, config.MODE_SENTENCE}
        if mode not in valid:
            raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
        with self.lock:
            self.current_mode = mode
            self.gesture_recognizer.set_mode(mode)
            self.sentence_former.clear()
            self.current_gesture = None
            self.current_confidence = 0.0
            self.current_top_k = []

    def set_language(self, language: str):
        if language not in config.LANGUAGES:
            raise HTTPException(status_code=400, detail=f"Unsupported language: {language}")
        with self.lock:
            self.current_language = language
            self.tts_engine.set_language(language)

    def toggle_recording(self):
        with self.lock:
            if self.sentence_former.is_recording:
                sentence = self.sentence_former.stop_recording()
                self._finalize_recording_locked(sentence)
            else:
                self.sentence_former.start_recording()
                self.final_output = ""

    def clear_output(self):
        with self.lock:
            self.sentence_former.clear()
            self.final_output = ""
            self.current_gesture = None
            self.current_confidence = 0.0
            self.current_top_k = []

    def speak(self, text: Optional[str] = None) -> str:
        with self.lock:
            target = (text or self.final_output or self.current_gesture or "").strip()
        if target:
            self.tts_engine.speak(target)
        return target

    def predict_uploaded_image(self, image_bytes: bytes) -> dict:
        if not self.hf_classifier.is_ready:
            loaded = self.hf_classifier.load()
            if not loaded:
                raise HTTPException(
                    status_code=503,
                    detail=f"Hugging Face model unavailable: {self.hf_classifier.load_error}",
                )

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file")

        annotated = frame.copy()
        detection = self._ensure_hand_detector().detect(annotated)
        hands = detection.get("hands", [])

        with self.lock:
            mode = self.current_mode

        filter_type = None
        if mode == config.MODE_ALPHABET:
            filter_type = "alphabet"
        elif mode == config.MODE_NUMBERS:
            filter_type = "numbers"

        pred = self.hf_classifier.predict_from_frame(frame, hands_data=hands, filter_type=filter_type)
        if not pred:
            raise HTTPException(status_code=422, detail="Could not classify image")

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
            self.final_output = pred["label"]
            self.logger.log_recognition(
                mode=f"{mode}:image",
                language=self.current_language,
                gestures=[pred["label"]],
                output=pred["label"],
                confidence=pred["confidence"],
            )

        return {
            "label": pred["label"],
            "confidence": round(pred["confidence"], 4),
            "hands_detected": len(hands),
            "top_k": [
                {"label": lbl, "confidence": round(float(score), 4)}
                for lbl, score in pred["top_k"]
            ],
            "preview_data_url": f"data:image/jpeg;base64,{preview_b64}" if preview_b64 else None,
        }

    def get_state(self) -> dict:
        with self.lock:
            progress = self.sentence_former.get_recording_progress()
            return {
                "ai_ready": self.hf_classifier.is_ready,
                "ai_loading": self.hf_classifier.is_loading,
                "ai_status": self.ai_status_text,
                "model_id": config.HF_ISL_MODEL_ID,
                "device": self.hf_classifier.device,
                "camera_active": self.camera_active,
                "camera_error": self.camera_error,
                "fps": self.fps,
                "mode": self.current_mode,
                "language": self.current_language,
                "current_gesture": self.current_gesture,
                "confidence": round(self.current_confidence, 4),
                "top_k": self.current_top_k,
                "source": self.current_source,
                "is_recording": progress["is_recording"],
                "elapsed_time": round(progress["elapsed"], 2),
                "buffer_duration": self.sentence_former.buffer_duration,
                "progress": round(progress["progress"], 4),
                "confirmed_gestures": list(self.sentence_former.confirmed_gestures),
                "final_output": self.final_output,
                "logs": self.logger.get_recent_entries(12)[::-1],
                "guide": GESTURE_GUIDE,
            }


def create_app(start_camera_on_boot: bool = True) -> FastAPI:
    service = ISLWebService()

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
    def get_state():
        return service.get_state()

    @app.get("/api/health")
    def get_health():
        compliance = get_compliance_info() if BIS_COMPLIANCE_AVAILABLE else {"available": False}
        return {
            "status": "operational",
            "app": config.APP_NAME,
            "version": config.APP_VERSION,
            "model_id": config.HF_ISL_MODEL_ID,
            "ai_ready": service.hf_classifier.is_ready,
            "bis_compliance": compliance,
        }

    @app.get("/api/video_feed")
    def video_feed():
        def frame_generator():
            while service.is_running and service.camera_active:
                with service.frame_event:
                    service.frame_event.wait(timeout=0.5)
                    jpg = service.latest_jpeg
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                else:
                    time.sleep(0.05)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.post("/api/mode")
    def set_mode(req: ModeRequest):
        service.set_mode(req.mode)
        return service.get_state()

    @app.post("/api/language")
    def set_language(req: LanguageRequest):
        service.set_language(req.language)
        return service.get_state()

    @app.post("/api/record/toggle")
    def toggle_recording():
        service.toggle_recording()
        return service.get_state()

    @app.post("/api/clear")
    def clear_output():
        service.clear_output()
        return service.get_state()

    @app.post("/api/speak")
    def speak_output(req: SpeakRequest):
        spoken = service.speak(req.text)
        return {"spoken": spoken}

    @app.post("/api/camera/toggle")
    def toggle_camera():
        if service.camera_active:
            service.stop_camera()
        else:
            service.start_camera()
        return service.get_state()

    @app.post("/api/predict-image")
    async def predict_image(file: UploadFile = File(...)):
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        return service.predict_uploaded_image(content)

    return app


app = create_app(start_camera_on_boot=True)
