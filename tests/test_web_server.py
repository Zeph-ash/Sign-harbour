"""
Deterministic offline tests for FastAPI web studio, upload validation,
speak contract, camera lifecycle, timeout handling, auth guard, and secret hygiene.
"""

import io
import os
import re
import time
import unittest
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import config
from main import validate_bind_options
from modules.hf_isl_classifier import HFISLClassifier
from web.server import ISLWebService, create_app


class FakeClock:
    def __init__(self, initial=1000.0):
        self.now = float(initial)

    def __call__(self):
        return self.now

    def advance(self, seconds: float):
        self.now += seconds


class FakeHandDetector:
    def __init__(self, hands_to_return=None):
        self.hands_to_return = hands_to_return if hands_to_return is not None else [
            {
                "label": "Right",
                "confidence": 0.95,
                "landmarks": [
                    {"x": 0.3, "y": 0.3, "z": 0.0},
                    {"x": 0.7, "y": 0.7, "z": 0.0},
                ],
                "features": {
                    "finger_states": {
                        "thumb": True,
                        "index": True,
                        "middle": False,
                        "ring": False,
                        "pinky": False,
                    },
                    "palm_center": (0.5, 0.5),
                    "hand_openness": 0.2,
                    "wrist": (0.5, 0.8),
                    "fingertips": {"thumb": (0.3, 0.5), "index": (0.5, 0.3)},
                },
            }
        ]
        self.released = False

    def detect(self, frame):
        return {"hands": list(self.hands_to_return), "frame": frame, "num_hands": len(self.hands_to_return)}

    def _draw_landmarks(self, *args, **kwargs):
        pass

    def release(self):
        self.released = True


class FakeClassifier(HFISLClassifier):
    def __init__(self, ready=True, loading=False, load_error=None):
        super().__init__(model_id="mock/isl-vit")
        self.is_ready = ready
        self.is_loading = loading
        self.load_error = load_error
        self.device = "cpu"

    def load(self) -> bool:
        return self.is_ready

    def load_async(self, on_ready=None, on_error=None) -> None:
        pass

    def predict_from_frame(self, frame_bgr, hands_data=None, filter_type=None, padding=40):
        label = "A" if filter_type == "alphabet" else ("2" if filter_type == "numbers" else "L")
        return {
            "label": label,
            "confidence": 0.91,
            "bbox": (20, 20, 180, 180),
            "top_k": [(label, 0.91), ("B", 0.06), ("1", 0.03)],
        }


class FakeTTSEngine:
    def __init__(self, status="started", error=None):
        self.status = status
        self.error = error
        self.language = "en"
        self.calls = []
        self.stopped = False

    def set_language(self, language):
        self.language = language

    def speak(self, text, language=None):
        self.calls.append((text, language))
        return {
            "status": self.status,
            "engine": "pyttsx3" if self.status == "started" else "none",
            "spoken": text,
            "translated_text": text,
            "translation_used": True,
            "language": "en",
            "error": self.error,
        }

    def stop(self):
        self.stopped = True

    def cleanup(self):
        self.stopped = True


def _make_jpeg_bytes(width=120, height=120):
    img = Image.fromarray(np.full((height, width, 3), 128, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestWebServerOffline(unittest.TestCase):
    def _make_client(self, **kwargs):
        app = create_app(
            start_camera_on_boot=False,
            auto_load_hf=False,
            hf_classifier=kwargs.pop("hf_classifier", FakeClassifier()),
            hand_detector=kwargs.pop("hand_detector", FakeHandDetector()),
            tts_engine=kwargs.pop("tts_engine", FakeTTSEngine()),
            **kwargs,
        )
        return app, TestClient(app)

    def test_index_and_accessible_ui_contract(self):
        _, client_ctx = self._make_client()
        with client_ctx as client:
            res = client.get("/")
            self.assertEqual(res.status_code, 200)
            self.assertIn("SIGN HARBOUR", res.text)
            self.assertIn("Skip to Live Studio", res.text)
            self.assertIn('aria-pressed="true"', res.text)
            self.assertNotIn('role="tablist"', res.text)
            self.assertIn('id="undo-btn"', res.text)
            self.assertIn('id="copy-btn"', res.text)
            self.assertIn('id="clear-image-btn"', res.text)
            self.assertIn('id="auth-bar"', res.text)
            self.assertIn('id="guide-count"', res.text)

            css = client.get("/static/styles.css")
            self.assertEqual(css.status_code, 200)
            self.assertIn("prefers-reduced-motion", css.text)

            js = client.get("/static/app.js")
            self.assertEqual(js.status_code, 200)
            self.assertNotIn("alert(", js.text)
            self.assertIn("fallback_recommended", js.text)
            self.assertIn("streamActive", js.text)

    def test_speak_single_playback_and_unavailable_fallback(self):
        tts_ok = FakeTTSEngine(status="started")
        _, client_ctx = self._make_client(tts_engine=tts_ok)
        with client_ctx as client:
            res = client.post("/api/speak", json={"text": "Hello"})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["played_by"], "backend")
            self.assertFalse(body["fallback_recommended"])
            self.assertEqual(len(tts_ok.calls), 1)

        tts_fail = FakeTTSEngine(status="unavailable", error="No local TTS engine")
        _, fail_ctx = self._make_client(tts_engine=tts_fail)
        with fail_ctx as client:
            res = client.post("/api/speak", json={"text": "Hello"})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["played_by"], "none")
            self.assertTrue(body["fallback_recommended"])
            self.assertEqual(body["error"], "No local TTS engine")

    def test_recording_times_out_with_camera_stopped_and_finalizes_once(self):
        clock = FakeClock()
        tts = FakeTTSEngine()
        app, client_ctx = self._make_client(time_fn=clock, tts_engine=tts)
        with client_ctx as client:
            service = app.state.isl_service
            service.logger = MagicMock()
            service.logger.get_recent_entries.return_value = []

            start = client.post("/api/record/toggle")
            self.assertTrue(start.json()["is_recording"])

            # Simulate one confirmed gesture without camera running, then advance past 10s
            service.sentence_former.confirmed_gestures.append("HELLO")
            clock.advance(config.GESTURE_BUFFER_DURATION + 0.5)

            state1 = client.get("/api/state").json()
            self.assertFalse(state1["is_recording"])
            self.assertEqual(state1["final_output"], "Hello.")
            self.assertEqual(service.logger.log_recognition.call_count, 1)
            self.assertEqual(len(tts.calls), 1)

            # Second poll must NOT finalize or speak again
            state2 = client.get("/api/state").json()
            self.assertFalse(state2["is_recording"])
            self.assertEqual(service.logger.log_recognition.call_count, 1)
            self.assertEqual(len(tts.calls), 1)

    def test_image_upload_validation_limits_and_non_hand_warning(self):
        _, client_ctx = self._make_client()
        with client_ctx as client:
            # Unsupported MIME / extension -> 415
            bad_type = client.post(
                "/api/predict-image",
                files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
            )
            self.assertEqual(bad_type.status_code, 415)

            # Empty image -> 400
            empty = client.post(
                "/api/predict-image",
                files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")},
            )
            self.assertEqual(empty.status_code, 400)

            # Corrupt bytes -> 400
            corrupt = client.post(
                "/api/predict-image",
                files={"file": ("corrupt.jpg", io.BytesIO(b"not-an-image"), "image/jpeg")},
            )
            self.assertEqual(corrupt.status_code, 400)

            # Oversized upload bytes -> 413
            prev_max = config.MAX_UPLOAD_BYTES
            config.MAX_UPLOAD_BYTES = 50
            try:
                too_big = client.post(
                    "/api/predict-image",
                    files={"file": ("big.jpg", io.BytesIO(_make_jpeg_bytes()), "image/jpeg")},
                )
                self.assertEqual(too_big.status_code, 413)
            finally:
                config.MAX_UPLOAD_BYTES = prev_max

            # Oversized dimensions -> 413
            prev_w = config.MAX_IMAGE_WIDTH
            config.MAX_IMAGE_WIDTH = 64
            try:
                wide = client.post(
                    "/api/predict-image",
                    files={"file": ("wide.jpg", io.BytesIO(_make_jpeg_bytes(100, 100)), "image/jpeg")},
                )
                self.assertEqual(wide.status_code, 413)
            finally:
                config.MAX_IMAGE_WIDTH = prev_w

            # Valid image with hands detected -> reliable=True
            valid = client.post(
                "/api/predict-image",
                files={"file": ("hand.jpg", io.BytesIO(_make_jpeg_bytes()), "image/jpeg")},
            )
            self.assertEqual(valid.status_code, 200)
            payload = valid.json()
            self.assertTrue(payload["reliable"])
            self.assertIsNone(payload["warning"])
            self.assertEqual(payload["label"], "L")

        # Valid image with NO hands detected -> explicit warning + reliable=False
        _, no_hand_ctx = self._make_client(hand_detector=FakeHandDetector(hands_to_return=[]))
        with no_hand_ctx as client:
            res = client.post(
                "/api/predict-image",
                files={"file": ("wall.jpg", io.BytesIO(_make_jpeg_bytes()), "image/jpeg")},
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()
            self.assertEqual(payload["hands_detected"], 0)
            self.assertFalse(payload["reliable"])
            self.assertIn("No hands detected", payload["warning"])

        # Model still loading -> non-blocking 503
        _, loading_ctx = self._make_client(hf_classifier=FakeClassifier(ready=False, loading=True))
        with loading_ctx as client:
            res = client.post(
                "/api/predict-image",
                files={"file": ("hand.jpg", io.BytesIO(_make_jpeg_bytes()), "image/jpeg")},
            )
            self.assertEqual(res.status_code, 503)

    def test_camera_lifecycle_single_worker_and_clean_release(self):
        class FakeCap:
            instances = []

            def __init__(self, _idx):
                self.released = False
                self.reading = False
                self.frame = np.full((240, 320, 3), 120, dtype=np.uint8)
                FakeCap.instances.append(self)

            def set(self, *_args):
                pass

            def isOpened(self):
                return not self.released

            def read(self):
                if self.released:
                    raise AssertionError("read() called after release()!")
                time.sleep(0.01)
                return True, self.frame.copy()

            def release(self):
                self.released = True

        service = ISLWebService(
            hf_classifier=FakeClassifier(),
            hand_detector=FakeHandDetector(),
            tts_engine=FakeTTSEngine(),
            video_capture_factory=FakeCap,
            auto_load_hf=False,
        )
        service.start(start_camera=True)
        first_thread = service.camera_thread
        self.assertIsNotNone(first_thread)
        self.assertTrue(service.camera_active)

        # Calling start_camera again must NOT create a second worker
        self.assertTrue(service.start_camera())
        self.assertIs(service.camera_thread, first_thread)
        self.assertEqual(len(FakeCap.instances), 1)

        # Stop joins worker before releasing capture
        service.stop_camera()
        self.assertFalse(first_thread.is_alive())
        self.assertTrue(FakeCap.instances[0].released)

        # Restart creates a clean single worker and shuts down cleanly
        self.assertTrue(service.start_camera())
        self.assertEqual(len(FakeCap.instances), 2)
        service.stop()
        self.assertTrue(FakeCap.instances[1].released)

    def test_mode_language_validation_and_token_auth(self):
        _, client_ctx = self._make_client()
        with client_ctx as client:
            bad_mode = client.post("/api/mode", json={"mode": "invalid_mode"})
            self.assertEqual(bad_mode.status_code, 400)
            bad_lang = client.post("/api/language", json={"language": "Klingon"})
            self.assertEqual(bad_lang.status_code, 400)

        prev_env = os.environ.get("ISL_API_TOKEN")
        os.environ["ISL_API_TOKEN"] = "local-test-secret"
        try:
            with client_ctx as client:
                state_auth = client.get("/api/state").json()
                self.assertTrue(state_auth["auth_required"])
                unauth = client.post("/api/mode", json={"mode": "alphabet"})
                self.assertEqual(unauth.status_code, 401)
                auth = client.post(
                    "/api/mode",
                    json={"mode": "alphabet"},
                    headers={"X-API-Token": "local-test-secret"},
                )
                self.assertEqual(auth.status_code, 200)

                # Verify /api/undo removes the last confirmed gesture
                app_inst = client.app
                app_inst.state.isl_service.sentence_former.confirmed_gestures = ["A", "B"]
                undo_res = client.post("/api/undo", headers={"X-API-Token": "local-test-secret"})
                self.assertEqual(undo_res.status_code, 200)
                self.assertEqual(undo_res.json()["confirmed_gestures"], ["A"])
        finally:
            if prev_env is None:
                os.environ.pop("ISL_API_TOKEN", None)
            else:
                os.environ["ISL_API_TOKEN"] = prev_env

    def test_non_loopback_bind_refused_without_explicit_flag_or_token(self):
        # Loopback succeeds
        validate_bind_options("127.0.0.1")
        validate_bind_options("localhost")

        # Non-loopback refused by default
        with self.assertRaises(ValueError):
            validate_bind_options("0.0.0.0")

        # Allowed with explicit token or explicit opt-in flag
        validate_bind_options("0.0.0.0", api_token="token-123")
        validate_bind_options("0.0.0.0", allow_unauthenticated_network=True)

    def test_no_hardcoded_secrets_in_config_or_env_example(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fname in ("config.py", ".env.example"):
            text = open(os.path.join(root, fname), "r", encoding="utf-8").read()
            self.assertIsNone(
                re.search(r"PASTEBIN_API_KEY[^\n]*[A-Za-z0-9_]{20,}", text),
                f"Potential hard-coded Pastebin API key found in {fname}",
            )

    def test_cloud_mode_uses_browser_tts_and_skips_server_camera(self):
        tts = FakeTTSEngine(status="started")
        app = create_app(
            start_camera_on_boot=True,
            auto_load_hf=False,
            hf_classifier=FakeClassifier(),
            hand_detector=FakeHandDetector(),
            tts_engine=tts,
            cloud_mode=True,
        )
        with TestClient(app) as client:
            index_res = client.get("/")
            self.assertEqual(index_res.status_code, 200)
            self.assertIn("browser-video", index_res.text)
            self.assertIn("overlay-canvas", index_res.text)
            self.assertIn("cam-mode-btn", index_res.text)

            js_res = client.get("/static/app.js")
            self.assertEqual(js_res.status_code, 200)
            self.assertIn("X-Session-Id", js_res.text)
            self.assertIn("getUserMedia", js_res.text)
            self.assertIn("/api/predict-frame", js_res.text)

            state = client.get("/api/state").json()
            self.assertTrue(state["cloud_mode"])
            self.assertFalse(state["camera_active"])

            health = client.get("/api/health").json()
            self.assertTrue(health["cloud_mode"])

            speak_res = client.post("/api/speak", json={"text": "Hello"})
            self.assertEqual(speak_res.status_code, 200)
            speak_body = speak_res.json()
            self.assertEqual(speak_body["status"], "cloud_client_tts")
            self.assertEqual(speak_body["engine"], "browser")
            self.assertEqual(speak_body["played_by"], "none")
            self.assertTrue(speak_body["fallback_recommended"])
            self.assertEqual(len(tts.calls), 0)

    def test_predict_browser_frame_and_per_visitor_session_isolation(self):
        clock = FakeClock()
        _, client_ctx = self._make_client(time_fn=clock, cloud_mode=True)
        with client_ctx as client:
            headers_a = {"X-Session-Id": "visitor_a"}
            headers_b = {"X-Session-Id": "visitor_b"}

            # Visitor A changes mode & language; Visitor B keeps isolated defaults
            self.assertEqual(
                client.post("/api/mode", json={"mode": "alphabet"}, headers=headers_a).status_code,
                200,
            )
            self.assertEqual(
                client.post("/api/language", json={"language": "Hindi"}, headers=headers_a).status_code,
                200,
            )
            self.assertEqual(
                client.post("/api/mode", json={"mode": "numbers"}, headers=headers_b).status_code,
                200,
            )

            state_a = client.get("/api/state", headers=headers_a).json()
            state_b = client.get("/api/state", headers=headers_b).json()
            self.assertEqual(state_a["mode"], "alphabet")
            self.assertEqual(state_a["language"], "Hindi")
            self.assertEqual(state_b["mode"], "numbers")
            self.assertEqual(state_b["language"], "English")

            # Validation guards on /api/predict-frame
            bad_mime = client.post(
                "/api/predict-frame",
                files={"file": ("note.txt", b"hello", "text/plain")},
                headers=headers_a,
            )
            self.assertEqual(bad_mime.status_code, 415)

            empty_file = client.post(
                "/api/predict-frame",
                files={"file": ("empty.jpg", b"", "image/jpeg")},
                headers=headers_a,
            )
            self.assertEqual(empty_file.status_code, 400)

            corrupt_file = client.post(
                "/api/predict-frame",
                files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
                headers=headers_a,
            )
            self.assertEqual(corrupt_file.status_code, 400)

            # Visitor A records from browser frames; Visitor B predicts in numbers mode independently
            client.post("/api/record/toggle", headers=headers_a)
            jpg = _make_jpeg_bytes(width=160, height=120)

            res_a1 = client.post(
                "/api/predict-frame",
                files={"file": ("frame.jpg", jpg, "image/jpeg")},
                headers=headers_a,
            )
            self.assertEqual(res_a1.status_code, 200)
            body_a1 = res_a1.json()
            self.assertEqual(body_a1["gesture"], "A")
            self.assertEqual(body_a1["frame_size"], [160, 120])
            self.assertEqual(len(body_a1["hands"]), 1)
            self.assertEqual(body_a1["hands"][0]["label"], "Right")
            self.assertTrue(body_a1["hands"][0]["finger_states"]["index"])
            self.assertEqual(list(body_a1["bbox"]), [20, 20, 180, 180])

            clock.advance(config.GESTURE_HOLD_TIME + 0.1)
            res_a2 = client.post(
                "/api/predict-frame",
                files={"file": ("frame.jpg", jpg, "image/jpeg")},
                headers=headers_a,
            )
            self.assertEqual(res_a2.status_code, 200)
            self.assertIn("A", res_a2.json()["state"]["confirmed_gestures"])

            res_b = client.post(
                "/api/predict-frame",
                files={"file": ("frame.jpg", jpg, "image/jpeg")},
                headers=headers_b,
            )
            self.assertEqual(res_b.status_code, 200)
            body_b = res_b.json()
            self.assertEqual(body_b["gesture"], "2")
            self.assertEqual(body_b["state"]["confirmed_gestures"], [])
            self.assertFalse(body_b["state"]["is_recording"])


if __name__ == "__main__":
    unittest.main()
