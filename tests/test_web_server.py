"""
End-to-end tests for the FastAPI web server and DevHarbour-inspired static UI.
"""

import io
import unittest

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from web.server import create_app


class TestWebServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Boot without requiring physical webcam hardware during automated tests
        cls.app = create_app(start_camera_on_boot=False)
        cls.client_ctx = TestClient(cls.app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)

    def test_index_and_static_assets(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("SIGN HARBOUR", res.text)
        self.assertIn("/static/styles.css", res.text)
        self.assertIn("/static/app.js", res.text)

        css = self.client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("#faf8ff", css.text)

        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("/api/state", js.text)

    def test_state_mode_language_and_recording(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "operational")

        state = self.client.get("/api/state")
        self.assertEqual(state.status_code, 200)
        self.assertEqual(state.json()["mode"], "ai_isl")

        mode_res = self.client.post("/api/mode", json={"mode": "alphabet"})
        self.assertEqual(mode_res.status_code, 200)
        self.assertEqual(mode_res.json()["mode"], "alphabet")

        lang_res = self.client.post("/api/language", json={"language": "Hindi"})
        self.assertEqual(lang_res.status_code, 200)
        self.assertEqual(lang_res.json()["language"], "Hindi")

        rec_start = self.client.post("/api/record/toggle")
        self.assertEqual(rec_start.status_code, 200)
        self.assertTrue(rec_start.json()["is_recording"])

        rec_stop = self.client.post("/api/record/toggle")
        self.assertEqual(rec_stop.status_code, 200)
        self.assertFalse(rec_stop.json()["is_recording"])

        cleared = self.client.post("/api/clear")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["final_output"], "")

    def test_predict_uploaded_image(self):
        # Reset to ai_isl mode
        self.client.post("/api/mode", json={"mode": "ai_isl"})

        img = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        res = self.client.post(
            "/api/predict-image",
            files={"file": ("test_sign.jpg", buf, "image/jpeg")},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertIn("label", payload)
        self.assertGreater(payload["confidence"], 0.0)
        self.assertEqual(len(payload["top_k"]), 3)
        self.assertTrue(payload["preview_data_url"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
