# Project Walkthrough: ISL Recognition System

## Overview

This prototype combines MediaPipe two-hand tracking (`hand_landmarker.task`), a pretrained Hugging Face Vision Transformer (`Hemg/Indian-sign-language-classification`), timed gesture buffering, and local speech synthesis behind a FastAPI web studio (with a legacy CustomTkinter desktop option via `--desktop`).

## Key Implemented Modules

1. **Hand Tracking & Safety Helpers**
   * `modules/hand_detector.py`: Uses MediaPipe Tasks to extract up to 2 hands (21 landmarks per hand), applies exponential smoothing, and calculates finger extension states via tip-to-wrist ratios.
   * `modules/bis_compliance.py`: Provides prototype input validation, resource cleanup tracking, frame brightness/contrast checks, and local audit logging in `data/logs/safety_audit.log` (not formal certification).

2. **Hybrid Recognition (`modules/hf_isl_classifier.py` & `modules/gesture_recognizer.py`)**
   * **Pretrained ViT (`ai_isl`, `alphabet`, `numbers`)**: Computes a square bounding-box crop around detected hands on an unannotated frame and classifies 35 static ISL classes (`1–9`, `A–Z`).
   * **Rule Fallback (`sentence`, offline fallback)**: Uses finger-extension patterns, orientation disambiguation (e.g., `G` vs `L` for `TI___`, `H`/`U`/`V` for `_IM__`), and two-hand closing motion for `SCHOOL`. Ambiguous two-hand open poses return unknown (`None`) rather than triggering false emergency alerts.

3. **Timed Buffer & Speech (`modules/sentence_former.py` & `modules/tts_engine.py`)**
   * `SentenceFormer`: Uses a 10-second buffer with `GESTURE_HOLD_TIME` and `PAUSE_THRESHOLD` so held signs do not repeat continuously, while intentional repetitions after a release/pause are recorded, and timeout runs independently of hand detection.
   * `TTSEngine`: Serializes speech jobs cleanly and uses an exact built-in phrase dictionary for Hindi and Tamil (falling back to English when a phrase is unmapped).

4. **Web Studio (`web/server.py` & `web/static/`)**
   * Local-first FastAPI server bound to `127.0.0.1` by default, with single-owner camera thread shutdown, chunked/dimension-validated image uploads (`/api/predict-image`), and an accessible HTML/CSS/JS frontend.

## Running & Testing

```powershell
# Start local web studio
.venv\Scripts\python.exe main.py

# Run offline automated test suite
.venv\Scripts\python.exe -m pytest -q
```
