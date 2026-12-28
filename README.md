---
title: Sign Harbour ISL Studio
emoji: 🤟
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Indian Sign Language (ISL) Recognition System — Assistive Prototype

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Space-blue)](https://huggingface.co/spaces/Zephash/sign-harbour)
[![Direct Static App](https://img.shields.io/badge/Live%20Demo-Browser%20WASM%20%2B%20ONNX-7c5cff)](https://zephash-sign-harbour.static.hf.space/)

- **Live Hugging Face Space:** https://huggingface.co/spaces/Zephash/sign-harbour
- **Direct In-Browser App:** https://zephash-sign-harbour.static.hf.space/

A local-first Python web studio (and optional legacy desktop app) for real-time Indian Sign Language (ISL) gesture experimentation combining **MediaPipe two-hand landmark tracking**, a pretrained **Hugging Face Vision Transformer (`Hemg/Indian-sign-language-classification`)**, timed sequence formatting, and local speech output.

> **Important Prototype Disclaimer:**  
> This software is an **educational / assistive prototype**, not a certified medical, emergency, or accessibility product, and does **not** replace a qualified ISL interpreter. Predictions depend on lighting, camera framing, and background clutter, and must always be confirmed by a fluent ISL user before acting on them.

---

## Recognition Modes & Real Capabilities

| Mode | Backing Engine | What It Actually Supports | Known Limitations |
|------|----------------|---------------------------|-------------------|
| **ISL AI (`ai_isl`)** *(Default)* | Pretrained ViT (`Hemg/Indian-sign-language-classification`) + MediaPipe 2-hand ROI crop | **35 static classes**: digits `1–9` and letters `A–Z` | Static image classification only; does **not** natively understand continuous moving ISL sentence grammar. Non-hand frames are unreliable. |
| **Alphabet (`alphabet`)** | ViT filtered to `A–Z`, or single-hand MediaPipe rule fallback | Letters `A–Z` (ViT) or single-hand subset (`A, B, C, D, E, F, G, H, I, K, L, U, V, W, Y` in rule fallback) | Rule fallback cannot classify two-handed ISL letters when ViT is unavailable; ambiguous poses return unknown (`None`). |
| **Numbers (`numbers`)** | ViT filtered to `1–9`, or finger-count fallback (`0–10`) | Digits `1–9` (ViT) or 1/2-hand finger counting (`0–10`) | Rule fallback counts extended fingers rather than distinct regional number shapes. |
| **Sentence (`sentence`)** | MediaPipe geometric + two-hand motion rules | Small heuristic vocabulary (`HELLO`, `THANK_YOU`, `WATER`, `YES`, `NO`, `PAIN`, `SCHOOL` clapping, etc.) | Not a full ISL sentence translator. Ambiguous two-hand open poses return unknown rather than guessing emergency gestures. |

---

## Privacy, Local Processing & Security

- **Local-First Camera & Inference:** Webcam frames and uploaded test images are processed locally in memory (`OpenCV` + `MediaPipe` + `PyTorch`) and are **not** stored on disk or uploaded to any external server.
- **Loopback Server by Default:** `python main.py` binds strictly to `127.0.0.1:8000`. Because this prototype has no user accounts, binding to a non-loopback address (`0.0.0.0` or LAN IP) is **refused** unless you explicitly pass `--api-token` (or set `ISL_API_TOKEN`) or pass `--allow-unauthenticated-network` on a trusted private network. Do not expose this app publicly without a proper reverse proxy and authentication.
- **Local Logs & Retention:** Recognized text summaries (timestamp, mode, language, confirmed gesture tokens, output string, confidence) are appended locally to `data/logs/session_YYYY-MM-DD.csv`, and safety/camera diagnostics are logged to `data/logs/safety_audit.log` and `data/logs/compliance_report.txt`. These runtime logs are excluded from Git via `.gitignore` and contain **no camera images or video**. You may delete files in `data/logs/` at any time to clear local history.
- **External Pastebin CLI (Disabled by Default):** The optional `--paste` CLI helper is **off** by default (`ENABLE_PASTEBIN=False`, empty `PASTEBIN_API_KEY`). Uploading requires setting both environment variables explicitly and confirming the external transfer via `--confirm-external-upload` or interactive prompt.
- **Upload Limits:** `POST /api/predict-image` accepts JPEG, PNG, WEBP, or BMP files up to **5 MB** (`MAX_UPLOAD_BYTES`) and **4096×4096 / 12 MP** (`MAX_IMAGE_WIDTH`, `MAX_IMAGE_HEIGHT`, `MAX_IMAGE_PIXELS`).

---

## Setup & First-Run Requirements

- **Python:** Verified on **Python 3.12.10** (compatible with Python 3.10–3.12; see `runtime.txt`).
- **Pretrained Model Weights:**
  - MediaPipe `hand_landmarker.task` (~7.8 MB) is bundled in the repository root.
  - On first launch in AI mode, `transformers` downloads **`Hemg/Indian-sign-language-classification`** (~340 MB) from Hugging Face Hub into the local Hugging Face cache (`~/.cache/huggingface/`).
  - Subsequent launches load directly from local cache (`local_files_only=True` fast path). If offline before the first download, the app automatically falls back to MediaPipe rule-based recognition.

### Install Dependencies (Windows PowerShell)

```powershell
cd C:\Users\GSR\.gemini\antigravity\scratch\isl-recognition-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run Locally (Windows PowerShell)

```powershell
# Launch local web studio at http://127.0.0.1:8000 (auto-opens browser)
.venv\Scripts\python.exe main.py

# Options:
.venv\Scripts\python.exe main.py --no-browser --port 8000
.venv\Scripts\python.exe main.py --cloud     # Test browser getUserMedia webcam mode locally
.venv\Scripts\python.exe main.py --desktop   # Legacy CustomTkinter window
```

### Live Deployment on Hugging Face Spaces

- **Live Static Space (Free Public Browser App):** [huggingface.co/spaces/Zephash/sign-harbour](https://huggingface.co/spaces/Zephash/sign-harbour) ([direct link](https://zephash-sign-harbour.static.hf.space/))
  - Source lives in `hf-space/` and runs **100% client-side in your browser** using `@mediapipe/tasks-vision` (`hand_landmarker.task`) and a background Web Worker running `onnxruntime-web` with **WebGPU FP16** (`isl_vit_fp16.onnx`) when supported or **INT8 WASM** (`isl_vit_int8.onnx`) fallback + Web Speech API (`speechSynthesis`).
  - Zero webcam frames or uploaded photos are sent to any server.
- **Docker Cloud Mode (`Dockerfile`):**
  - The root `Dockerfile` configures the FastAPI server (`main.py --no-browser --host 0.0.0.0 --port 7860 --allow-unauthenticated-network` with `ISL_CLOUD_MODE=True`) for **Hugging Face PRO / Team / Enterprise** (`docker` / `cpu-basic`) or self-hosted container platforms. In cloud mode, visitors capture webcam frames in the browser via `getUserMedia` to `POST /api/predict-frame` with per-visitor isolated `X-Session-Id` state and browser `speechSynthesis` audio.

---

## Speech Behavior (`English`, `Hindi`, `Tamil`)

- **English:** Uses offline `pyttsx3` when available, or `gTTS` + `pygame` if `pyttsx3` is unavailable.
- **Hindi & Tamil:** Uses a **small built-in exact phrase dictionary** (`Hello`, `Thank you`, `Help`, `Water`, `Good`, etc.) synthesized via `gTTS` + `pygame` (requires internet access). It is **not** a general sentence translator: unmapped text (such as fingerspelled names) is spoken in original English with a clear notice (`translation_used: false`).
- **Browser Fallback:** The web UI invokes browser `speechSynthesis` **only** when the backend reports speech is unavailable or failed—never duplicating playback on one click.

---

## Running Offline Automated Tests

All automated tests run offline without requiring a physical webcam, audio hardware, or Hugging Face network downloads:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

---

## Project Structure

```text
isl-recognition-project/
├── main.py                      # Web studio launcher (--desktop, --host, --api-token, --no-browser)
├── config.py                    # Local paths, model settings, upload limits, env config
├── requirements.txt             # Python dependencies
├── runtime.txt                  # Verified Python runtime (3.12.10)
├── hand_landmarker.task         # MediaPipe Tasks hand landmark model
├── web/
│   ├── server.py                # FastAPI REST & MJPEG streaming backend
│   └── static/                  # Accessible web UI (HTML/CSS/JS)
├── hf-space/                    # Client-side Static HF Space (ONNX ViT + MediaPipe WASM)
│   ├── index.html               # Live at zephash-sign-harbour.static.hf.space
│   ├── styles.css
│   └── js/                      # Browser MediaPipe, INT8 ONNX, timer & TTS modules
├── modules/
│   ├── hand_detector.py         # MediaPipe 2-hand detection & finger states
│   ├── hf_isl_classifier.py     # Hugging Face ViT wrapper + 2-hand ROI crop
│   ├── gesture_recognizer.py    # Hybrid AI ViT + geometric/motion rule recognizer
│   ├── sentence_former.py       # 10s timed buffer, hold/pause logic & grammar rules
│   ├── tts_engine.py            # Serialized TTS + built-in EN/HI/TA phrase lookup
│   ├── logger.py                # Local CSV session logger
│   └── bis_compliance.py        # Prototype input validation & camera check helpers
├── ui/                          # Legacy CustomTkinter desktop UI (--desktop)
├── utils/
│   └── pastebin.py              # Optional opt-in CLI Pastebin uploader (disabled by default)
└── tests/                       # Offline pytest suite
```

## Acknowledgments

- Pretrained ISL Vision Transformer model: [`Hemg/Indian-sign-language-classification`](https://huggingface.co/Hemg/Indian-sign-language-classification)
- Base MediaPipe & TTS scaffolding adapted from [`ABDULMUNAFZ/Indian-Sign-Language-Recognition-System`](https://github.com/ABDULMUNAFZ/Indian-Sign-Language-Recognition-System)
This entier project is to promote the use of sign languages
This project aims to promote accesinility and inclusive communication 