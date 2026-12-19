---
title: Sign Harbour ISL Studio
emoji: 🤟
colorFrom: purple
colorTo: indigo
sdk: static
app_file: index.html
short_description: Browser AI Indian Sign Language Studio (ViT + MediaPipe)
pinned: false
---

# SIGN HARBOUR — Browser AI Indian Sign Language Studio (Prototype)

A **100% client-side** Indian Sign Language (ISL) web studio running directly inside your browser via **WebAssembly + MediaPipe Hand Landmarker + Quantized Hugging Face Vision Transformer ONNX**:

- **Live Two-Hand Tracking:** `@mediapipe/tasks-vision` (`hand_landmarker.task`) detects 1 or 2 hands and computes a square Region of Interest crop.
- **Pretrained Hugging Face ViT in Browser:** Quantized ONNX exports of [`Hemg/Indian-sign-language-classification`](https://huggingface.co/Hemg/Indian-sign-language-classification) (`35` static classes: digits `1–9` and letters `A–Z`) running inside a non-blocking Web Worker via **WebGPU FP16** (`isl_vit_fp16.onnx`) when supported, with automatic fallback to **INT8 WASM** (`isl_vit_int8.onnx`).
- **4 Recognition Modes:** `ISL AI (A–Z, 1–9)`, `Alphabet`, `Numbers`, and `Sentence (Rules)` (static + clapping motion heuristics).
- **Timed Buffer & Browser Speech:** 10-second hold/release sequence builder, built-in exact Hindi & Tamil phrase map, and browser `speechSynthesis`.
- **Privacy-First:** Webcam frames and uploaded hand photos never leave your browser.

> **Important Prototype Disclaimer:**  
> This is an **educational / assistive prototype**, not a certified accessibility or emergency tool, and does **not** replace a qualified ISL interpreter. Always confirm predictions with a fluent ISL user.
