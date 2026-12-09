# Transcribe Nano — Cohere Transcribe 2 Nano in Your Browser

A private, zero-backend static web app that runs **[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (450M parameters, Apache 2.0) directly in your browser using **ONNX Runtime Web** (**WebGPU** with automatic **WebAssembly** fallback).

Designed to deploy straight to **GitHub Pages** and run on **iPhone Safari** as well as desktop browsers.

## Features

- **100% On-Device Privacy:** Audio never leaves your browser.
- **Mobile & iPhone Optimized:**
  - Uses 4-bit quantized ONNX weights ([`rjwittams/cohere-transcribe-2-nano-onnx-q4`](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4), ~269 MB on WebGPU fp16 / ~293 MB on fp32/WASM).
  - Streams model downloads straight into **OPFS** (Origin Private File System, with Cache API fallback) so downloading doesn't spike JS RAM.
  - Loads weights via ONNX Runtime `externalData` sequentially (encoder then decoder) and frees JS buffers immediately to stay within iOS Safari's memory limits.
  - Automatically falls back to running on the main thread if Safari exposes WebGPU on `window` but not inside Web Workers.
  - PWA-ready (`manifest.webmanifest`) so you can **Add to Home Screen** on iPhone.
- **14 Languages + Auto-Detection:** English, Arabic, Chinese (Mandarin), Dutch, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, and Vietnamese.
- **Clean & Verbatim Modes:** Switch between cleaned dictation output or verbatim as-spoken transcripts.
- **Mic Recording & File Import:** Record straight from the microphone with a live waveform, drop/import `.m4a` Voice Memos, `.mp3`, `.wav`, `.mp4`, `.ogg`, `.webm`, `.flac`, or test instantly with the bundled Cohere sample clip.
- **Long Audio Support:** Automatically chunks recordings longer than 35 seconds at quiet pauses.

## Deploy to GitHub Pages

No build step is required — it's plain HTML, CSS, and ES Modules.

1. Push this repository to GitHub.
2. Open **Settings → Pages**:
   - Either select **Deploy from a branch** → `main` → `/ (root)`, **or**
   - Select **GitHub Actions** (uses `.github/workflows/pages.yml`).
3. Visit `https://<your-username>.github.io/<repo-name>/` on your iPhone or computer (HTTPS is required for microphone access, WebGPU, and OPFS).

## Run Locally

```bash
python3 -m http.server 8080
```

Then open [http://localhost:8080](http://localhost:8080).

To run the unit tests:

```bash
node --test tests/unit.test.mjs
```

## iPhone Tips

- **iOS 26+ Safari** runs with **WebGPU + fp16** hardware acceleration (~269 MB cached locally) for fast transcription.
- Older iOS versions fall back automatically to **WebAssembly (CPU)** (slower, ~293 MB cached).
- Tap **Share → Add to Home Screen** in Safari for a full-screen app experience.
- You can clear the cached ~269 MB model weights anytime from the **Engine & Device Storage** drawer.

## Credits & Licenses

- Model: [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache 2.0)
- 4-bit Browser ONNX export: [rjwittams/cohere-transcribe-2-nano-onnx-q4](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4) (Apache 2.0)
- Inference runtime: [ONNX Runtime Web](https://onnxruntime.ai/) (MIT)
