# FORENSICS.AI — Deepfake Image Forensics & Forgery Localization

**Team:** M. Dhanush · V. Sai Rupesh · S. Chaitu · K. Harsha

A modular, privacy-first, client-side digital image forensics platform with **6 views** (`Analysis Lab`, `Dashboard`, `History`, `Methodology`, `Reports`, `About`), **three independent detection modules**, **continuous Red/Orange/Yellow pixel anomaly localization**, **real-data analytics charts**, **IndexedDB investigation history**, and **PDF / JSON / Annotated PNG exports**.

## Quick Start

```powershell
node "c:\Users\91830\Downloads\calorie\forensics-prototype\serve.js"
```

Open **http://localhost:4173** in a modern Chromium browser (Chrome / Edge / Brave recommended).

## Model Status (Active vs. Planned)

| Module | Status | Details |
|---|---|---|
| **Spatial Forensic Fusion** (`forensics-engine.js`) | **Active (Offline)** | Real JPEG re-compression ELA, Laplacian noise residuals, Sobel edges, texture variance, periodicity cues, copy-move matching, EXIF/XMP/PNG provenance, SHA-256 |
| **Universal Object & Manipulation Detector** (`universal-manipulation.js`) | **Active (Offline)** | Independent multi-label screening for object insertion/removal, manual painting/text overlays, copy-move pairs, compositing, AI-assisted smoothing/editing cues, optional genuine reference-image diff, and metadata-only editing-tool checks |
| **Face Detection Gate** (`detectFaces`) | **Active (Offline)** | Uses native Chromium `FaceDetector` API when available, else tuned multi-face YCbCr estimator |
| **AI-Image ViT** (`onnx-community/ai-image-detection-ONNX`) | **Available (Opt-In)** | Downloads ONNX weights once via Transformers.js (`WebGPU → WASM`, `q8 → fp32` fallback); runs locally on whole image + 5 overlapping patches |
| **Deepfake ViT** (`onnx-community/Deep-Fake-Detector-v2-Model-ONNX`) | **Available (Opt-In)** | Downloads ONNX weights once; runs strictly on cropped detected face(s) |
| **EfficientNet-B3 / ConvNeXt** (GenImage / CIFAKE) | **Planned Checkpoint** | Requires Python + PyTorch + GPU training |
| **XceptionNet** (FaceForensics++ / Celeb-DF / DFDC) | **Planned Checkpoint** | Requires Python + PyTorch + GPU + gated dataset access |
| **U-Net / SegFormer** (Pixel-level Forgery Masks) | **Planned Checkpoint** | Requires pixel-annotated forgery datasets (e.g., CASIA v2, IMD2020, TruFor) |

## Operating Modes & Privacy

- **Local Online Model Setup:** Fetches the Transformers.js runtime (`cdn.jsdelivr.net`) and ONNX model weights once on explicit user click; **uploaded images never leave your browser**.
- **Offline Mode:** Blocks all external CDN imports. Traditional pixel forensics, face estimation, metadata parsing, SHA-256 hashing, history, and PDF/JSON/PNG exports continue working without network access.
- **To run ONNX models fully offline:** Self-host `@huggingface/transformers` and download the `onnx-community/*` model directories locally, then update `env.allowLocalModels = true` in `ml-classifier.js`.

## Recommended Datasets & Evaluation Protocol (Future Training)

- **AI-Generated Images:** GenImage, CIFAKE, diverse real-camera sets (evaluate across unseen generators).
- **Deepfakes:** FaceForensics++, Celeb-DF, DFDC (face-cropped, strict identity-disjoint split).
- **Pixel-Level Forgery Localization:** CASIA v2, IMD2020, Columbia, Coverage (ground-truth binary masks).
- **Metrics:** Accuracy, Precision, Recall, F1-score, ROC-AUC, False-Positive Rate, IoU, Dice score.

## Architecture

- `index.html` — 6-view shell + printable 20-item PDF template
- `styles.css` — dark forensic laboratory theme & responsive layout
- `history-store.js` — `IndexedDB` persistence with optional thumbnails
- `charts.js` — zero-dependency Canvas charts (bars, donuts, timelines)
- `forensics-engine.js` — traditional forensic signals, multi-face detection, continuous localization maps, original-pixel coordinates
- `universal-manipulation.js` — independent multi-label manipulation & object alteration detector (`insertion`, `removal`, `painting`, `copymove`, `compositing`, `aiAssisted`), editing-tool metadata scanner, optional reference-image diff, and synthetic multi-edit demo
- `ml-classifier.js` — ONNX model loader, 5-patch partial AI detector, cropped multi-face deepfake inference, independent evidence fusion & disagreement checks
- `app.js` — route navigation, 9-stage pipeline progress, zoom/pan/compare/fullscreen viewer, evidence analytics, exports
- `decodo-client.js` — optional Web URL Forensics client (calls local `/api/decodo/*` proxy; never uploads local images)
- `serve.js` — zero-dependency ESM static server + secure `/api/decodo/*` proxy (SSRF guard, Bearer v1 & Basic v2 support, CORS-free image fetcher)

## Authoritative API Detection Setup (Sightengine + Optional Reality Defender)

Copy `.env.example` to `.env` in `forensics-prototype/` and fill in your credentials (`.env` is in `.gitignore` and never exposed to browser JS or `localStorage`):

```powershell
Copy-Item "c:\Users\91830\Downloads\calorie\forensics-prototype\.env.example" "c:\Users\91830\Downloads\calorie\forensics-prototype\.env"
# Edit .env and add:
#   SIGHTENGINE_API_USER=...
#   SIGHTENGINE_API_SECRET=...
#   REALITY_DEFENDER_API_KEY=...   (optional independent cross-check)
node "c:\Users\91830\Downloads\calorie\forensics-prototype\serve.js"
```

- **Legacy CIFAKE/capcheck browser ViT** is **disabled** from final authoritative verdicts to prevent false positives on genuine photographs.
- **Conservative threshold bands:** `< 0.50` lower model suspicion · `0.50–0.89` uncertain / review needed · `≥ 0.90` high-confidence finding.
- **Evaluation suite:** run `node tests/eval_api_suite.mjs --data-dir path/to/labeled_dataset` to measure real Precision, Recall, FPR, FNR, and F1 against labeled `real/`, `ai/`, and `deepfake/` images.

## Python Multi-Model AI Backend (Smaug + SMOGY/SigLIP)

The legacy browser ViT (`onnx-community/ai-image-detection-ONNX`) is demoted to secondary screening. To run **Smaug-AI-Image-Detector** (Apache-2.0) + an independent vision detector locally (install Python 3.11+ first — `nvidia-smi.exe` is present for CUDA with automatic CPU fallback):

```powershell
cd "c:\Users\91830\Downloads\calorie\forensics-prototype"
pip install -r backend/requirements.txt
$env:FORENSICS_LOAD_PRIMARY = "1"
$env:FORENSICS_LOAD_SECONDARY = "1"
uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

For reproducible **generator-disjoint training, dHash deduplication, temperature scaling, FPR threshold selection, and ONNX export**:

```powershell
python backend/train_and_eval.py --data-dir path\to\dataset --held-out-generators flux,firefly --target-fpr 0.02 --export-onnx
```

See [backend/BENCHMARK_NOTES.md](backend/BENCHMARK_NOTES.md) for the full architecture, license, and limitations audit.

## Browser Compatibility

- Tested on modern Chromium desktop/laptop browsers (`1280×800+` and responsive mobile widths).
- Uses `Web Crypto API` (SHA-256), `IndexedDB` (history), `Canvas 2D`, optional `WebGPU`, and `WASM`.
