# AI Image Detector Research & Audit Notes

This audit documents the real model candidates evaluated for **FORENSICS.AI** before integration. No benchmark accuracy numbers are fabricated; local validation metrics remain `Pending local evaluation` until `backend/train_and_eval.py` is run on a real generator-disjoint dataset.

| Model | Repo ID | Architecture | Size / Format | License | Role in FORENSICS.AI | Key Limitations |
|---|---|---|---|---|---|---|
| **Smaug AI Image Detector** | `abacusai/Smaug-AI-Image-Detector` | Vision-only fine-tune of Google *EmbeddingGemma-2* image encoder + linear head (audio tower removed) | ~439M params · PyTorch / Safetensors (GGUF variant also available) | **Apache 2.0** | **Primary Backend Candidate** (Stage 1 whole-image + Stage 2 multi-scale patches via `backend/server.py`) | Too heavy for browser WASM; requires local Python backend & calibration on held-out real vs. modern generators. |
| **SMOGY AI Images Detector** | `Smogy/SMOGY-Ai-images-detector` | Swin Transformer (`swin`, fine-tuned from `Organika/sdxl-detector`) | PyTorch / Safetensors | **CC-BY-NC-4.0** (non-commercial) | **Independent Comparison Detector** (runs separately from Smaug in `backend/server.py`) | Non-commercial license restricts commercial deployment; inherited web-scraped bias from SDXL-era datasets. |
| **SigLIP AI vs Human** | `Ateeqq/ai-vs-human-image-detector` | `SiglipForImageClassification` | PyTorch / Safetensors (exportable to ONNX via Optimum) | Verify repo terms before commercial use | **Alternative Independent Vision Detector** (`--secondary-model` option in `backend/server.py`) | No official pre-exported ONNX in repo; verify license & calibration on unseen generators. |
| **SDXL Detector** | `Organika/sdxl-detector` | Swin Transformer | PyTorch / Safetensors | **CC-BY-NC-3.0** (non-commercial) | Baseline reference only (NOT primary) | Heavily biased toward SDXL-era generators; drops on FLUX / Midjourney v6 / DALL·E 3 / Firefly. |
| **Browser ViT (Legacy)** | `onnx-community/ai-image-detection-ONNX` | ViT-Base ONNX (`capcheck/ai-image-detection`) | Browser WASM/WebGPU ONNX | Verify upstream card terms | **Demoted Secondary / Optional Browser Screening** | Weak generalization to modern diffusion & transformer generators (FLUX, Firefly, Midjourney v6). Never used alone as proof. |
| **Deepfake Face ViT** | `onnx-community/Deep-Fake-Detector-v2-Model-ONNX` | ViT ONNX | Browser WASM/WebGPU ONNX | Verify upstream card terms | Optional face-only deepfake screening | Runs strictly on cropped detected faces; never substitutes for XceptionNet on FaceForensics++/Celeb-DF. |

## Why We Never Silently Average Incompatible Scores
- Raw logits/probabilities from different architectures (`EmbeddingGemma-2`, `Swin`, `SigLIP`, `ViT-Base`) are **not calibrated on the same dataset or FPR operating point**.
- `backend/server.py` returns **raw score + temperature-calibrated probability (only when `calibration.json` exists)** separately for each detector and computes an explicit **Agreement / Disagreement** state instead of blindly averaging them.
- Conservative final categories:
  1. `Likely authentic photograph`
  2. `Likely AI-generated image`
  3. `Possible AI-assisted editing`
  4. `Mixed real and AI-generated content suspected`
  5. `Inconclusive`
