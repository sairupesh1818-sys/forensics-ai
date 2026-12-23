# Dataset Preparation & Generator-Disjoint Validation Guide

**FORENSICS.AI — ISB Cardiff Hackathon**

## Recommended Directory Structure

```text
data/
  real/
    smartphone/         # iPhone, Pixel, Samsung, OnePlus unedited photos
    dslr/               # Canon, Nikon, Sony raw-converted photos
    portraits/          # Studio & candid portraits
    landscapes/         # Outdoor scenes, sky, water, foliage
    products_buildings/ # Architecture, objects, interiors
  ai/
    stable_diffusion/   # SD 1.5, SDXL, SD 3.x
    midjourney/         # Midjourney v5 / v6
    dalle/              # DALL·E 3
    flux/               # HELD-OUT unseen generator family
    firefly/            # HELD-OUT unseen generator family
```

## Public Research Datasets to Evaluate
- **AI-Generated Images:** GenImage, AI-GenBench, CIFAKE (baseline comparison only — too narrow for modern detectors).
- **Deepfakes (identity-disjoint splits):** FaceForensics++, Celeb-DF, DFDC (verify license & gated access agreements).
- **Pixel-Level Forgery Masks:** CASIA v2, IMD2020, Columbia, Coverage (ground-truth binary masks required to train U-Net / SegFormer).

## Running Reproducible Training, Deduplication & Calibration

`backend/train_and_eval.py` enforces:
1. **SHA-1 + perceptual `dHash` deduplication** across all files before splitting (prevents near-duplicate train/val/test leakage).
2. **Generator-disjoint testing** (`--held-out-generators flux,firefly` keeps entire generator families out of training).
3. **Social-media robustness augmentations** (JPEG q40–95, resizing, cropping, Gaussian blur).
4. **Temperature-scaling calibration** on the held-out validation set + conservative threshold selection (`--target-fpr 0.02`).
5. **Real metrics export** (`Precision`, `Recall`, `F1`, `ROC-AUC`, `FPR`, `FNR`, `ECE`, confusion matrix, per-generator & unseen-generator breakdown) written to `backend/eval_report.json`.

```powershell
cd "c:\Users\91830\Downloads\calorie\forensics-prototype"
pip install -r backend/requirements.txt
python backend/train_and_eval.py --data-dir data --held-out-generators flux,firefly --target-fpr 0.02 --export-onnx
```
