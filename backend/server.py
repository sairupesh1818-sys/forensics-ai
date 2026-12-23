"""
FORENSICS.AI — Multi-Model Backend Inference Service (FastAPI)
Runs modern vision detectors locally (CUDA/MPS with graceful CPU fallback):
  - Primary:     abacusai/Smaug-AI-Image-Detector (Apache 2.0, EmbeddingGemma-2 vision)
  - Independent: Smogy/SMOGY-Ai-images-detector (CC-BY-NC-4.0, Swin) OR configurable SigLIP

Usage:
  pip install -r backend/requirements.txt
  set FORENSICS_LOAD_SECONDARY=1
  uvicorn backend.server:app --host 127.0.0.1 --port 8000

Honesty guarantee:
  - Never fabricates scores when a model fails to load.
  - Never silently averages uncalibrated scores from incompatible detectors.
  - Applies temperature scaling ONLY when backend/calibration.json is present.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
CAL_PATH = BASE_DIR / "calibration.json"
EVAL_PATH = BASE_DIR / "eval_report.json"

PRIMARY_MODEL_ID = os.getenv("FORENSICS_PRIMARY_MODEL", "abacusai/Smaug-AI-Image-Detector")
SECONDARY_MODEL_ID = os.getenv("FORENSICS_SECONDARY_MODEL", "Smogy/SMOGY-Ai-images-detector")
LOAD_PRIMARY = os.getenv("FORENSICS_LOAD_PRIMARY", "1") == "1"
LOAD_SECONDARY = os.getenv("FORENSICS_LOAD_SECONDARY", "0") == "1"

app = FastAPI(title="FORENSICS.AI Multi-Model Backend", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4173", "http://127.0.0.1:4173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

STATE: Dict[str, Any] = {
    "device": "cpu",
    "primary": {"id": PRIMARY_MODEL_ID, "loaded": False, "error": None, "license": "Apache-2.0", "arch": "EmbeddingGemma-2 Vision (439M)"},
    "secondary": {"id": SECONDARY_MODEL_ID, "loaded": False, "error": None, "license": "CC-BY-NC-4.0 (verify if changed)", "arch": "Swin/SigLIP Image Classifier"},
    "primary_fn": None,
    "secondary_pipe": None,
    "calibration": None,
    "eval_report": None,
}


def detect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def apply_temperature(prob: float, temp: float) -> float:
    import math
    p = min(1.0 - 1e-6, max(1e-6, float(prob)))
    logit = math.log(p / (1.0 - p))
    scaled = logit / max(0.05, float(temp))
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, scaled))))


def init_models() -> None:
    STATE["device"] = detect_device()
    STATE["calibration"] = load_json_if_exists(CAL_PATH)
    STATE["eval_report"] = load_json_if_exists(EVAL_PATH)

    if LOAD_PRIMARY:
        try:
            from huggingface_hub import snapshot_download
            repo_dir = snapshot_download(PRIMARY_MODEL_ID)
            if repo_dir not in sys.path:
                sys.path.insert(0, repo_dir)
            from smaug_image_detect import SmaugImageDetect  # shipped inside repo
            detector = SmaugImageDetect.from_pretrained(PRIMARY_MODEL_ID)

            def _run_smaug(img: Image.Image) -> float:
                tmp_path = BASE_DIR / "_tmp_infer.jpg"
                img.convert("RGB").save(tmp_path, format="JPEG", quality=95)
                try:
                    return float(detector(str(tmp_path)))
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

            STATE["primary_fn"] = _run_smaug
            STATE["primary"]["loaded"] = True
        except Exception as exc:
            STATE["primary"]["error"] = str(exc)

    if LOAD_SECONDARY:
        try:
            from transformers import pipeline
            dev_idx = 0 if STATE["device"] == "cuda" else -1
            STATE["secondary_pipe"] = pipeline("image-classification", model=SECONDARY_MODEL_ID, device=dev_idx)
            STATE["secondary"]["loaded"] = True
        except Exception as exc:
            STATE["secondary"]["error"] = str(exc)


@app.on_event("startup")
def on_startup() -> None:
    init_models()


def extract_ai_prob_from_hf(outputs: List[Dict[str, Any]]) -> Optional[float]:
    for item in outputs:
        if any(tok in str(item.get("label", "")).lower() for tok in ("ai", "fake", "synthetic", "artificial")):
            return float(item["score"])
    for item in outputs:
        if any(tok in str(item.get("label", "")).lower() for tok in ("real", "human", "authentic")):
            return 1.0 - float(item["score"])
    return None


def make_multiscale_patches(img: Image.Image) -> List[Dict[str, Any]]:
    w, h = img.size
    patches: List[Dict[str, Any]] = []
    # Scale 1: 65% overlapping quadrants + center
    pw1, ph1 = max(64, int(w * 0.65)), max(64, int(h * 0.65))
    coords1 = [
        ("S1-TL", 0, 0), ("S1-TR", w - pw1, 0),
        ("S1-BL", 0, h - ph1), ("S1-BR", w - pw1, h - ph1),
        ("S1-C", (w - pw1) // 2, (h - ph1) // 2),
    ]
    for pid, x, y in coords1:
        patches.append({"id": pid, "scale": "0.65x", "x": x, "y": y, "w": pw1, "h": ph1})
    # Scale 2: 45% center-detail grid (4 overlapping focus crops)
    if min(w, h) >= 320:
        pw2, ph2 = int(w * 0.45), int(h * 0.45)
        for pid, fx, fy in [("S2-UL", 0.14, 0.14), ("S2-UR", 0.41, 0.14), ("S2-LL", 0.14, 0.41), ("S2-LR", 0.41, 0.41)]:
            x, y = min(w - pw2, int(w * fx)), min(h - ph2, int(h * fy))
            patches.append({"id": pid, "scale": "0.45x", "x": x, "y": y, "w": pw2, "h": ph2})
    return patches


def classify_conservative(
    primary_prob: Optional[float],
    secondary_prob: Optional[float],
    patch_probs: List[float],
    cal: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    hi = float((cal or {}).get("threshold_ai", 0.72))
    lo = float((cal or {}).get("threshold_real", 0.28))

    if primary_prob is None and secondary_prob is None:
        return {"category": "Inconclusive", "agreement": "Unavailable", "reason": "No backend models loaded."}

    disagree = primary_prob is not None and secondary_prob is not None and abs(primary_prob - secondary_prob) >= 0.35
    if disagree:
        return {
            "category": "Inconclusive",
            "agreement": "Model Disagreement",
            "reason": f"Independent detectors diverged ({primary_prob:.2f} vs {secondary_prob:.2f}). Inspect patches and forensic evidence.",
        }

    anchor = primary_prob if primary_prob is not None else secondary_prob
    p_hi_cnt = sum(1 for p in patch_probs if p >= hi)
    p_lo_cnt = sum(1 for p in patch_probs if p <= lo)
    p_spread = (max(patch_probs) - min(patch_probs)) if len(patch_probs) >= 2 else 0.0

    if p_hi_cnt >= 1 and p_lo_cnt >= 1 and p_spread >= 0.40:
        return {
            "category": "Mixed real and AI-generated content suspected",
            "agreement": "Patch Divergence",
            "reason": f"Multi-scale patches split between real-like and AI-like scores (spread {p_spread:.2f}).",
        }
    if anchor is not None and anchor >= hi:
        return {
            "category": "Likely AI-generated image",
            "agreement": "Consistent (AI)" if (secondary_prob is None or secondary_prob >= hi) else "Single/Partial",
            "reason": f"Exceeded conservative threshold ({hi:.2f}).",
        }
    if anchor is not None and anchor <= lo:
        if p_hi_cnt >= 1:
            return {
                "category": "Possible AI-assisted editing",
                "agreement": "Global Real / Local Patch Flag",
                "reason": "Whole image leans authentic, but at least one local patch exceeded the AI threshold.",
            }
        return {
            "category": "Likely authentic photograph",
            "agreement": "Consistent (Real)" if (secondary_prob is None or secondary_prob <= lo) else "Single/Partial",
            "reason": f"Below conservative real threshold ({lo:.2f}). Still not definitive proof of authenticity.",
        }
    return {
        "category": "Inconclusive",
        "agreement": "Uncertain Band",
        "reason": f"Score falls inside the conservative uncertainty band ({lo:.2f}–{hi:.2f}).",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": STATE["device"],
        "models": {
            "primary": {k: STATE["primary"][k] for k in ("id", "loaded", "error", "license", "arch")},
            "secondary": {k: STATE["secondary"][k] for k in ("id", "loaded", "error", "license", "arch")},
        },
        "calibrated": STATE["calibration"] is not None,
        "lastValidationDate": (STATE["eval_report"] or {}).get("evaluatedAt"),
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    if not STATE["eval_report"]:
        return {"available": False, "message": "No eval_report.json yet. Run backend/train_and_eval.py on a real generator-disjoint dataset."}
    return {"available": True, "report": STATE["eval_report"]}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), run_patches: bool = Form(True)) -> Dict[str, Any]:
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    cal = STATE["calibration"]
    t_prim = float((cal or {}).get("primary_temperature", 1.0))
    t_sec = float((cal or {}).get("secondary_temperature", 1.0))

    detectors: List[Dict[str, Any]] = []
    primary_cal: Optional[float] = None
    secondary_cal: Optional[float] = None
    patches_out: List[Dict[str, Any]] = []

    # Primary detector (Smaug)
    if STATE["primary"]["loaded"] and STATE["primary_fn"] is not None:
        t0 = time.perf_counter()
        raw_p = STATE["primary_fn"](img)
        primary_cal = apply_temperature(raw_p, t_prim) if cal else raw_p
        detectors.append({
            "role": "Primary (Stage 1)",
            "id": STATE["primary"]["id"],
            "arch": STATE["primary"]["arch"],
            "license": STATE["primary"]["license"],
            "rawScore": round(raw_p, 4),
            "calibratedProb": round(primary_cal, 4) if cal else None,
            "calibrated": cal is not None,
            "inferenceMs": round((time.perf_counter() - t0) * 1000),
            "status": "ok",
        })
        if run_patches:
            for spec in make_multiscale_patches(img):
                crop = img.crop((spec["x"], spec["y"], spec["x"] + spec["w"], spec["y"] + spec["h"]))
                rp = STATE["primary_fn"](crop)
                cp = apply_temperature(rp, t_prim) if cal else rp
                patches_out.append({**spec, "rawScore": round(rp, 4), "probFake": round(cp, 4), "pct": round(cp * 100)})
    else:
        detectors.append({
            "role": "Primary (Stage 1)",
            "id": STATE["primary"]["id"],
            "status": "unavailable",
            "error": STATE["primary"]["error"] or "Disabled via FORENSICS_LOAD_PRIMARY=0",
        })

    # Independent secondary detector (SMOGY / SigLIP)
    if STATE["secondary"]["loaded"] and STATE["secondary_pipe"] is not None:
        t0 = time.perf_counter()
        out = STATE["secondary_pipe"](img)
        raw_s = extract_ai_prob_from_hf(out)
        if raw_s is not None:
            secondary_cal = apply_temperature(raw_s, t_sec) if cal else raw_s
        detectors.append({
            "role": "Independent Comparison",
            "id": STATE["secondary"]["id"],
            "arch": STATE["secondary"]["arch"],
            "license": STATE["secondary"]["license"],
            "rawScore": round(raw_s, 4) if raw_s is not None else None,
            "calibratedProb": round(secondary_cal, 4) if (cal and secondary_cal is not None) else None,
            "calibrated": cal is not None,
            "inferenceMs": round((time.perf_counter() - t0) * 1000),
            "status": "ok" if raw_s is not None else "label-error",
        })
    else:
        detectors.append({
            "role": "Independent Comparison",
            "id": STATE["secondary"]["id"],
            "status": "unavailable",
            "error": STATE["secondary"]["error"] or "Set FORENSICS_LOAD_SECONDARY=1 to enable",
        })

    verdict = classify_conservative(primary_cal, secondary_cal, [p["probFake"] for p in patches_out], cal)
    return {
        "imageSize": {"width": w, "height": h},
        "device": STATE["device"],
        "verdict": verdict,
        "detectors": detectors,
        "patches": patches_out,
        "calibrated": cal is not None,
        "lastValidationDate": (STATE["eval_report"] or {}).get("evaluatedAt"),
        "note": "Raw scores from incompatible architectures are never averaged. Calibration applies only when backend/calibration.json exists.",
    }
