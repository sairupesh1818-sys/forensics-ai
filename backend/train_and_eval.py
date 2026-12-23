"""
FORENSICS.AI — Reproducible Generator-Disjoint Training, Calibration & Evaluation Pipeline
Expected dataset layout:
  data/
    real/<camera_or_category>/*.jpg
    ai/<generator_name>/*.png        # e.g. stable_diffusion, midjourney, dalle, flux, firefly

Key scientific safeguards:
  1. Perceptual dHash duplicate detection across splits (prevents train/val/test leakage).
  2. Generator-disjoint held-out testing (--held-out-generators flux,firefly).
  3. Social-media augmentations (JPEG q40-95, resize, crop, blur).
  4. Temperature-scaling calibration on held-out validation set + conservative FPR threshold.
  5. Outputs real Precision, Recall, F1, ROC-AUC, FPR, FNR, ECE, per-generator & per-category breakdown.
  6. Optional validated ONNX export (--export-onnx).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray)
    diff = arr[:, 1:] > arr[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bool(bit))
    return h


def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def social_media_augment(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img.convert("RGB")
    if rng.random() < 0.45:
        w, h = out.size
        sc = rng.uniform(0.65, 0.96)
        cw, ch = max(64, int(w * sc)), max(64, int(h * sc))
        x = rng.randint(0, max(0, w - cw))
        y = rng.randint(0, max(0, h - ch))
        out = out.crop((x, y, x + cw, y + ch))
    if rng.random() < 0.4:
        w, h = out.size
        s = rng.uniform(0.5, 1.25)
        out = out.resize((max(64, int(w * s)), max(64, int(h * s))), Image.Resampling.BICUBIC)
    if rng.random() < 0.25:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4)))
    if rng.random() < 0.75:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(40, 95))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


def discover_and_dedupe(data_root: Path) -> Tuple[List[Dict[str, Any]], int]:
    samples: List[Dict[str, Any]] = []
    seen_sha = set()
    seen_dhash = set()
    dupes = 0

    for label, sub in [(0, "real"), (1, "ai")]:
        base = data_root / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            digest = sha1_file(p)
            if digest in seen_sha:
                dupes += 1
                continue
            try:
                img = Image.open(p)
                dh = dhash(img)
            except Exception:
                continue
            if dh in seen_dhash:
                dupes += 1
                continue
            seen_sha.add(digest)
            seen_dhash.add(dh)
            rel = p.relative_to(base)
            group = rel.parts[0].lower() if len(rel.parts) > 1 else "unspecified"
            samples.append({"path": str(p), "label": label, "group": group})
    return samples, dupes


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < (bins[i + 1] if i < n_bins - 1 else 1.01))
        if np.any(mask):
            ece += (np.sum(mask) / len(probs)) * abs(np.mean(y_true[mask]) - np.mean(probs[mask]))
    return float(ece)


def fit_temperature(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    p = np.clip(probs_val, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.35, 3.5, 64):
        scaled = 1.0 / (1.0 + np.exp(-np.clip(logits / t, -35, 35)))
        nll = -np.mean(y_val * np.log(np.clip(scaled, 1e-6, 1.0)) + (1 - y_val) * np.log(np.clip(1 - scaled, 1e-6, 1.0)))
        if nll < best_nll:
            best_nll, best_t = float(nll), float(t)
    return best_t


def choose_conservative_threshold(y_val: np.ndarray, probs_val: np.ndarray, target_fpr: float) -> float:
    fpr, _, thresh = roc_curve(y_val, probs_val)
    valid = thresh[fpr <= target_fpr]
    return float(valid[-1]) if len(valid) else 0.72


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> Dict[str, Any]:
    preds = (probs >= thresh).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None
    return {
        "n": int(len(y_true)),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "rocAuc": round(auc, 4) if auc is not None else None,
        "fpr": round(fp / max(1, fp + tn), 4),
        "fnr": round(fn / max(1, fn + tp), 4),
        "ece": round(expected_calibration_error(y_true, probs), 4),
        "confusionMatrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FORENSICS.AI Generator-Disjoint Training & Eval Pipeline")
    parser.add_argument("--data-dir", required=True, help="Root folder containing real/ and ai/")
    parser.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k", help="timm backbone name")
    parser.add_argument("--held-out-generators", default="flux,firefly", help="Comma-separated AI subfolders kept strictly for unseen testing")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-fpr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    import timm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples, dupes = discover_and_dedupe(Path(args.data_dir))
    held_out = {x.strip().lower() for x in args.held_out_generators.split(",") if x.strip()}
    ai_unseen = [s for s in samples if s["label"] == 1 and s["group"] in held_out]
    pool = [s for s in samples if not (s["label"] == 1 and s["group"] in held_out)]
    rng.shuffle(pool)

    n_val = max(1, int(len(pool) * 0.15))
    n_test = max(1, int(len(pool) * 0.15))
    val_set = pool[:n_val]
    test_seen = pool[n_val:n_val + n_test]
    train_set = pool[n_val + n_test:]
    test_real_only = [s for s in test_seen if s["label"] == 0]
    unseen_eval = ai_unseen + test_real_only[:len(ai_unseen)]

    tfm_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class ImgDS(Dataset):
        def __init__(self, rows: List[Dict[str, Any]], augment: bool = False):
            self.rows = rows
            self.augment = augment

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            img = Image.open(r["path"]).convert("RGB")
            if self.augment:
                img = social_media_augment(img, rng)
            return tfm_eval(img), torch.tensor(r["label"], dtype=torch.float32), r["group"]

    model = timm.create_model(args.backbone, pretrained=True, num_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(ImgDS(train_set, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    for ep in range(args.epochs):
        model.train()
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    def predict_rows(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        if not rows:
            return np.array([]), np.array([]), []
        loader = DataLoader(ImgDS(rows, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)
        ys, ps, gs = [], [], []
        model.eval()
        with torch.no_grad():
            for xb, yb, gb in loader:
                pr = torch.sigmoid(model(xb.to(device))).squeeze(1).cpu().numpy()
                ys.extend(yb.numpy().tolist())
                ps.extend(np.atleast_1d(pr).tolist())
                gs.extend(list(gb))
        return np.array(ys), np.array(ps), gs

    yv, pv, _ = predict_rows(val_set)
    temp = fit_temperature(yv, pv)
    pv_cal = 1.0 / (1.0 + np.exp(-np.clip(np.log(np.clip(pv, 1e-6, 1 - 1e-6) / (1 - np.clip(pv, 1e-6, 1 - 1e-6))) / temp, -35, 35)))
    thr_ai = choose_conservative_threshold(yv, pv_cal, args.target_fpr)

    def scale_probs(arr: np.ndarray) -> np.ndarray:
        c = np.clip(arr, 1e-6, 1 - 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(np.log(c / (1 - c)) / temp, -35, 35)))

    yt, pt, gt = predict_rows(test_seen)
    pt_cal = scale_probs(pt) if len(pt) else pt
    per_group: Dict[str, Any] = {}
    groups = defaultdict(list)
    for y, p, g in zip(yt.tolist(), pt_cal.tolist(), gt):
        groups[g].append((y, p))
    for g, vals in sorted(groups.items()):
        gy = np.array([v[0] for v in vals])
        gp = np.array([v[1] for v in vals])
        per_group[g] = {"n": len(vals), "meanProb": round(float(np.mean(gp)), 4), "flagRate": round(float(np.mean(gp >= thr_ai)), 4)}

    out_dir = Path(__file__).resolve().parent
    cal = {"primary_temperature": round(temp, 4), "secondary_temperature": 1.0, "threshold_ai": round(thr_ai, 4), "threshold_real": round(max(0.05, 1.0 - thr_ai), 4), "target_fpr": args.target_fpr}
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    report: Dict[str, Any] = {
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "backbone": args.backbone,
        "device": device,
        "duplicatesRemoved": dupes,
        "heldOutGenerators": sorted(held_out),
        "splits": {"train": len(train_set), "val": len(val_set), "testSeen": len(test_seen), "unseenEval": len(unseen_eval)},
        "calibration": cal,
        "testSeenMetrics": compute_metrics(yt, pt_cal, thr_ai) if len(yt) else None,
        "perGroupBreakdown": per_group,
    }
    if unseen_eval:
        yu, pu, _ = predict_rows(unseen_eval)
        report["unseenGeneratorMetrics"] = compute_metrics(yu, scale_probs(pu), thr_ai)

    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "model_best.pt")

    if args.export_onnx:
        import onnxruntime as ort
        dummy = torch.randn(1, 3, 224, 224, device=device)
        onnx_path = out_dir / "model_best.onnx"
        torch.onnx.export(model, dummy, str(onnx_path), input_names=["image"], output_names=["logit"], dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"image": dummy.cpu().numpy()})[0]
        pt_out = model(dummy).detach().cpu().numpy()
        report["onnxMaxAbsDiff"] = round(float(np.max(np.abs(ort_out - pt_out))), 6)
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
