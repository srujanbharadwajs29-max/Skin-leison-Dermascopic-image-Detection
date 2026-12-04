"""Untouched test-set scientific evaluation producing artifacts/evaluation_metrics.json.

Computes:
- Accuracy, Macro/Weighted Precision, Recall, F1-score, Per-class metrics
- Canonical 7x7 Confusion Matrix
- Per-class & Macro One-vs-Rest ROC-AUC
- Pre-calibration vs Post-calibration ECE and 10-bin Reliability Diagrams
- Measured inference latency (ms) and model size (MB)
- Representative correct and incorrect qualitative examples with genuine Grad-CAM outputs
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from ml.calibrate import (
    apply_temperature_scaling,
    compute_ece_and_bins,
    load_calibration_artifact,
)
from ml.constants import CLASS_LABELS, CLASS_TO_INDEX, HAM10000_CLASSES, IMAGE_SIZE
from ml.gradcam import GradCAMGenerator, pil_to_png_data_url
from ml.model import build_model
from ml.preprocessing import get_eval_transforms, preprocess_pil_for_inference
from ml.train import HAM10000SplitDataset


def evaluate_on_test_set(
    splits_csv: Path,
    artifacts_dir: Path,
    batch_size: int = 32,
    max_qualitative_each: int = 3,
) -> dict[str, Any]:
    checkpoint_path = artifacts_dir / "model_best.pt"
    calibration_path = artifacts_dir / "calibration.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint missing at {checkpoint_path}")
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration artifact missing at {calibration_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    calibration = load_calibration_artifact(calibration_path)

    model = build_model(
        backbone_name=checkpoint["backbone_name"],
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    df = pd.read_csv(splits_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_loader = DataLoader(
        HAM10000SplitDataset(test_df, get_eval_transforms(IMAGE_SIZE)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in test_loader:
            logits = model(images.to(device))
            all_logits.append(logits.cpu().numpy())
            all_labels.append(targets.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)

    logits_tensor = torch.tensor(logits_np, dtype=torch.float32)
    raw_probs = torch.softmax(logits_tensor, dim=1).numpy()
    cal_probs = apply_temperature_scaling(logits_tensor, calibration.temperature).numpy()
    preds_np = np.argmax(cal_probs, axis=1)

    accuracy = float(accuracy_score(labels_np, preds_np))
    prec, rec, f1, support = precision_recall_fscore_support(
        labels_np,
        preds_np,
        labels=list(range(len(HAM10000_CLASSES))),
        zero_division=0,
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        labels_np, preds_np, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        labels_np, preds_np, average="weighted", zero_division=0
    )

    cm = confusion_matrix(
        labels_np, preds_np, labels=list(range(len(HAM10000_CLASSES)))
    ).tolist()

    # Per-class and macro One-vs-Rest ROC-AUC
    per_class_roc_auc: dict[str, float | None] = {}
    valid_aucs: list[float] = []
    for idx, code in enumerate(HAM10000_CLASSES):
        binary_true = (labels_np == idx).astype(int)
        if binary_true.sum() > 0 and binary_true.sum() < len(binary_true):
            auc_val = float(roc_auc_score(binary_true, cal_probs[:, idx]))
            per_class_roc_auc[code] = round(auc_val, 6)
            valid_aucs.append(auc_val)
        else:
            per_class_roc_auc[code] = None
    macro_roc_auc = round(float(np.mean(valid_aucs)), 6) if valid_aucs else None

    ece_raw, reliability_raw = compute_ece_and_bins(raw_probs, labels_np, n_bins=10)
    ece_cal, reliability_cal = compute_ece_and_bins(cal_probs, labels_np, n_bins=10)

    # Measure single-image inference latency on CPU/GPU over 25 untouched test images
    latency_samples_ms: list[float] = []
    for i in range(min(25, len(test_df))):
        with Image.open(test_df.iloc[i]["image_path"]) as img:
            tensor = preprocess_pil_for_inference(img, IMAGE_SIZE).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(tensor)
        latency_samples_ms.append((time.perf_counter() - t0) * 1000.0)

    # Representative qualitative examples with genuine Grad-CAM
    gradcam = GradCAMGenerator(model)
    correct_examples: list[dict[str, Any]] = []
    incorrect_examples: list[dict[str, Any]] = []

    try:
        for row_idx in range(len(test_df)):
            if (
                len(correct_examples) >= max_qualitative_each
                and len(incorrect_examples) >= max_qualitative_each
            ):
                break
            true_idx = int(labels_np[row_idx])
            pred_idx = int(preds_np[row_idx])
            is_correct = true_idx == pred_idx
            if is_correct and len(correct_examples) >= max_qualitative_each:
                continue
            if (not is_correct) and len(incorrect_examples) >= max_qualitative_each:
                continue

            row = test_df.iloc[row_idx]
            with Image.open(row["image_path"]) as img:
                thumb = img.convert("RGB").resize((224, 224))
            tensor = preprocess_pil_for_inference(thumb, IMAGE_SIZE).to(device)
            _, _, heatmap_img, overlay_img = gradcam.generate(
                tensor, thumb, target_class_idx=pred_idx, alpha=0.45
            )
            example_record = {
                "image_id": str(row["image_id"]),
                "true_class": HAM10000_CLASSES[true_idx],
                "predicted_class": HAM10000_CLASSES[pred_idx],
                "raw_confidence": round(float(raw_probs[row_idx, pred_idx]), 6),
                "calibrated_confidence": round(float(cal_probs[row_idx, pred_idx]), 6),
                "original_data_url": pil_to_png_data_url(thumb),
                "heatmap_data_url": pil_to_png_data_url(heatmap_img),
                "overlay_data_url": pil_to_png_data_url(overlay_img),
            }
            if is_correct:
                correct_examples.append(example_record)
            else:
                incorrect_examples.append(example_record)
    finally:
        gradcam.remove_hooks()

    model_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 3)
    per_class_metrics = [
        {
            "code": code,
            "label": CLASS_LABELS[code],
            "precision": round(float(prec[i]), 6),
            "recall": round(float(rec[i]), 6),
            "f1_score": round(float(f1[i]), 6),
            "roc_auc": per_class_roc_auc[code],
            "support": int(support[i]),
        }
        for i, code in enumerate(HAM10000_CLASSES)
    ]

    metrics_payload: dict[str, Any] = {
        "model_version": checkpoint["model_version"],
        "backbone_name": checkpoint["backbone_name"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluated_split": "test",
        "test_samples": int(len(labels_np)),
        "class_order": list(HAM10000_CLASSES),
        "overall": {
            "accuracy": round(accuracy, 6),
            "macro_precision": round(float(macro_prec), 6),
            "macro_recall": round(float(macro_rec), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_precision": round(float(weighted_prec), 6),
            "weighted_recall": round(float(weighted_rec), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "macro_roc_auc": macro_roc_auc,
        },
        "per_class": per_class_metrics,
        "confusion_matrix": cm,
        "calibration": {
            "method": calibration.method,
            "temperature": calibration.temperature,
            "ece_before": round(ece_raw, 6),
            "ece_after": round(ece_cal, 6),
            "ece_reduction": round(ece_raw - ece_cal, 6),
            "reliability_before": reliability_raw,
            "reliability_after": reliability_cal,
        },
        "efficiency": {
            "model_size_mb": model_size_mb,
            "mean_inference_ms": round(float(np.mean(latency_samples_ms)), 3),
            "median_inference_ms": round(float(np.median(latency_samples_ms)), 3),
            "device": str(device),
        },
        "segmentation": {
            "implemented": False,
            "reason": "Compatible HAM10000 pixel-level lesion masks were not bundled in the standard classification split; documented as optional future component.",
        },
        "qualitative_examples": {
            "correct": correct_examples,
            "incorrect": incorrect_examples,
        },
    }

    output_path = artifacts_dir / "evaluation_metrics.json"
    output_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained HAM10000 model on untouched test set.")
    parser.add_argument("--splits-csv", type=Path, default=Path("artifacts/splits.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    result = evaluate_on_test_set(args.splits_csv, args.artifacts_dir, batch_size=args.batch_size)
    print(
        f"Test Evaluation Complete | Accuracy={result['overall']['accuracy']:.4f} "
        f"| Macro F1={result['overall']['macro_f1']:.4f} "
        f"| ECE {result['calibration']['ece_before']:.4f} -> {result['calibration']['ece_after']:.4f}"
    )


if __name__ == "__main__":
    main()
