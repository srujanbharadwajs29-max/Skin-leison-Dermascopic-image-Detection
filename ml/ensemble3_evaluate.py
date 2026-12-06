"""Four-model soft-voting ensemble evaluation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
from ml.constants import CLASS_LABELS, HAM10000_CLASSES, IMAGE_SIZE
from ml.model import build_model
from ml.preprocessing import get_eval_transforms
from ml.train import HAM10000SplitDataset


def load_trained_model(artifacts_dir, expected_backbone, device):
    checkpoint_path = artifacts_dir / "model_best.pt"
    calibration_path = artifacts_dir / "calibration.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    if not calibration_path.exists():
        raise FileNotFoundError(f"Missing calibration: {calibration_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    actual_backbone = checkpoint["backbone_name"]

    if actual_backbone != expected_backbone:
        raise ValueError(
            f"Expected {expected_backbone}, found {actual_backbone}"
        )

    model = build_model(
        backbone_name=actual_backbone,
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    calibration = load_calibration_artifact(calibration_path)

    print(
        f"Loaded {actual_backbone} | "
        f"Temperature={calibration.temperature:.4f}"
    )

    return model, calibration


def evaluate_ensemble(
    splits_csv,
    efficientnet_dir,
    mobilenet_dir,
    mobilenet_v3_dir,
    shufflenet_dir,
    output_dir,
    batch_size=16,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nEvaluation device: {device}")
    print("\nLoading four trained models...")

    models = []
    calibrations = []

    model_configs = [
        (efficientnet_dir, "efficientnet_b0"),
        (mobilenet_dir, "mobilenet_v2"),
        (mobilenet_v3_dir, "mobilenet_v3_large"),
        (shufflenet_dir, "shufflenet_v2"),
    ]

    for directory, backbone in model_configs:
        model, calibration = load_trained_model(
            directory, backbone, device
        )
        models.append(model)
        calibrations.append(calibration)

    print("\nLoading held-out test dataset...")

    df = pd.read_csv(splits_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if test_df.empty:
        raise ValueError("No test images found in splits CSV.")

    test_dataset = HAM10000SplitDataset(
        test_df,
        get_eval_transforms(IMAGE_SIZE),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_probs = []
    all_raw_probs = []
    all_labels = []

    print(f"Test images: {len(test_df)}")
    print("\nRunning four-model soft voting...")

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(test_loader):
            images = images.to(device)

            calibrated_predictions = []
            raw_predictions = []

            for model, calibration in zip(models, calibrations):
                logits = model(images)

                calibrated = apply_temperature_scaling(
                    logits,
                    calibration.temperature,
                )

                raw = torch.softmax(logits, dim=1)

                calibrated_predictions.append(calibrated)
                raw_predictions.append(raw)

            ensemble_probs = torch.stack(
                calibrated_predictions
            ).mean(dim=0)

            raw_ensemble = torch.stack(
                raw_predictions
            ).mean(dim=0)

            all_probs.append(ensemble_probs.cpu().numpy())
            all_raw_probs.append(raw_ensemble.cpu().numpy())
            all_labels.append(targets.numpy())

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed "
                    f"{min((batch_index + 1) * batch_size, len(test_df))}"
                    f"/{len(test_df)} images"
                )

    probs = np.concatenate(all_probs, axis=0)
    raw_probs = np.concatenate(all_raw_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    predictions = np.argmax(probs, axis=1)

    accuracy = accuracy_score(labels, predictions)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=list(range(len(HAM10000_CLASSES))),
            zero_division=0,
        )
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(HAM10000_CLASSES))),
    ).tolist()

    per_class_auc = {}
    valid_auc = []

    for index, code in enumerate(HAM10000_CLASSES):
        binary_labels = (labels == index).astype(int)

        if 0 < binary_labels.sum() < len(binary_labels):
            auc = float(
                roc_auc_score(binary_labels, probs[:, index])
            )
            per_class_auc[code] = round(auc, 6)
            valid_auc.append(auc)
        else:
            per_class_auc[code] = None

    macro_auc = (
        round(float(np.mean(valid_auc)), 6)
        if valid_auc else None
    )

    ece_raw, reliability_raw = compute_ece_and_bins(
        raw_probs, labels, n_bins=10
    )

    ece_cal, reliability_cal = compute_ece_and_bins(
        probs, labels, n_bins=10
    )

    per_class_metrics = []

    for index, code in enumerate(HAM10000_CLASSES):
        per_class_metrics.append({
            "code": code,
            "label": CLASS_LABELS[code],
            "precision": round(float(precision[index]), 6),
            "recall": round(float(recall[index]), 6),
            "f1_score": round(float(f1[index]), 6),
            "roc_auc": per_class_auc[code],
            "support": int(support[index]),
        })

    results = {
        "model_name": (
            "EfficientNetB0 + MobileNetV2 + "
            "MobileNetV3-Large + ShuffleNetV2"
        ),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluated_split": "test",
        "test_samples": int(len(labels)),
        "class_order": list(HAM10000_CLASSES),
        "ensemble_method": (
            "Average of four individually temperature-calibrated "
            "class probability distributions"
        ),
        "calibration_temperatures": {
            backbone: calibration.temperature
            for (_, backbone), calibration in zip(
                model_configs, calibrations
            )
        },
        "overall": {
            "accuracy": round(float(accuracy), 6),
            "macro_precision": round(float(macro_precision), 6),
            "macro_recall": round(float(macro_recall), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_precision": round(float(weighted_precision), 6),
            "weighted_recall": round(float(weighted_recall), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "macro_roc_auc": macro_auc,
        },
        "per_class": per_class_metrics,
        "confusion_matrix": cm,
        "calibration": {
            "ece_before": round(float(ece_raw), 6),
            "ece_after": round(float(ece_cal), 6),
            "ece_reduction": round(float(ece_raw - ece_cal), 6),
            "reliability_before": reliability_raw,
            "reliability_after": reliability_cal,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "ensemble4_evaluation_metrics.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("FOUR-MODEL ENSEMBLE TEST RESULTS")
    print("=" * 55)
    print(f"Test samples : {len(labels)}")
    print(f"Accuracy     : {accuracy * 100:.2f}%")
    print(f"Macro F1     : {macro_f1 * 100:.2f}%")
    print(f"Macro AUC    : {macro_auc}")
    print(f"ECE          : {ece_raw:.4f} -> {ece_cal:.4f}")

    print("\nPer-class F1 scores:")
    for item in per_class_metrics:
        print(
            f"{item['code']} ({item['label']}): "
            f"{item['f1_score']:.4f}"
        )

    print("\nConfusion Matrix:")
    print(np.array(cm))

    print(f"\nResults saved to: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate four-model soft voting ensemble."
    )

    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=Path("artifacts/splits.csv"),
    )

    parser.add_argument(
        "--efficientnet-dir",
        type=Path,
        default=Path("artifacts"),
    )

    parser.add_argument(
        "--mobilenet-dir",
        type=Path,
        default=Path("artifacts/mobilenet_v2"),
    )

    parser.add_argument(
        "--mobilenet-v3-dir",
        type=Path,
        default=Path("artifacts/mobilenet_v3_large"),
    )

    parser.add_argument(
        "--shufflenet-dir",
        type=Path,
        default=Path("artifacts/shufflenet_v2"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/ensemble4"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    evaluate_ensemble(
        splits_csv=args.splits_csv,
        efficientnet_dir=args.efficientnet_dir,
        mobilenet_dir=args.mobilenet_dir,
        mobilenet_v3_dir=args.mobilenet_v3_dir,
        shufflenet_dir=args.shufflenet_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()