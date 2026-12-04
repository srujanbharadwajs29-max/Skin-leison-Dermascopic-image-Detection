"""Soft Voting Ensemble evaluation for EfficientNetB0 + MobileNetV2."""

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
from ml.constants import (
    CLASS_LABELS,
    HAM10000_CLASSES,
    IMAGE_SIZE,
)
from ml.model import build_model
from ml.preprocessing import get_eval_transforms
from ml.train import HAM10000SplitDataset


def load_trained_model(artifacts_dir, device):
    """Load a trained model and its validation calibration artifact."""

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

    model = build_model(
        backbone_name=checkpoint["backbone_name"],
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    calibration = load_calibration_artifact(calibration_path)

    print(
        f"Loaded {checkpoint['backbone_name']} | "
        f"Temperature={calibration.temperature:.4f}"
    )

    return model, calibration, checkpoint


def evaluate_ensemble(
    splits_csv: Path,
    efficientnet_dir: Path,
    mobilenet_dir: Path,
    output_dir: Path,
    batch_size: int = 16,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nEvaluation device: {device}")
    print("\nLoading both trained models...")

    efficientnet, eff_cal, eff_checkpoint = load_trained_model(
        efficientnet_dir, device
    )

    mobilenet, mob_cal, mob_checkpoint = load_trained_model(
        mobilenet_dir, device
    )

    if eff_checkpoint["backbone_name"] != "efficientnet_b0":
        raise ValueError("First checkpoint is not EfficientNetB0.")

    if mob_checkpoint["backbone_name"] != "mobilenet_v2":
        raise ValueError("Second checkpoint is not MobileNetV2.")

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

    all_ensemble_probs = []
    all_raw_probs = []
    all_labels = []

    print(f"Test images: {len(test_df)}")
    print("\nRunning Soft Voting evaluation...")

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(test_loader):

            images = images.to(device)

            # EfficientNetB0 predictions
            eff_logits = efficientnet(images)

            # MobileNetV2 predictions
            mob_logits = mobilenet(images)

            # Individual temperature calibration.
            eff_probs = apply_temperature_scaling(
                eff_logits,
                eff_cal.temperature,
            )

            mob_probs = apply_temperature_scaling(
                mob_logits,
                mob_cal.temperature,
            )

            # Soft Voting: average calibrated class probabilities.
            ensemble_probs = (eff_probs + mob_probs) / 2.0

            # Also calculate uncalibrated probability average
            # for comparison.
            eff_raw = torch.softmax(eff_logits, dim=1)
            mob_raw = torch.softmax(mob_logits, dim=1)

            raw_ensemble = (eff_raw + mob_raw) / 2.0

            all_ensemble_probs.append(
                ensemble_probs.cpu().numpy()
            )

            all_raw_probs.append(
                raw_ensemble.cpu().numpy()
            )

            all_labels.append(targets.numpy())

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed "
                    f"{min((batch_index + 1) * batch_size, len(test_df))}"
                    f"/{len(test_df)} images"
                )

    # Combine all batches.
    ensemble_probs = np.concatenate(
        all_ensemble_probs,
        axis=0,
    )

    raw_probs = np.concatenate(
        all_raw_probs,
        axis=0,
    )

    labels = np.concatenate(
        all_labels,
        axis=0,
    )

    # Final ensemble predictions.
    predictions = np.argmax(
        ensemble_probs,
        axis=1,
    )

    # Overall metrics.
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

    # Confusion matrix.
    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(HAM10000_CLASSES))),
    ).tolist()

    # Per-class ROC-AUC.
    per_class_auc = {}
    valid_auc = []

    for index, code in enumerate(HAM10000_CLASSES):

        binary_labels = (labels == index).astype(int)

        if (
            binary_labels.sum() > 0
            and binary_labels.sum() < len(binary_labels)
        ):
            auc = float(
                roc_auc_score(
                    binary_labels,
                    ensemble_probs[:, index],
                )
            )

            per_class_auc[code] = round(auc, 6)
            valid_auc.append(auc)

        else:
            per_class_auc[code] = None

    macro_auc = (
        round(float(np.mean(valid_auc)), 6)
        if valid_auc
        else None
    )

    # Calibration evaluation.
    ece_raw, reliability_raw = compute_ece_and_bins(
        raw_probs,
        labels,
        n_bins=10,
    )

    ece_cal, reliability_cal = compute_ece_and_bins(
        ensemble_probs,
        labels,
        n_bins=10,
    )

    # Per-class report.
    per_class_metrics = []

    for index, code in enumerate(HAM10000_CLASSES):

        per_class_metrics.append(
            {
                "code": code,
                "label": CLASS_LABELS[code],
                "precision": round(float(precision[index]), 6),
                "recall": round(float(recall[index]), 6),
                "f1_score": round(float(f1[index]), 6),
                "roc_auc": per_class_auc[code],
                "support": int(support[index]),
            }
        )

    # Results.
    results = {
        "model_name": "EfficientNetB0 + MobileNetV2 Soft Voting",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluated_split": "test",
        "test_samples": int(len(labels)),
        "class_order": list(HAM10000_CLASSES),

        "ensemble_method": (
            "Average of individually temperature-calibrated "
            "class probabilities"
        ),

        "calibration_temperatures": {
            "efficientnet_b0": eff_cal.temperature,
            "mobilenet_v2": mob_cal.temperature,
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

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "ensemble_evaluation_metrics.json"
    )

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("SOFT VOTING ENSEMBLE TEST RESULTS")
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
        description="Evaluate EfficientNetB0 + MobileNetV2 Soft Voting."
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
        "--output-dir",
        type=Path,
        default=Path("artifacts/ensemble"),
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
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()