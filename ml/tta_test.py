
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader

from ml.calibrate import (
    apply_temperature_scaling,
    compute_ece_and_bins,
    load_calibration_artifact,
)
from ml.constants import HAM10000_CLASSES, CLASS_LABELS, IMAGE_SIZE
from ml.model import build_model
from ml.preprocessing import get_eval_transforms
from ml.train import HAM10000SplitDataset


MODEL_CONFIGS = [
    (Path("artifacts"), "efficientnet_b0"),
    (Path("artifacts/mobilenet_v2"), "mobilenet_v2"),
    (Path("artifacts/mobilenet_v3_large"), "mobilenet_v3_large"),
]


def load_models(device):
    models = []
    calibrations = []

    for directory, backbone in MODEL_CONFIGS:
        checkpoint = torch.load(
            directory / "model_best.pt",
            map_location=device,
            weights_only=False,
        )

        if checkpoint["backbone_name"] != backbone:
            raise ValueError(f"Unexpected model: {backbone}")

        model = build_model(
            backbone_name=backbone,
            num_classes=len(HAM10000_CLASSES),
            pretrained=False,
        ).to(device)

        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        calibration = load_calibration_artifact(
            directory / "calibration.json"
        )

        models.append(model)
        calibrations.append(calibration)

        print(f"Loaded {backbone}")

    return models, calibrations


def predict_ensemble(models, calibrations, images):
    views = [
        images,
        torch.flip(images, dims=[3]),
        torch.flip(images, dims=[2]),
        torch.flip(images, dims=[2, 3]),
    ]

    model_predictions = []

    for model, calibration in zip(models, calibrations):
        view_predictions = []

        for view in views:
            logits = model(view)

            probabilities = apply_temperature_scaling(
                logits,
                calibration.temperature,
            )

            view_predictions.append(probabilities)

        averaged_views = torch.stack(view_predictions).mean(dim=0)
        model_predictions.append(averaged_views)

    return torch.stack(model_predictions).mean(dim=0)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Evaluation device: {device}")

    models, calibrations = load_models(device)

    df = pd.read_csv("artifacts/splits.csv")
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if test_df.empty:
        raise ValueError("Test split is empty.")

    dataset = HAM10000SplitDataset(
        test_df,
        get_eval_transforms(IMAGE_SIZE),
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    all_probabilities = []
    all_labels = []

    print(f"Test images: {len(test_df)}")
    print("Running three-model ensemble with four-view TTA...")

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader):
            images = images.to(device)

            probabilities = predict_ensemble(
                models,
                calibrations,
                images,
            )

            all_probabilities.append(probabilities.cpu().numpy())
            all_labels.append(targets.numpy())

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed "
                    f"{min((batch_index + 1) * 16, len(test_df))}"
                    f"/{len(test_df)}"
                )

    probs = np.concatenate(all_probabilities)
    labels = np.concatenate(all_labels)

    predictions = np.argmax(probs, axis=1)

    accuracy = accuracy_score(labels, predictions)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    weighted_f1 = f1_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0,
    )

    per_class_precision, per_class_recall, per_class_f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=list(range(len(HAM10000_CLASSES))),
            zero_division=0,
        )
    )

    auc_values = []

    for index in range(len(HAM10000_CLASSES)):
        binary_labels = (labels == index).astype(int)

        if 0 < binary_labels.sum() < len(labels):
            auc_values.append(
                roc_auc_score(binary_labels, probs[:, index])
            )

    macro_auc = float(np.mean(auc_values)) if auc_values else None

    ece, reliability = compute_ece_and_bins(
        probs,
        labels,
        n_bins=10,
    )

    per_class = []

    for index, code in enumerate(HAM10000_CLASSES):
        per_class.append({
            "class": code,
            "label": CLASS_LABELS[code],
            "precision": round(float(per_class_precision[index]), 4),
            "recall": round(float(per_class_recall[index]), 4),
            "f1": round(float(per_class_f1[index]), 4),
            "support": int(support[index]),
        })

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(HAM10000_CLASSES))),
    ).tolist()

    results = {
        "model": "EfficientNetB0 + MobileNetV2 + MobileNetV3-Large",
        "method": "Four-view horizontal and vertical flip TTA",
        "evaluated_split": "test",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "samples": len(labels),
        "overall": {
            "accuracy": round(float(accuracy), 6),
            "macro_precision": round(float(macro_precision), 6),
            "macro_recall": round(float(macro_recall), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "macro_auc": round(float(macro_auc), 6) if macro_auc else None,
            "ece": round(float(ece), 6),
        },
        "per_class": per_class,
        "confusion_matrix": cm,
        "reliability": reliability,
    }

    output_dir = Path("artifacts/tta_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "tta_test_metrics.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("THREE-MODEL ENSEMBLE WITH TTA — TEST RESULTS")
    print("=" * 55)
    print(f"Test samples : {len(labels)}")
    print(f"Accuracy     : {accuracy * 100:.2f}%")
    print(f"Macro F1     : {macro_f1 * 100:.2f}%")
    print(f"Macro AUC    : {macro_auc:.4f}" if macro_auc else "Macro AUC: N/A")
    print(f"ECE          : {ece:.4f}")

    print("\nPer-class F1:")
    for item in per_class:
        print(f"{item['class']}: {item['f1']:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(cm))

    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
