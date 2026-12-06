"""Validation-based optimization of a three-model ensemble."""

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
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


MODEL_CONFIGS = [
    (Path("artifacts"), "efficientnet_b0"),
    (Path("artifacts/mobilenet_v2"), "mobilenet_v2"),
    (Path("artifacts/mobilenet_v3_large"), "mobilenet_v3_large"),
]


def load_models(device):
    models = []
    calibrations = []

    for directory, expected_backbone in MODEL_CONFIGS:
        checkpoint_path = directory / "model_best.pt"
        calibration_path = directory / "calibration.json"

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        if not calibration_path.exists():
            raise FileNotFoundError(calibration_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        if checkpoint["backbone_name"] != expected_backbone:
            raise ValueError(
                f"Expected {expected_backbone}, "
                f"found {checkpoint['backbone_name']}"
            )

        model = build_model(
            backbone_name=expected_backbone,
            num_classes=len(HAM10000_CLASSES),
            pretrained=False,
        ).to(device)

        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        calibration = load_calibration_artifact(calibration_path)

        models.append(model)
        calibrations.append(calibration)

        print(
            f"Loaded {expected_backbone} | "
            f"Temperature={calibration.temperature:.4f}"
        )

    return models, calibrations


def collect_predictions(
    models,
    calibrations,
    dataframe,
    batch_size,
    device,
    split_name,
):
    dataset = HAM10000SplitDataset(
        dataframe,
        get_eval_transforms(IMAGE_SIZE),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    predictions = [[] for _ in models]
    all_labels = []

    print(f"\nCollecting {split_name} predictions: {len(dataframe)} images")

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader):
            images = images.to(device)

            for index, (model, calibration) in enumerate(
                zip(models, calibrations)
            ):
                logits = model(images)

                probabilities = apply_temperature_scaling(
                    logits,
                    calibration.temperature,
                )

                predictions[index].append(
                    probabilities.cpu().numpy()
                )

            all_labels.append(targets.numpy())

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed "
                    f"{min((batch_index + 1) * batch_size, len(dataframe))}"
                    f"/{len(dataframe)}"
                )

    predictions = np.stack(
        [
            np.concatenate(model_predictions, axis=0)
            for model_predictions in predictions
        ],
        axis=0,
    )

    labels = np.concatenate(all_labels)

    return predictions, labels


def optimize_weights(validation_probs, labels):
    """Search weights in 2% increments using validation Macro F1."""

    best_weights = None
    best_f1 = -1
    best_accuracy = -1

    steps = 50

    print("\nOptimizing ensemble weights on validation data...")

    for first in range(steps + 1):
        for second in range(steps - first + 1):
            third = steps - first - second

            weights = np.array(
                [first, second, third],
                dtype=np.float64,
            ) / steps

            ensemble_probs = np.tensordot(
                weights,
                validation_probs,
                axes=(0, 0),
            )

            predictions = np.argmax(ensemble_probs, axis=1)

            macro_f1 = f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )

            accuracy = accuracy_score(labels, predictions)

            if (
                macro_f1 > best_f1 + 1e-12
                or (
                    np.isclose(macro_f1, best_f1)
                    and accuracy > best_accuracy
                )
            ):
                best_f1 = macro_f1
                best_accuracy = accuracy
                best_weights = weights.copy()

    print("\nBest validation weights:")

    for (_, name), weight in zip(MODEL_CONFIGS, best_weights):
        print(f"{name}: {weight:.2f}")

    print(f"Validation Macro F1: {best_f1:.4f}")
    print(f"Validation Accuracy: {best_accuracy:.4f}")

    return best_weights, best_f1, best_accuracy


def calculate_metrics(probabilities, labels):
    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=list(range(len(HAM10000_CLASSES))),
            zero_division=0,
        )
    )

    per_class_auc = {}
    valid_auc = []

    for index, code in enumerate(HAM10000_CLASSES):
        binary_labels = (labels == index).astype(int)

        if 0 < binary_labels.sum() < len(labels):
            auc = float(
                roc_auc_score(
                    binary_labels,
                    probabilities[:, index],
                )
            )

            per_class_auc[code] = round(auc, 6)
            valid_auc.append(auc)
        else:
            per_class_auc[code] = None

    macro_auc = (
        round(float(np.mean(valid_auc)), 6)
        if valid_auc else None
    )

    ece, reliability = compute_ece_and_bins(
        probabilities,
        labels,
        n_bins=10,
    )

    per_class = []

    for index, code in enumerate(HAM10000_CLASSES):
        per_class.append({
            "code": code,
            "label": CLASS_LABELS[code],
            "precision": round(float(precision[index]), 6),
            "recall": round(float(recall[index]), 6),
            "f1_score": round(float(f1[index]), 6),
            "roc_auc": per_class_auc[code],
            "support": int(support[index]),
        })

    return {
        "accuracy": round(float(accuracy), 6),
        "macro_f1": round(float(macro_f1), 6),
        "macro_roc_auc": macro_auc,
        "ece": round(float(ece), 6),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=list(range(len(HAM10000_CLASSES))),
        ).tolist(),
        "reliability": reliability,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=Path("artifacts/splits.csv"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/optimized_ensemble"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    models, calibrations = load_models(device)

    dataframe = pd.read_csv(args.splits_csv)

    validation_df = dataframe[
        dataframe["split"] == "val"
    ].reset_index(drop=True)

    test_df = dataframe[
        dataframe["split"] == "test"
    ].reset_index(drop=True)

    if validation_df.empty or test_df.empty:
        raise ValueError("Validation or test split is empty.")

    # Step 1: Collect validation predictions.
    validation_probs, validation_labels = collect_predictions(
        models,
        calibrations,
        validation_df,
        args.batch_size,
        device,
        "validation",
    )

    # Step 2: Optimize weights using validation Macro F1.
    weights, validation_f1, validation_accuracy = optimize_weights(
        validation_probs,
        validation_labels,
    )

    # Save selected weights.
    args.output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = args.output_dir / "optimized_weights.json"

    weights_data = {
        "model_weights": {
            name: float(weight)
            for (_, name), weight in zip(MODEL_CONFIGS, weights)
        },
        "optimization_metric": "validation_macro_f1",
        "validation_macro_f1": float(validation_f1),
        "validation_accuracy": float(validation_accuracy),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    weights_path.write_text(
        json.dumps(weights_data, indent=2),
        encoding="utf-8",
    )

    # Step 3: Only now collect held-out test predictions.
    test_probs, test_labels = collect_predictions(
        models,
        calibrations,
        test_df,
        args.batch_size,
        device,
        "test",
    )

    # Optimized ensemble.
    optimized_probs = np.tensordot(
        weights,
        test_probs,
        axes=(0, 0),
    )

    optimized_metrics = calculate_metrics(
        optimized_probs,
        test_labels,
    )

    # Equal-weight baseline.
    equal_probs = np.mean(test_probs, axis=0)

    equal_metrics = calculate_metrics(
        equal_probs,
        test_labels,
    )

    results = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": len(test_labels),
        "optimization_metric": "validation_macro_f1",
        "selected_weights": weights_data["model_weights"],
        "validation": {
            "macro_f1": validation_f1,
            "accuracy": validation_accuracy,
        },
        "test_optimized_weights": optimized_metrics,
        "test_equal_weights": equal_metrics,
    }

    results_path = (
        args.output_dir / "optimized_ensemble_metrics.json"
    )

    results_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("OPTIMIZED THREE-MODEL ENSEMBLE TEST RESULTS")
    print("=" * 55)

    print("\nOptimized weights:")
    for name, weight in weights_data["model_weights"].items():
        print(f"{name}: {weight:.2f}")

    print("\nTest comparison:")
    print(
        f"Equal-weight accuracy: "
        f"{equal_metrics['accuracy'] * 100:.2f}%"
    )
    print(
        f"Optimized accuracy:    "
        f"{optimized_metrics['accuracy'] * 100:.2f}%"
    )
    print(
        f"Equal-weight Macro F1: "
        f"{equal_metrics['macro_f1'] * 100:.2f}%"
    )
    print(
        f"Optimized Macro F1:    "
        f"{optimized_metrics['macro_f1'] * 100:.2f}%"
    )
    print(
        f"Optimized Macro AUC:   "
        f"{optimized_metrics['macro_roc_auc']}"
    )
    print(
        f"Optimized ECE:         "
        f"{optimized_metrics['ece']}"
    )

    print(f"\nWeights saved: {weights_path}")
    print(f"Results saved: {results_path}")


if __name__ == "__main__":
    main()