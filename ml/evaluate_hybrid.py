from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ml.calibrate import (
    fit_temperature_scaling,
    apply_temperature_scaling,
    compute_ece_and_bins,
    save_calibration_artifact,
)
from ml.constants import HAM10000_CLASSES, CLASS_LABELS, IMAGE_SIZE
from ml.preprocessing import get_eval_transforms
from ml.train import HAM10000SplitDataset
from ml.hybrid_model import MobileNetEfficientNetFusion


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_dir = Path("artifacts/hybrid_mobilenet_efficientnet")
    checkpoint_path = model_dir / "model_best.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = MobileNetEfficientNetFusion(
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    print("Loaded best hybrid checkpoint.")

    df = pd.read_csv("artifacts/splits.csv")

    def make_loader(split):
        split_df = df[df["split"] == split].reset_index(drop=True)
        dataset = HAM10000SplitDataset(
            split_df,
            get_eval_transforms(IMAGE_SIZE),
        )
        loader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            num_workers=0,
        )
        return loader, len(split_df)

    def collect_logits(loader, split_name):
        logits_all = []
        labels_all = []

        with torch.no_grad():
            for batch_index, (images, targets) in enumerate(loader):
                images = images.to(device)
                logits = model(images)

                logits_all.append(logits.cpu().numpy())
                labels_all.append(targets.numpy())

                if (batch_index + 1) % 20 == 0:
                    print(
                        f"{split_name}: "
                        f"{min((batch_index + 1) * 16, len(loader.dataset))}"
                        f"/{len(loader.dataset)}"
                    )

        return np.concatenate(logits_all), np.concatenate(labels_all)

    # Fit calibration on validation data only.
    val_loader, val_count = make_loader("val")
    print(f"\nCollecting validation predictions: {val_count}")

    val_logits, val_labels = collect_logits(val_loader, "Validation")

    calibration = fit_temperature_scaling(
        val_logits,
        val_labels,
        model_version="mobilenet_efficientnet_feature_fusion",
    )

    save_calibration_artifact(
        calibration,
        model_dir / "calibration.json",
    )

    print(f"Validation temperature: {calibration.temperature:.4f}")

    # Evaluate once on the held-out test split.
    test_loader, test_count = make_loader("test")
    print(f"\nCollecting test predictions: {test_count}")

    test_logits, test_labels = collect_logits(test_loader, "Test")

    raw_probs = torch.softmax(
        torch.tensor(test_logits), dim=1
    ).numpy()

    calibrated_probs = torch.softmax(
        torch.tensor(test_logits) / calibration.temperature,
        dim=1,
    ).numpy()

    predictions = calibrated_probs.argmax(axis=1)

    accuracy = accuracy_score(test_labels, predictions)

    precision, recall, f1, support = precision_recall_fscore_support(
        test_labels,
        predictions,
        labels=list(range(len(HAM10000_CLASSES))),
        zero_division=0,
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            test_labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    weighted_f1 = precision_recall_fscore_support(
        test_labels,
        predictions,
        average="weighted",
        zero_division=0,
    )[2]

    per_class = []
    auc_values = []

    for index, code in enumerate(HAM10000_CLASSES):
        binary_labels = (test_labels == index).astype(int)
        auc = None

        if 0 < binary_labels.sum() < len(binary_labels):
            auc = float(
                roc_auc_score(binary_labels, calibrated_probs[:, index])
            )
            auc_values.append(auc)

        per_class.append({
            "code": code,
            "label": CLASS_LABELS[code],
            "precision": round(float(precision[index]), 6),
            "recall": round(float(recall[index]), 6),
            "f1_score": round(float(f1[index]), 6),
            "roc_auc": round(auc, 6) if auc is not None else None,
            "support": int(support[index]),
        })

    macro_auc = float(np.mean(auc_values)) if auc_values else None

    ece_before, _ = compute_ece_and_bins(raw_probs, test_labels)
    ece_after, reliability = compute_ece_and_bins(
        calibrated_probs, test_labels
    )

    cm = confusion_matrix(
        test_labels,
        predictions,
        labels=list(range(len(HAM10000_CLASSES))),
    ).tolist()

    results = {
        "model_name": "MobileNetV2 + EfficientNetB0 Feature Fusion",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluated_split": "test",
        "test_samples": int(test_count),
        "class_order": list(HAM10000_CLASSES),
        "calibration_temperature": calibration.temperature,
        "overall": {
            "accuracy": round(float(accuracy), 6),
            "macro_precision": round(float(macro_precision), 6),
            "macro_recall": round(float(macro_recall), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "macro_roc_auc": round(macro_auc, 6) if macro_auc is not None else None,
        },
        "per_class": per_class,
        "confusion_matrix": cm,
        "calibration": {
            "ece_before": round(float(ece_before), 6),
            "ece_after": round(float(ece_after), 6),
            "reliability_after": reliability,
        },
    }

    output_dir = Path("artifacts/hybrid_mobilenet_efficientnet")
    output_path = output_dir / "test_evaluation_metrics.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("HYBRID MODEL TEST RESULTS")
    print("=" * 55)
    print(f"Test samples : {test_count}")
    print(f"Accuracy     : {accuracy * 100:.2f}%")
    print(f"Macro F1     : {macro_f1 * 100:.2f}%")
    print(f"Macro AUC    : {macro_auc:.4f}")
    print(f"ECE          : {ece_before:.4f} -> {ece_after:.4f}")

    print("\nPer-class F1:")
    for item in per_class:
        print(f"{item['code']}: {item['f1_score']:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(cm))

    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
