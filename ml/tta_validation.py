
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from ml.calibrate import apply_temperature_scaling, load_calibration_artifact
from ml.constants import HAM10000_CLASSES, IMAGE_SIZE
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
        checkpoint_path = directory / "model_best.pt"
        calibration_path = directory / "calibration.json"

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        if checkpoint["backbone_name"] != backbone:
            raise ValueError(f"Unexpected backbone in {checkpoint_path}")

        model = build_model(
            backbone_name=backbone,
            num_classes=len(HAM10000_CLASSES),
            pretrained=False,
        ).to(device)

        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        calibration = load_calibration_artifact(calibration_path)

        models.append(model)
        calibrations.append(calibration)

        print(f"Loaded {backbone}")

    return models, calibrations


def predict_tta(models, calibrations, images, mode):
    predictions = []

    if mode == "none":
        views = [images]
    elif mode == "hflip":
        views = [images, torch.flip(images, dims=[3])]
    elif mode == "hflip_vflip":
        views = [
            images,
            torch.flip(images, dims=[3]),
            torch.flip(images, dims=[2]),
            torch.flip(images, dims=[2, 3]),
        ]
    else:
        raise ValueError(f"Unknown TTA mode: {mode}")

    for model, calibration in zip(models, calibrations):
        view_predictions = []

        for view in views:
            logits = model(view)

            probabilities = apply_temperature_scaling(
                logits,
                calibration.temperature,
            )

            view_predictions.append(probabilities)

        model_predictions = torch.stack(view_predictions).mean(dim=0)
        predictions.append(model_predictions)

    return torch.stack(predictions).mean(dim=0)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    models, calibrations = load_models(device)

    df = pd.read_csv("artifacts/splits.csv")
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    if val_df.empty:
        raise ValueError("Validation split is empty.")

    dataset = HAM10000SplitDataset(
        val_df,
        get_eval_transforms(IMAGE_SIZE),
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    modes = ["none", "hflip", "hflip_vflip"]

    results = {
        "evaluated_split": "validation",
        "samples": len(val_df),
        "models": [name for _, name in MODEL_CONFIGS],
        "results": {},
    }

    all_labels = []
    all_predictions = {mode: [] for mode in modes}

    print(f"Validation images: {len(val_df)}")
    print("Running TTA comparisons...")

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader):
            images = images.to(device)

            for mode in modes:
                probabilities = predict_tta(
                    models,
                    calibrations,
                    images,
                    mode,
                )

                predictions = probabilities.argmax(dim=1)

                all_predictions[mode].extend(
                    predictions.cpu().numpy().tolist()
                )

            all_labels.extend(targets.numpy().tolist())

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed "
                    f"{min((batch_index + 1) * 16, len(val_df))}"
                    f"/{len(val_df)}"
                )

    labels = np.array(all_labels)

    for mode in modes:
        predictions = np.array(all_predictions[mode])

        accuracy = accuracy_score(labels, predictions)
        macro_f1 = f1_score(
            labels,
            predictions,
            labels=list(range(len(HAM10000_CLASSES))),
            average="macro",
            zero_division=0,
        )

        results["results"][mode] = {
            "accuracy": round(float(accuracy), 6),
            "macro_f1": round(float(macro_f1), 6),
        }

    output_dir = Path("artifacts/tta_validation")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "tta_validation_results.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 50)
    print("VALIDATION TTA COMPARISON")
    print("=" * 50)

    for mode, metrics in results["results"].items():
        print(
            f"{mode:15s} | "
            f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
            f"Macro F1: {metrics['macro_f1'] * 100:.2f}%"
        )

    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
