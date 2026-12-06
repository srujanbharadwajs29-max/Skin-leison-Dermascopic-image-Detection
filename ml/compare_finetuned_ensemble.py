from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from ml.calibrate import (
    apply_temperature_scaling,
    fit_temperature_scaling,
    load_calibration_artifact,
    save_calibration_artifact,
)
from ml.constants import HAM10000_CLASSES, IMAGE_SIZE
from ml.model import build_model
from ml.preprocessing import get_eval_transforms
from ml.train import HAM10000SplitDataset


def load_model(directory, backbone, device):
    checkpoint = torch.load(
        directory / "model_best.pt",
        map_location=device,
        weights_only=False,
    )
    if checkpoint["backbone_name"] != backbone:
        raise ValueError(f"Unexpected backbone in {directory}")

    model = build_model(
        backbone_name=backbone,
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    configs = [
        (Path("artifacts"), "efficientnet_b0"),
        (Path("artifacts/mobilenet_v2"), "mobilenet_v2"),
        (Path("artifacts/mobilenet_v3_large"), "mobilenet_v3_large"),
    ]

    baseline_models = []
    baseline_temps = []

    for directory, backbone in configs:
        model = load_model(directory, backbone, device)
        calibration = load_calibration_artifact(directory / "calibration.json")
        baseline_models.append(model)
        baseline_temps.append(calibration.temperature)
        print(f"Loaded original {backbone}")

    finetuned_model = load_model(
        Path("artifacts/mobilenet_v3_finetuned"),
        "mobilenet_v3_large",
        device,
    )
    print("Loaded fine-tuned MobileNetV3-Large")

    df = pd.read_csv("artifacts/splits.csv")
    val_df = df[df["split"] == "val"].reset_index(drop=True)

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

    labels_all = []
    baseline_probabilities = []
    finetuned_raw_logits = []
    other_model_probabilities = []

    print(f"Validation samples: {len(val_df)}")
    print("Collecting validation predictions...")

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader):
            images = images.to(device)

            logits = [
                model(images) for model in baseline_models
            ]

            baseline_probs = [
                apply_temperature_scaling(output, temp)
                for output, temp in zip(logits, baseline_temps)
            ]

            fine_logits = finetuned_model(images)

            baseline_probabilities.append(
                torch.stack(baseline_probs).mean(dim=0).cpu().numpy()
            )
            other_model_probabilities.append(
                torch.stack(baseline_probs[:2]).mean(dim=0).cpu().numpy()
            )
            finetuned_raw_logits.append(fine_logits.cpu().numpy())
            labels_all.extend(targets.numpy().tolist())

            if (batch_index + 1) % 20 == 0:
                print(f"Processed {min((batch_index + 1) * 16, len(val_df))}/{len(val_df)}")

    labels = np.asarray(labels_all)
    fine_logits = np.concatenate(finetuned_raw_logits, axis=0)

    calibration = fit_temperature_scaling(
        fine_logits,
        labels,
        model_version="mobilenet_v3_large_finetuned",
    )
    save_calibration_artifact(
        calibration,
        Path("artifacts/mobilenet_v3_finetuned/calibration.json"),
    )
    print(f"Fine-tuned temperature: {calibration.temperature}")

    fine_probs = torch.softmax(
        torch.tensor(fine_logits) / calibration.temperature,
        dim=1,
    ).numpy()

    original_ensemble = np.concatenate(baseline_probabilities, axis=0)
    other_two = np.concatenate(other_model_probabilities, axis=0)

    # Replace original MobileNetV3 probabilities with fine-tuned probabilities.
    fine_tuned_ensemble = (other_two * 2.0 + fine_probs) / 3.0

    results = {
        "evaluated_split": "validation",
        "samples": int(len(labels)),
        "original_ensemble": {},
        "finetuned_ensemble": {},
        "finetuned_temperature": calibration.temperature,
    }

    for name, probabilities in [
        ("original_ensemble", original_ensemble),
        ("finetuned_ensemble", fine_tuned_ensemble),
    ]:
        predictions = probabilities.argmax(axis=1)
        results[name] = {
            "accuracy": round(float(accuracy_score(labels, predictions)), 6),
            "macro_f1": round(float(f1_score(
                labels,
                predictions,
                labels=list(range(len(HAM10000_CLASSES))),
                average="macro",
                zero_division=0,
            )), 6),
        }

    output_dir = Path("artifacts/finetuned_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "validation_comparison.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nVALIDATION COMPARISON")
    print("-" * 50)
    for name in ["original_ensemble", "finetuned_ensemble"]:
        metrics = results[name]
        print(
            f"{name:22s} | "
            f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
            f"Macro F1: {metrics['macro_f1'] * 100:.2f}%"
        )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
