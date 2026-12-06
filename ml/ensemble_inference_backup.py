"""Soft-voting ensemble inference using EfficientNetB0 and MobileNetV2."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from ml.calibrate import apply_temperature_scaling, load_calibration_artifact
from ml.constants import (
    CLASS_DESCRIPTIONS,
    CLASS_LABELS,
    HAM10000_CLASSES,
    IMAGE_SIZE,
)
from ml.gradcam import GradCAMGenerator, pil_to_png_data_url
from ml.inference import (
    MEDICAL_DISCLAIMER,
    ModelArtifactMissingError,
)
from ml.model import build_model
from ml.preprocessing import preprocess_pil_for_inference, validate_and_decode_image


class EnsembleSkinLesionInferenceEngine:
    """Soft-voting inference using two independently trained models."""

    def __init__(self, artifacts_dir: Path = Path("artifacts")) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.models: dict[str, torch.nn.Module] = {}
        self.calibrations: dict[str, Any] = {}
        self.gradcam: GradCAMGenerator | None = None
        self.model_versions: dict[str, str] = {}

        self.model_paths = {
            "efficientnet_b0": self.artifacts_dir,
            "mobilenet_v2": self.artifacts_dir / "mobilenet_v2",
        }

    @property
    def checkpoint_path(self) -> Path:
        return self.model_paths["efficientnet_b0"] / "model_best.pt"

    @property
    def calibration_path(self) -> Path:
        return self.model_paths["efficientnet_b0"] / "calibration.json"

    def is_ready(self) -> bool:
        return all(
            (directory / filename).exists()
            for directory in self.model_paths.values()
            for filename in ("model_best.pt", "calibration.json")
        )

    def load_if_needed(self) -> None:
        if len(self.models) == 2 and self.gradcam is not None:
            return

        if not self.is_ready():
            missing = [
                str(directory / filename)
                for directory in self.model_paths.values()
                for filename in ("model_best.pt", "calibration.json")
                if not (directory / filename).exists()
            ]
            raise ModelArtifactMissingError(
                "Ensemble model artifacts are missing: " + ", ".join(missing)
            )

        for backbone, directory in self.model_paths.items():
            checkpoint_path = directory / "model_best.pt"
            calibration_path = directory / "calibration.json"

            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )

            actual_backbone = str(checkpoint["backbone_name"])

            if actual_backbone != backbone:
                raise RuntimeError(
                    f"Expected {backbone}, found {actual_backbone} "
                    f"in {checkpoint_path}"
                )

            model = build_model(
                backbone_name=backbone,
                num_classes=len(HAM10000_CLASSES),
                pretrained=False,
            ).to(self.device)

            model.load_state_dict(checkpoint["state_dict"])
            model.eval()

            self.models[backbone] = model
            self.calibrations[backbone] = load_calibration_artifact(
                calibration_path
            )
            self.model_versions[backbone] = str(
                checkpoint.get("model_version", backbone)
            )

        # EfficientNetB0 supplies the Grad-CAM explanation.
        self.gradcam = GradCAMGenerator(
            self.models["efficientnet_b0"]
        )

    def analyze_bytes(
        self,
        raw_bytes: bytes,
        overlay_alpha: float = 0.45,
    ):
        validated = validate_and_decode_image(raw_bytes)
        self.load_if_needed()

        assert self.gradcam is not None

        start_time = time.perf_counter()

        input_tensor = preprocess_pil_for_inference(
            validated.image,
            IMAGE_SIZE,
        ).to(self.device)

        raw_probabilities = []
        calibrated_probabilities = []

        with torch.no_grad():
            for backbone in (
                "efficientnet_b0",
                "mobilenet_v2",
            ):
                logits = self.models[backbone](input_tensor)

                raw_probs = torch.softmax(
                    logits,
                    dim=-1,
                )[0]

                calibrated_probs = apply_temperature_scaling(
                    logits,
                    self.calibrations[backbone].temperature,
                )[0]

                raw_probabilities.append(raw_probs)
                calibrated_probabilities.append(calibrated_probs)

            # Soft voting: average the two probability distributions.
            ensemble_raw = torch.stack(
                raw_probabilities
            ).mean(dim=0)

            ensemble_calibrated = torch.stack(
                calibrated_probabilities
            ).mean(dim=0)

            predicted_idx = int(
                torch.argmax(ensemble_calibrated).item()
            )

        # Generate genuine Grad-CAM for the ensemble's predicted class.
        _, _, heatmap_img, overlay_img = self.gradcam.generate(
            input_tensor=input_tensor,
            original_image=validated.image,
            target_class_idx=predicted_idx,
            alpha=overlay_alpha,
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000.0

        raw_probs = ensemble_raw.cpu().numpy()
        calibrated_probs = ensemble_calibrated.cpu().numpy()

        pred_code = HAM10000_CLASSES[predicted_idx]

        probabilities = [
            {
                "code": code,
                "label": CLASS_LABELS[code],
                "raw_probability": round(
                    float(raw_probs[index]), 6
                ),
                "calibrated_probability": round(
                    float(calibrated_probs[index]), 6
                ),
            }
            for index, code in enumerate(HAM10000_CLASSES)
        ]

        temperatures = {
            backbone: self.calibrations[backbone].temperature
            for backbone in self.models
        }

        return {
            "predicted_class": pred_code,
            "predicted_label": CLASS_LABELS[pred_code],
            "description": CLASS_DESCRIPTIONS[pred_code],
            "raw_confidence": round(
                float(raw_probs[predicted_idx]), 6
            ),
            "calibrated_confidence": round(
                float(calibrated_probs[predicted_idx]), 6
            ),
            "calibration_method": (
                "Soft voting: average of individually "
                "temperature-scaled model probabilities"
            ),
            # Compatibility field for the existing frontend.
            "calibration_temperature": round(
                sum(temperatures.values()) / len(temperatures), 6
            ),
            "calibration_temperatures": temperatures,
            "model_version": "soft-voting-ensemble",
            "backbone_name": "efficientnet_b0 + mobilenet_v2",
            "model_versions": self.model_versions,
            "inference_time_ms": round(elapsed_ms, 2),
            "probabilities": probabilities,
            "original_image_data_url": pil_to_png_data_url(
                validated.image
            ),
            "gradcam_heatmap_data_url": pil_to_png_data_url(
                heatmap_img
            ),
            "gradcam_overlay_data_url": pil_to_png_data_url(
                overlay_img
            ),
            "gradcam_backbone": "efficientnet_b0",
            "image_metadata": {
                "width": validated.width,
                "height": validated.height,
                "format": validated.format_name,
                "size_bytes": validated.size_bytes,
            },
            "disclaimer": MEDICAL_DISCLAIMER,
        }