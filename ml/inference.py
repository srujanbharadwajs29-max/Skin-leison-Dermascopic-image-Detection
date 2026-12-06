"""Three-model soft-voting inference engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ml.calibrate import (
    CalibrationArtifact,
    apply_temperature_scaling,
    load_calibration_artifact,
)
from ml.constants import (
    CLASS_DESCRIPTIONS,
    CLASS_LABELS,
    HAM10000_CLASSES,
    IMAGE_SIZE,
)
from ml.gradcam import GradCAMGenerator, pil_to_png_data_url
from ml.model import SkinLesionClassifier, build_model
from ml.preprocessing import (
    preprocess_pil_for_inference,
    validate_and_decode_image,
)


class ModelArtifactMissingError(RuntimeError):
    """Raised when model artifacts are missing."""


@dataclass
class InferenceResult:
    predicted_class: str
    predicted_label: str
    description: str
    raw_confidence: float
    calibrated_confidence: float
    calibration_method: str
    calibration_temperature: float
    model_version: str
    backbone_name: str
    inference_time_ms: float
    probabilities: list[dict[str, Any]]
    original_image_data_url: str
    gradcam_heatmap_data_url: str
    gradcam_overlay_data_url: str
    image_metadata: dict[str, Any]
    disclaimer: str


MEDICAL_DISCLAIMER = (
    "Academic research and screening-support prototype only. Not a clinically approved "
    "diagnostic device. Confidence is not an established individual medical probability. "
    "Consult a qualified dermatologist for any skin lesion."
)


MODEL_CONFIGS = {
    "efficientnet_b0": Path("."),
    "mobilenet_v2": Path("mobilenet_v2"),
    "mobilenet_v3_large": Path("mobilenet_v3_large"),
}


class SkinLesionInferenceEngine:
    """Three-model ensemble shared by FastAPI and Streamlit."""

    def __init__(self, artifacts_dir: Path = Path("artifacts")) -> None:
        self.artifacts_dir = Path(artifacts_dir)

        self.model_paths = {
            name: self.artifacts_dir / folder
            for name, folder in MODEL_CONFIGS.items()
        }

        self.checkpoint_path = (
            self.model_paths["efficientnet_b0"] / "model_best.pt"
        )
        self.calibration_path = (
            self.model_paths["efficientnet_b0"] / "calibration.json"
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.models: dict[str, SkinLesionClassifier] = {}
        self.calibrations: dict[str, CalibrationArtifact] = {}

        # Backward-compatible attributes.
        self.model = None
        self.calibration = None
        self.gradcam = None
        self.model_version = None
        self.backbone_name = None

    def is_ready(self) -> bool:
        for name, folder in self.model_paths.items():
            if not (folder / "model_best.pt").exists():
                return False
            if not (folder / "calibration.json").exists():
                return False
        return True

    def load_if_needed(self) -> None:
        if len(self.models) == len(MODEL_CONFIGS):
            return

        if not self.is_ready():
            raise ModelArtifactMissingError(
                "One or more model checkpoints or calibration files are missing."
            )

        for name, folder in self.model_paths.items():
            checkpoint_path = folder / "model_best.pt"
            calibration_path = folder / "calibration.json"

            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )

            backbone = str(checkpoint["backbone_name"])

            model = build_model(
                backbone_name=backbone,
                num_classes=len(HAM10000_CLASSES),
                pretrained=False,
            ).to(self.device)

            model.load_state_dict(checkpoint["state_dict"])
            model.eval()

            calibration = load_calibration_artifact(calibration_path)

            self.models[name] = model
            self.calibrations[name] = calibration

        # Use MobileNetV3-Large for Grad-CAM.
        self.model = self.models["mobilenet_v3_large"]
        self.calibration = self.calibrations["mobilenet_v3_large"]
        self.gradcam = GradCAMGenerator(self.model)

        self.model_version = "three_model_soft_voting"
        self.backbone_name = (
            "EfficientNetB0 + MobileNetV2 + MobileNetV3-Large"
        )

    def analyze_bytes(
        self,
        raw_bytes: bytes,
        overlay_alpha: float = 0.45,
    ) -> InferenceResult:

        validated = validate_and_decode_image(raw_bytes)
        self.load_if_needed()

        t_start = time.perf_counter()

        input_tensor = preprocess_pil_for_inference(
            validated.image,
            IMAGE_SIZE,
        ).to(self.device)

        raw_predictions = []
        calibrated_predictions = []

        with torch.no_grad():
            for name, model in self.models.items():
                logits = model(input_tensor)

                raw_probs = torch.softmax(logits, dim=-1)[0]

                calibrated_probs = apply_temperature_scaling(
                    logits,
                    self.calibrations[name].temperature,
                )[0]

                raw_predictions.append(raw_probs)
                calibrated_predictions.append(calibrated_probs)

            # Equal-weight soft voting.
            ensemble_raw = torch.stack(raw_predictions).mean(dim=0)
            ensemble_calibrated = torch.stack(
                calibrated_predictions
            ).mean(dim=0)

            predicted_idx = int(
                torch.argmax(ensemble_calibrated).item()
            )

        # Generate Grad-CAM independently using MobileNetV3-Large.
        _, _, heatmap_img, overlay_img = self.gradcam.generate(
            input_tensor=input_tensor,
            original_image=validated.image,
            target_class_idx=predicted_idx,
            alpha=overlay_alpha,
        )

        raw_probs = ensemble_raw.cpu().numpy()
        cal_probs = ensemble_calibrated.cpu().numpy()

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        pred_code = HAM10000_CLASSES[predicted_idx]

        probabilities = [
            {
                "code": code,
                "label": CLASS_LABELS[code],
                "raw_probability": round(float(raw_probs[i]), 6),
                "calibrated_probability": round(float(cal_probs[i]), 6),
            }
            for i, code in enumerate(HAM10000_CLASSES)
        ]

        mean_temperature = sum(
            calibration.temperature
            for calibration in self.calibrations.values()
        ) / len(self.calibrations)

        return InferenceResult(
            predicted_class=pred_code,
            predicted_label=CLASS_LABELS[pred_code],
            description=CLASS_DESCRIPTIONS[pred_code],
            raw_confidence=round(
                float(raw_probs[predicted_idx]), 6
            ),
            calibrated_confidence=round(
                float(cal_probs[predicted_idx]), 6
            ),
            calibration_method="Individual temperature scaling + equal soft voting",
            calibration_temperature=round(float(mean_temperature), 6),
            model_version=self.model_version,
            backbone_name=self.backbone_name,
            inference_time_ms=round(elapsed_ms, 2),
            probabilities=probabilities,
            original_image_data_url=pil_to_png_data_url(validated.image),
            gradcam_heatmap_data_url=pil_to_png_data_url(heatmap_img),
            gradcam_overlay_data_url=pil_to_png_data_url(overlay_img),
            image_metadata={
                "width": validated.width,
                "height": validated.height,
                "format": validated.format_name,
                "size_bytes": validated.size_bytes,
            },
            disclaimer=MEDICAL_DISCLAIMER,
        )