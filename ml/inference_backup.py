"""Shared inference service imported by BOTH FastAPI backend and Streamlit prototype.

Strictly enforces:
- Missing model artifacts raise ModelArtifactMissingError (never fabricated predictions).
- Canonical 7-class ordering.
- Genuine Temperature Scaling from `artifacts/calibration.json`.
- Genuine Grad-CAM targeting the trained CNN's final convolutional block.
- Actual wall-clock measured inference latency.
"""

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
from ml.constants import CLASS_DESCRIPTIONS, CLASS_LABELS, HAM10000_CLASSES, IMAGE_SIZE
from ml.gradcam import GradCAMGenerator, pil_to_png_data_url
from ml.model import SkinLesionClassifier, build_model
from ml.preprocessing import preprocess_pil_for_inference, validate_and_decode_image


class ModelArtifactMissingError(RuntimeError):
    """Raised when trained weights or calibration parameters are not available."""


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
    "diagnostic device. Calibrated confidence is not an established individual medical "
    "probability, and Grad-CAM highlights image regions influencing the neural network "
    "without proving medical correctness. Consult a qualified dermatologist for any skin lesion."
)


class SkinLesionInferenceEngine:
    """Singleton-friendly inference wrapper shared across FastAPI and Streamlit."""

    def __init__(self, artifacts_dir: Path = Path("artifacts")) -> None:
        self.artifacts_dir = artifacts_dir
        self.model: SkinLesionClassifier | None = None
        self.calibration: CalibrationArtifact | None = None
        self.gradcam: GradCAMGenerator | None = None
        self.model_version: str | None = None
        self.backbone_name: str | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def checkpoint_path(self) -> Path:
        return self.artifacts_dir / "model_best.pt"

    @property
    def calibration_path(self) -> Path:
        return self.artifacts_dir / "calibration.json"

    def is_ready(self) -> bool:
        return self.checkpoint_path.exists() and self.calibration_path.exists()

    def load_if_needed(self) -> None:
        if self.model is not None and self.calibration is not None:
            return
        if not self.checkpoint_path.exists():
            raise ModelArtifactMissingError(
                f"Trained model weights not found at '{self.checkpoint_path}'. "
                "Run `python -m ml.dataset_audit` followed by `python -m ml.train`."
            )
        if not self.calibration_path.exists():
            raise ModelArtifactMissingError(
                f"Calibration artifact not found at '{self.calibration_path}'. "
                "Run `python -m ml.train` to fit validation temperature scaling."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        backbone = str(checkpoint["backbone_name"])
        model = build_model(
            backbone_name=backbone,
            num_classes=len(HAM10000_CLASSES),
            pretrained=False,
        ).to(self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        self.model = model
        self.backbone_name = backbone
        self.model_version = str(checkpoint.get("model_version", f"{backbone}-ham10000"))
        self.calibration = load_calibration_artifact(self.calibration_path)
        self.gradcam = GradCAMGenerator(self.model)

    def analyze_bytes(self, raw_bytes: bytes, overlay_alpha: float = 0.45) -> InferenceResult:
        validated = validate_and_decode_image(raw_bytes)
        self.load_if_needed()
        assert self.model is not None and self.calibration is not None and self.gradcam is not None

        t_start = time.perf_counter()
        input_tensor = preprocess_pil_for_inference(validated.image, IMAGE_SIZE).to(self.device)

        with torch.no_grad():
            prelim_logits = self.model(input_tensor)
            cal_probs_prelim = apply_temperature_scaling(
                prelim_logits, self.calibration.temperature
            )[0]
            predicted_idx = int(torch.argmax(cal_probs_prelim).item())

        logits, _cam, heatmap_img, overlay_img = self.gradcam.generate(
            input_tensor=input_tensor,
            original_image=validated.image,
            target_class_idx=predicted_idx,
            alpha=overlay_alpha,
        )

        raw_probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        cal_probs = (
            apply_temperature_scaling(logits, self.calibration.temperature)[0].cpu().numpy()
        )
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

        return InferenceResult(
            predicted_class=pred_code,
            predicted_label=CLASS_LABELS[pred_code],
            description=CLASS_DESCRIPTIONS[pred_code],
            raw_confidence=round(float(raw_probs[predicted_idx]), 6),
            calibrated_confidence=round(float(cal_probs[predicted_idx]), 6),
            calibration_method=self.calibration.method,
            calibration_temperature=self.calibration.temperature,
            model_version=self.model_version or "unknown",
            backbone_name=self.backbone_name or "unknown",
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
