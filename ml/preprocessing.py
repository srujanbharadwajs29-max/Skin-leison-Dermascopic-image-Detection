"""Shared dermoscopic image validation and preprocessing transforms.

Imported identically by:
- Training & evaluation pipeline (`ml/train.py`, `ml/evaluate.py`)
- FastAPI inference service (`backend/services/inference_service.py`)
- Preserved Streamlit prototype (`streamlit_app/app.py`)
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from ml.constants import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)
ALLOWED_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP"})
MAX_FILE_BYTES: int = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIMENSION: int = 64
MAX_IMAGE_DIMENSION: int = 6000


@dataclass(frozen=True)
class ValidatedImage:
    image: Image.Image
    width: int
    height: int
    format_name: str
    mode: str
    size_bytes: int


def validate_and_decode_image(raw_bytes: bytes) -> ValidatedImage:
    """Safely validate size, format, dimensions, and decode to RGB PIL Image."""
    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ValueError("Uploaded file is empty.")
    if size_bytes > MAX_FILE_BYTES:
        raise ValueError(
            f"Uploaded file exceeds maximum allowed size of {MAX_FILE_BYTES // (1024 * 1024)} MB."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            format_name = (decoded.format or "").upper()
            if format_name not in ALLOWED_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{format_name or 'unknown'}'. Use JPEG, PNG, or WEBP."
                )
            decoded = ImageOps.exif_transpose(decoded)
            width, height = decoded.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ValueError(
                    f"Image resolution ({width}x{height}) is below minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} px."
                )
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError(
                    f"Image resolution ({width}x{height}) exceeds maximum {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} px."
                )
            rgb_image = decoded.convert("RGB")
            return ValidatedImage(
                image=rgb_image,
                width=width,
                height=height,
                format_name=format_name,
                mode="RGB",
                size_bytes=size_bytes,
            )
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("File could not be safely decoded as a valid image.") from exc


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Training-only augmentation preserving clinically relevant lesion morphology."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing used strictly for validation, test, and live inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_pil_for_inference(image: Image.Image, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Convert an RGB PIL image into a normalized (1, 3, H, W) tensor."""
    transform = get_eval_transforms(image_size=image_size)
    return transform(image.convert("RGB")).unsqueeze(0)
