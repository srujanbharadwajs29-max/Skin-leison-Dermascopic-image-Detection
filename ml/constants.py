"""Shared scientific constants for HAM10000 skin lesion classification."""

from __future__ import annotations

# Canonical 7-class ordering preserved across training, validation, testing,
# calibration, inference, confusion matrices, API responses, and UI charts.
HAM10000_CLASSES: tuple[str, ...] = (
    "nv",
    "mel",
    "bkl",
    "bcc",
    "akiec",
    "vasc",
    "df",
)

CLASS_LABELS: dict[str, str] = {
    "nv": "Melanocytic nevi",
    "mel": "Melanoma",
    "bkl": "Benign keratosis-like lesions",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "vasc": "Vascular lesions",
    "df": "Dermatofibroma",
}

CLASS_DESCRIPTIONS: dict[str, str] = {
    "nv": "Common benign neoplasms of melanocytes appearing in diverse morphological variants under dermoscopy.",
    "mel": "Malignant neoplasm derived from melanocytes; requires prompt dermatological and histopathological evaluation.",
    "bkl": "Generic benign keratosis category including seborrheic keratoses, solar lentigines, and lichen-planus-like keratoses.",
    "bcc": "Common epithelial skin malignancy that rarely metastasizes but requires clinical diagnosis and management.",
    "akiec": "Non-invasive variants of squamous cell carcinoma (Actinic Keratoses and Bowen's disease) that can be managed locally.",
    "vasc": "Vascular skin lesions ranging from cherry angiomas to angiokeratomas and pyogenic granulomas.",
    "df": "Benign skin lesion considered either a benign proliferation or an inflammatory reaction to minimal trauma.",
}

CLASS_TO_INDEX: dict[str, int] = {code: idx for idx, code in enumerate(HAM10000_CLASSES)}
INDEX_TO_CLASS: dict[int, str] = {idx: code for idx, code in enumerate(HAM10000_CLASSES)}

IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_RANDOM_SEED: int = 42
KAGGLE_DATASET_SLUG: str = "kmader/skin-cancer-mnist-ham10000"
