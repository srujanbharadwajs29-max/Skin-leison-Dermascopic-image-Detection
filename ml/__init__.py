"""Core AI package shared by training scripts, FastAPI backend, and Streamlit prototype."""

from ml.constants import CLASS_LABELS, HAM10000_CLASSES, IMAGE_SIZE

__all__ = ["HAM10000_CLASSES", "CLASS_LABELS", "IMAGE_SIZE"]
