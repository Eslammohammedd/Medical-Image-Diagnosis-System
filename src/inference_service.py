"""Decoupled inference, validation, and preprocessing service for chest X-ray classification.

Designed to be callable and testable independently from Streamlit UI components.
All uploaded image bytes are validated in memory without persisting patient files to disk.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

MEDICAL_CLASS_NAMES: Tuple[str, str] = ("Normal", "Pneumonia")
DEFAULT_THRESHOLD: float = 0.4795
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESEARCH_DISCLAIMER = (
    "Educational and research prototype only. Not clinically validated and not a "
    "substitute for professional medical diagnosis."
)


def validate_uploaded_image_bytes(data: bytes, filename: str, max_bytes: int = MAX_UPLOAD_BYTES) -> Image.Image:
    """Validate uploaded bytes (non-empty, extension, size cap, valid image) and return RGB PIL Image."""
    if not data:
        raise ValueError("Uploaded image file is empty.")
    if len(data) > max_bytes:
        raise ValueError(f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{ext}'. Allowed formats: PNG, JPG, JPEG.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Corrupted or unreadable image file: {filename}") from exc


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify SHA-256 digest of a local model checkpoint; raise ValueError on mismatch."""
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    actual = hasher.hexdigest().lower()
    if actual != expected_sha256.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256[:12]}..., got {actual[:12]}..."
        )
    return actual


def preprocess_xray_pil(img: Image.Image, target_size: int = 224) -> np.ndarray:
    """Resize RGB PIL image to (1, 3, target_size, target_size) ImageNet-normalized float32 array."""
    if target_size <= 0:
        raise ValueError("target_size must be positive.")
    rgb = img.convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def classify_probability(pneumonia_prob: float, threshold: float = DEFAULT_THRESHOLD) -> Dict[str, Any]:
    """Map pneumonia probability to class label using validation-calibrated threshold."""
    if not (0.0 <= pneumonia_prob <= 1.0):
        raise ValueError(f"pneumonia_prob must be in [0, 1], got {pneumonia_prob}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    is_pneumonia = pneumonia_prob >= threshold
    label = MEDICAL_CLASS_NAMES[1] if is_pneumonia else MEDICAL_CLASS_NAMES[0]
    return {
        "predicted_class_index": 1 if is_pneumonia else 0,
        "predicted_label": label,
        "pneumonia_probability": round(float(pneumonia_prob), 4),
        "normal_probability": round(float(1.0 - pneumonia_prob), 4),
        "threshold": float(threshold),
        "disclaimer": RESEARCH_DISCLAIMER,
    }
