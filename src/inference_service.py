"""Decoupled inference, validation, and preprocessing service for chest X-ray classification.

Designed to be callable and testable independently from Streamlit UI components.
All uploaded image bytes are validated in memory without persisting patient files to disk.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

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


def validate_prediction_output(
    probs: Mapping[str, Any],
    classes: Sequence[str],
    threshold: float = DEFAULT_THRESHOLD,
    weights_loaded: bool = True,
    sum_tolerance: float = 1e-3,
) -> Dict[str, Any]:
    """Explicitly validate model output mapping, class ordering, finite probabilities, and Grad-CAM target index.

    Raises ValueError on missing weights, missing/unexpected class names, non-finite or
    out-of-range probabilities, or probability sum drift beyond ``sum_tolerance``.
    """
    if not weights_loaded:
        raise ValueError("Model weights are not loaded; inference output cannot be trusted.")
    if not isinstance(probs, Mapping) or not probs:
        raise ValueError("Model returned an empty or invalid probability mapping.")

    class_list = list(classes)
    expected_set = set(MEDICAL_CLASS_NAMES)
    if len(class_list) != len(expected_set) or set(class_list) != expected_set:
        raise ValueError(f"Unexpected model class list {class_list}; expected {list(MEDICAL_CLASS_NAMES)}.")

    prob_keys = set(probs.keys())
    if prob_keys != expected_set:
        raise ValueError(f"Unexpected probability keys {sorted(prob_keys)}; expected {sorted(expected_set)}.")

    parsed: Dict[str, float] = {}
    for cls_name in expected_set:
        raw_val = probs[cls_name]
        if isinstance(raw_val, bool):
            raise ValueError(f"Probability for '{cls_name}' must be a float, not bool.")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric probability for '{cls_name}': {raw_val!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"Non-finite probability for '{cls_name}': {val}")
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Probability for '{cls_name}' out of [0, 1] range: {val}")
        parsed[cls_name] = val

    total_prob = parsed["Normal"] + parsed["Pneumonia"]
    if abs(total_prob - 1.0) > sum_tolerance:
        raise ValueError(f"Class probabilities sum to {total_prob:.6f}, exceeding tolerance {sum_tolerance}.")

    decision = classify_probability(parsed["Pneumonia"], threshold=threshold)
    pred_label = decision["predicted_label"]
    decision["normal_probability"] = round(parsed["Normal"], 4)
    decision["pneumonia_probability"] = round(parsed["Pneumonia"], 4)
    # Always resolve Grad-CAM index from the actual checkpoint class ordering
    decision["gradcam_class_index"] = class_list.index(pred_label)
    decision["predicted_class_index"] = class_list.index(pred_label)
    return decision


def load_verified_evaluation_metrics(repo_root: Path | None = None) -> Dict[str, Any]:
    """Load and validate canonical evaluation metrics from ``results/verified_evaluation_metrics.json``."""
    base = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    metrics_path = base / "results" / "verified_evaluation_metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Canonical metrics artifact not found: {metrics_path}")
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in canonical metrics artifact: {exc}") from exc

    required_top = {"run_id", "calibrated_threshold", "held_out_test_size", "confusion_matrix", "metrics"}
    missing_top = required_top - set(data.keys())
    if missing_top:
        raise ValueError(f"Missing required top-level fields in metrics artifact: {sorted(missing_top)}")

    cm = data["confusion_matrix"]
    if not isinstance(cm, dict) or set(cm.keys()) != {"TN", "FP", "FN", "TP"}:
        raise ValueError("confusion_matrix must contain exact keys TN, FP, FN, TP.")
    cm_total = int(cm["TN"]) + int(cm["FP"]) + int(cm["FN"]) + int(cm["TP"])
    if cm_total != int(data["held_out_test_size"]) or cm_total <= 0:
        raise ValueError(f"Confusion matrix total ({cm_total}) does not match held_out_test_size ({data['held_out_test_size']}).")

    metrics = data["metrics"]
    required_metrics = {"auroc", "accuracy_pct", "recall_sensitivity_pct", "specificity_pct", "precision_pct", "f1_pct"}
    missing_m = required_metrics - set(metrics.keys())
    if missing_m:
        raise ValueError(f"Missing required metric fields: {sorted(missing_m)}")

    auroc = float(metrics["auroc"])
    thresh = float(data["calibrated_threshold"])
    if not (0.0 <= auroc <= 1.0) or not (0.0 <= thresh <= 1.0):
        raise ValueError(f"Invalid probability range: auroc={auroc}, calibrated_threshold={thresh}")
    return data
