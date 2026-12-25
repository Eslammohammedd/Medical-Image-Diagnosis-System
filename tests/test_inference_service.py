"""Comprehensive edge-case tests for src/inference_service.py."""
import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.inference_service import (
    DEFAULT_THRESHOLD,
    MEDICAL_CLASS_NAMES,
    classify_probability,
    preprocess_xray_pil,
    validate_uploaded_image_bytes,
    verify_file_sha256,
)


def _make_png_bytes(size=(128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size, color=140).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_uploaded_image_bytes_valid():
    img = validate_uploaded_image_bytes(_make_png_bytes(), "sample.png")
    assert img.mode == "RGB"
    assert img.size == (128, 128)


def test_validate_uploaded_image_bytes_rejects_empty_bad_ext_corrupt_and_oversized():
    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_image_bytes(b"", "empty.png")
    with pytest.raises(ValueError, match="Unsupported"):
        validate_uploaded_image_bytes(b"abc", "notes.txt")
    with pytest.raises(ValueError, match="Corrupted"):
        validate_uploaded_image_bytes(b"not-a-png", "broken.png")
    with pytest.raises(ValueError, match="maximum allowed size"):
        validate_uploaded_image_bytes(b"x" * 2048, "big.png", max_bytes=1024)


def test_verify_file_sha256_pass_and_mismatch(tmp_path: Path):
    f = tmp_path / "weights.pth"
    payload = b"mock-weights-bytes"
    f.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert verify_file_sha256(f, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file_sha256(f, "0" * 64)
    with pytest.raises(FileNotFoundError):
        verify_file_sha256(tmp_path / "missing.pth", digest)


def test_preprocess_xray_pil_shape_and_dtype():
    img = Image.new("RGB", (300, 200), color=(100, 120, 140))
    tensor = preprocess_xray_pil(img, target_size=224)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_classify_probability_threshold_boundary_and_validation():
    assert MEDICAL_CLASS_NAMES == ("Normal", "Pneumonia")
    below = classify_probability(DEFAULT_THRESHOLD - 0.0001)
    at_thresh = classify_probability(DEFAULT_THRESHOLD)
    assert below["predicted_label"] == "Normal" and below["predicted_class_index"] == 0
    assert at_thresh["predicted_label"] == "Pneumonia" and at_thresh["predicted_class_index"] == 1
    with pytest.raises(ValueError):
        classify_probability(1.25)
    with pytest.raises(ValueError):
        classify_probability(-0.05)
