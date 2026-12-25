"""Integration tests verifying Medical streamlit_app.py uses src.inference_service."""

from __future__ import annotations

import ast
import io
from pathlib import Path

from PIL import Image

from src.inference_service import (
    DEFAULT_THRESHOLD,
    classify_probability,
    validate_uploaded_image_bytes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_streamlit_app_imports_inference_service():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src.inference_service":
            imported.update(alias.name for alias in node.names)
    assert {"validate_uploaded_image_bytes", "verify_file_sha256", "validate_prediction_output"}.issubset(imported)


def test_streamlit_sample_and_validation_integration():
    import streamlit_app

    phantom = streamlit_app.make_sample_xray("opacity")
    buf = io.BytesIO()
    phantom.save(buf, format="PNG")
    validated = validate_uploaded_image_bytes(buf.getvalue(), "phantom.png")
    assert isinstance(validated, Image.Image)
    assert validated.size == (224, 224)

    decision = classify_probability(0.82, threshold=DEFAULT_THRESHOLD)
    assert decision["predicted_label"] == "Pneumonia"
