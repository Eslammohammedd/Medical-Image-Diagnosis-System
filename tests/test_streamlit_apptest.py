"""Functional Streamlit AppTest suite for Medical-Image-Diagnosis-System.

Tests real app startup, disclaimer visibility, model-unavailable state (no fake predictions),
and threshold slider interaction without relying on AST-only checks.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_medical_apptest_initial_render_without_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Medical Image Diagnosis System" in t.value for t in at.title)
    assert any("Medical Safety Disclaimer" in w.value for w in at.warning)
    # Must show clear model-unavailable error and disable inference button (no fake predictions)
    assert len(at.error) >= 1
    assert len(at.slider) >= 1
    assert any(b.disabled for b in at.button)


def test_medical_apptest_slider_and_sample_selection(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    at.slider[0].set_value(0.60).run()
    assert not at.exception
    assert at.slider[0].value == 0.60
