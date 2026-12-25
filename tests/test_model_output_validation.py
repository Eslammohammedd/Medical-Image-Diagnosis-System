"""Regression tests for strict Medical model output validation and require_weights enforcement."""

from __future__ import annotations

import math

import pytest

from inference.predictor import ChestXrayPredictor
from src.inference_service import DEFAULT_THRESHOLD, validate_prediction_output


def test_missing_pneumonia_class_raises():
    with pytest.raises(ValueError, match="Unexpected probability keys"):
        validate_prediction_output({"Normal": 1.0}, classes=["Normal", "Pneumonia"])


def test_unexpected_class_names_raises():
    with pytest.raises(ValueError, match="Unexpected model class list"):
        validate_prediction_output({"Normal": 0.4, "COVID": 0.6}, classes=["Normal", "COVID"])


def test_reversed_class_order_resolves_actual_gradcam_index():
    decision = validate_prediction_output(
        probs={"Pneumonia": 0.85, "Normal": 0.15},
        classes=["Pneumonia", "Normal"],
        threshold=DEFAULT_THRESHOLD,
        weights_loaded=True,
    )
    assert decision["predicted_label"] == "Pneumonia"
    assert decision["gradcam_class_index"] == 0  # index 0 in reversed checkpoint order


def test_nan_and_inf_probabilities_rejected():
    with pytest.raises(ValueError, match="Non-finite"):
        validate_prediction_output({"Normal": math.nan, "Pneumonia": 0.5}, classes=["Normal", "Pneumonia"])
    with pytest.raises(ValueError, match="Non-finite"):
        validate_prediction_output({"Normal": 0.2, "Pneumonia": math.inf}, classes=["Normal", "Pneumonia"])


def test_out_of_range_and_sum_drift_rejected():
    with pytest.raises(ValueError, match="out of"):
        validate_prediction_output({"Normal": -0.1, "Pneumonia": 1.1}, classes=["Normal", "Pneumonia"])
    with pytest.raises(ValueError, match="sum"):
        validate_prediction_output({"Normal": 0.4, "Pneumonia": 0.4}, classes=["Normal", "Pneumonia"])


def test_missing_weights_rejected_in_service_and_predictor():
    with pytest.raises(ValueError, match="weights are not loaded"):
        validate_prediction_output({"Normal": 0.5, "Pneumonia": 0.5}, classes=["Normal", "Pneumonia"], weights_loaded=False)
    with pytest.raises(RuntimeError, match="Trained model weights are required"):
        ChestXrayPredictor(model_path=None, device="cpu", require_weights=True)


def test_threshold_boundary_conditions():
    at_thresh = validate_prediction_output(
        {"Normal": 1.0 - DEFAULT_THRESHOLD, "Pneumonia": DEFAULT_THRESHOLD},
        classes=["Normal", "Pneumonia"],
        threshold=DEFAULT_THRESHOLD,
    )
    below_thresh = validate_prediction_output(
        {"Normal": 1.0 - (DEFAULT_THRESHOLD - 1e-4), "Pneumonia": DEFAULT_THRESHOLD - 1e-4},
        classes=["Normal", "Pneumonia"],
        threshold=DEFAULT_THRESHOLD,
    )
    assert at_thresh["predicted_label"] == "Pneumonia"
    assert below_thresh["predicted_label"] == "Normal"


def test_canonical_verified_evaluation_metrics_consistency():
    from src.inference_service import load_verified_evaluation_metrics

    data = load_verified_evaluation_metrics()
    cm = data["confusion_matrix"]
    total = cm["TN"] + cm["FP"] + cm["FN"] + cm["TP"]
    assert total == data["held_out_test_size"] == 624
    assert round((cm["TN"] + cm["TP"]) / total * 100.0, 2) == data["metrics"]["accuracy_pct"]
    assert round(cm["TP"] / (cm["TP"] + cm["FN"]) * 100.0, 2) == data["metrics"]["recall_sensitivity_pct"]
    assert round(cm["TN"] / (cm["TN"] + cm["FP"]) * 100.0, 2) == data["metrics"]["specificity_pct"]
    assert data["metrics"]["auroc"] == 0.9899


def test_canonical_metrics_loader_error_cases(tmp_path):
    from src.inference_service import load_verified_evaluation_metrics

    # Missing artifact
    with pytest.raises(FileNotFoundError):
        load_verified_evaluation_metrics(tmp_path)

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    mfile = res_dir / "verified_evaluation_metrics.json"

    # Invalid JSON
    mfile.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_verified_evaluation_metrics(tmp_path)

    # Missing required fields
    mfile.write_text('{"run_id": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required top-level"):
        load_verified_evaluation_metrics(tmp_path)

    # Incorrect confusion matrix total
    mfile.write_text(
        '{"run_id":"x","calibrated_threshold":0.5,"held_out_test_size":624,'
        '"confusion_matrix":{"TN":10,"FP":1,"FN":1,"TP":10},'
        '"metrics":{"auroc":0.9,"accuracy_pct":90,"recall_sensitivity_pct":90,"specificity_pct":90,"precision_pct":90,"f1_pct":90}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match held_out_test_size"):
        load_verified_evaluation_metrics(tmp_path)

    # Invalid probability range
    mfile.write_text(
        '{"run_id":"x","calibrated_threshold":1.5,"held_out_test_size":22,'
        '"confusion_matrix":{"TN":10,"FP":1,"FN":1,"TP":10},'
        '"metrics":{"auroc":1.2,"accuracy_pct":90,"recall_sensitivity_pct":90,"specificity_pct":90,"precision_pct":90,"f1_pct":90}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid probability range"):
        load_verified_evaluation_metrics(tmp_path)
