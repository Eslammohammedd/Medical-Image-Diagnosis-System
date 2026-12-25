"""Unit tests for Medical image, native PneumoniaMNIST .npz, and exported directory validation."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.data_validation import (
    export_pneumoniamnist_npz_to_dirs,
    find_cross_split_md5_overlap,
    validate_image_dataset_dir,
    validate_image_files,
    validate_pneumoniamnist_npz,
)


def test_validate_image_files_detects_corruption_and_duplicates(tmp_path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    corrupt = tmp_path / "bad.png"
    Image.new("RGB", (224, 224), color=(120, 120, 120)).save(img1)
    Image.new("RGB", (224, 224), color=(120, 120, 120)).save(img2)
    corrupt.write_bytes(b"not-a-valid-png")

    report = validate_image_files([img1, img2, corrupt], expected_size=(224, 224))
    assert report.total_checked == 3
    assert report.valid_count == 2
    assert len(report.corrupted_files) == 1
    assert len(report.duplicate_hashes) == 1


def test_find_cross_split_md5_overlap(tmp_path):
    a = tmp_path / "train.png"
    b = tmp_path / "val.png"
    Image.new("L", (28, 28), color=50).save(a)
    Image.new("L", (28, 28), color=50).save(b)
    assert len(find_cross_split_md5_overlap([a], [b])) == 1


def test_pneumoniamnist_npz_validation_and_deterministic_export(tmp_path):
    rng = np.random.default_rng(42)
    dup_img = rng.integers(0, 255, size=(28, 28), dtype=np.uint8)
    train_imgs = np.stack([dup_img, rng.integers(0, 255, size=(28, 28), dtype=np.uint8)])
    val_imgs = np.stack([dup_img, rng.integers(0, 255, size=(28, 28), dtype=np.uint8)])
    test_imgs = np.stack([rng.integers(0, 255, size=(28, 28), dtype=np.uint8), rng.integers(0, 255, size=(28, 28), dtype=np.uint8)])

    npz_path = tmp_path / "pneumoniamnist.npz"
    np.savez(
        npz_path,
        train_images=train_imgs,
        train_labels=np.array([[0], [1]], dtype=np.uint8),
        val_images=val_imgs,
        val_labels=np.array([[0], [1]], dtype=np.uint8),
        test_images=test_imgs,
        test_labels=np.array([[0], [1]], dtype=np.uint8),
    )

    summary = validate_pneumoniamnist_npz(npz_path, expected_size=28)
    assert summary["train_val_exact_md5_overlap"] == 1
    assert summary["patient_id_available"] is False

    export_dir = tmp_path / "exported"
    counts = export_pneumoniamnist_npz_to_dirs(npz_path, export_dir)
    assert counts == {"train": 2, "val": 2, "test": 2}

    dir_report = validate_image_dataset_dir(export_dir / "test", expected_size=(28, 28))
    assert dir_report["class_counts"] == {"Normal": 1, "Pneumonia": 1}

    with pytest.raises(FileNotFoundError):
        validate_image_dataset_dir(tmp_path / "missing_dir")
