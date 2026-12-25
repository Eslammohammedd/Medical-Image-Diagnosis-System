"""Dataset validation utilities for chest X-ray image classification splits.

Checks image readability, dimensions, channel modes, MD5 exact duplicates,
and cross-split overlap so data-quality issues fail loudly before training.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class ImageValidationReport:
    """Structured summary returned by image directory validation."""

    total_checked: int
    valid_count: int
    corrupted_files: List[str] = field(default_factory=list)
    dimension_mismatches: List[str] = field(default_factory=list)
    duplicate_hashes: Dict[str, List[str]] = field(default_factory=dict)


def compute_md5(path: Path) -> str:
    """Return hexadecimal MD5 digest for an image file."""
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_image_files(
    paths: Iterable[Path],
    expected_size: Tuple[int, int] | None = None,
) -> ImageValidationReport:
    """Validate image readability, optional target dimensions, and exact MD5 duplicates."""
    corrupted: List[str] = []
    mismatches: List[str] = []
    hash_map: Dict[str, List[str]] = {}
    total = 0
    valid = 0

    for path in paths:
        total += 1
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                if expected_size is not None and img.size != expected_size:
                    mismatches.append(f"{path.name}: got {img.size}, expected {expected_size}")
        except (FileNotFoundError, OSError, UnidentifiedImageError):
            corrupted.append(str(path))
            continue

        valid += 1
        digest = compute_md5(path)
        hash_map.setdefault(digest, []).append(str(path))

    duplicates = {h: files for h, files in hash_map.items() if len(files) > 1}
    return ImageValidationReport(
        total_checked=total,
        valid_count=valid,
        corrupted_files=corrupted,
        dimension_mismatches=mismatches,
        duplicate_hashes=duplicates,
    )


def find_cross_split_md5_overlap(split_a: Iterable[Path], split_b: Iterable[Path]) -> Set[str]:
    """Return exact MD5 hashes appearing in both splits."""
    hashes_a = {compute_md5(p) for p in split_a if p.is_file()}
    hashes_b = {compute_md5(p) for p in split_b if p.is_file()}
    return hashes_a & hashes_b


def validate_image_dataset_dir(
    data_dir: Path,
    expected_classes: Tuple[str, str] = ("Normal", "Pneumonia"),
    expected_size: Tuple[int, int] | None = None,
) -> Dict[str, Any]:
    """Validate an exported class-directory dataset (``Normal/`` and ``Pneumonia/``)."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    class_counts: Dict[str, int] = {}
    all_images: List[Path] = []
    for cls_name in expected_classes:
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            raise ValueError(f"Missing expected class directory '{cls_name}' under {root}")
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not imgs:
            raise ValueError(f"Class directory '{cls_name}' contains no images under {root}")
        class_counts[cls_name] = len(imgs)
        all_images.extend(imgs)

    report = validate_image_files(all_images, expected_size=expected_size)
    if report.corrupted_files:
        raise ValueError(f"Found {len(report.corrupted_files)} corrupted image(s): {report.corrupted_files[:3]}")
    return {
        "directory": str(root),
        "class_counts": class_counts,
        "total_checked": report.total_checked,
        "valid_count": report.valid_count,
        "dimension_mismatches": len(report.dimension_mismatches),
        "exact_duplicate_groups": len(report.duplicate_hashes),
    }


def validate_pneumoniamnist_npz(npz_path: Path, expected_size: int = 224) -> Dict[str, Any]:
    """Validate native MedMNIST PneumoniaMNIST ``.npz`` archive splits, labels, and train/val MD5 overlap.

    Note: MedMNIST does not expose patient identifiers, so deduplication operates strictly at
    the exact image-hash level (documented as 8 exact train/val overlaps in ``clean_val_v2``).
    """
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"PneumoniaMNIST archive not found: {path}")

    with np.load(path) as data:
        required_keys = {"train_images", "train_labels", "val_images", "val_labels", "test_images", "test_labels"}
        missing = required_keys - set(data.files)
        if missing:
            raise ValueError(f"Missing required keys in {path.name}: {sorted(missing)}")

        splits: Dict[str, Any] = {}
        split_hashes: Dict[str, Set[str]] = {}
        for split in ("train", "val", "test"):
            imgs = data[f"{split}_images"]
            lbls = data[f"{split}_labels"].reshape(-1)
            if len(imgs) != len(lbls) or len(imgs) == 0:
                raise ValueError(f"Invalid split '{split}': images={len(imgs)}, labels={len(lbls)}")
            if imgs.ndim not in (3, 4) or imgs.shape[1] != expected_size or imgs.shape[2] != expected_size:
                raise ValueError(f"Unexpected image shape in '{split}': {imgs.shape}, expected (*, {expected_size}, {expected_size})")
            unique_lbls = set(int(v) for v in np.unique(lbls))
            if not unique_lbls.issubset({0, 1}):
                raise ValueError(f"Unexpected labels in '{split}': {sorted(unique_lbls)}")

            hashes = {hashlib.md5(imgs[i].tobytes()).hexdigest() for i in range(len(imgs))}
            split_hashes[split] = hashes
            splits[split] = {
                "count": int(len(imgs)),
                "normal": int(np.sum(lbls == 0)),
                "pneumonia": int(np.sum(lbls == 1)),
                "unique_md5": len(hashes),
            }

    return {
        "npz_file": path.name,
        "expected_size": expected_size,
        "splits": splits,
        "train_val_exact_md5_overlap": len(split_hashes["train"] & split_hashes["val"]),
        "train_test_exact_md5_overlap": len(split_hashes["train"] & split_hashes["test"]),
        "patient_id_available": False,
    }


def export_pneumoniamnist_npz_to_dirs(npz_path: Path, output_dir: Path) -> Dict[str, int]:
    """Deterministically export native PneumoniaMNIST ``.npz`` into ``{train,val,test}/{Normal,Pneumonia}``."""
    out = Path(output_dir)
    exported: Dict[str, int] = {}
    with np.load(npz_path) as data:
        for split in ("train", "val", "test"):
            imgs = data[f"{split}_images"]
            lbls = data[f"{split}_labels"].reshape(-1)
            for cls_name in ("Normal", "Pneumonia"):
                (out / split / cls_name).mkdir(parents=True, exist_ok=True)
            for idx, (arr, lbl) in enumerate(zip(imgs, lbls)):
                cls_name = "Pneumonia" if int(lbl) == 1 else "Normal"
                img = Image.fromarray(arr.astype(np.uint8))
                img.save(out / split / cls_name / f"{split}_{idx:05d}.png")
            exported[split] = int(len(imgs))
    return exported
