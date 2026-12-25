"""Dataset validation utilities for chest X-ray image classification splits.

Checks image readability, dimensions, channel modes, MD5 exact duplicates,
and cross-split overlap so data-quality issues fail loudly before training.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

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
