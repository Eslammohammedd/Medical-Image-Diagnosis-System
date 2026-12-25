"""Unit tests for src/data_validation.py covering corrupt images, dimensions, and MD5 overlap."""
from pathlib import Path
from PIL import Image
from src.data_validation import find_cross_split_md5_overlap, validate_image_files


def test_validate_image_files_detects_corrupt_mismatch_and_duplicates(tmp_path: Path):
    good1 = tmp_path / "good1.png"
    good2 = tmp_path / "good2.png"
    wrong_sz = tmp_path / "wrong.png"
    bad = tmp_path / "corrupt.png"

    Image.new("RGB", (224, 224), color=(120, 120, 120)).save(good1)
    good2.write_bytes(good1.read_bytes())  # exact duplicate
    Image.new("RGB", (64, 64), color=(50, 50, 50)).save(wrong_sz)
    bad.write_bytes(b"not-a-valid-png")

    report = validate_image_files([good1, good2, wrong_sz, bad], expected_size=(224, 224))
    assert report.total_checked == 4
    assert report.valid_count == 3
    assert len(report.corrupted_files) == 1
    assert len(report.dimension_mismatches) == 1
    assert len(report.duplicate_hashes) == 1


def test_find_cross_split_md5_overlap(tmp_path: Path):
    a = tmp_path / "train_0.png"
    b = tmp_path / "val_0.png"
    c = tmp_path / "val_1.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(a)
    b.write_bytes(a.read_bytes())
    Image.new("RGB", (32, 32), color=(200, 10, 10)).save(c)

    overlap = find_cross_split_md5_overlap([a], [b, c])
    assert len(overlap) == 1
