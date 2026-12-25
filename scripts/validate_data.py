"""Executable CLI to validate chest X-ray dataset directory integrity and class structure.

Usage:
    python scripts/validate_data.py --data-dir data/pneumoniamnist
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_validation import validate_image_dataset_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Medical Chest X-Ray dataset directory.")
    parser.add_argument("--data-dir", required=True, help="Path to dataset split directory containing class folders.")
    args = parser.parse_args()

    target = Path(args.data_dir)
    if not target.exists():
        print(
            f"ERROR: Dataset directory not found: {target}\n"
            "Acquisition: Install `medmnist` (`pip install medmnist`) and run:\n"
            "  python -c \"import medmnist; medmnist.PneumoniaMNIST(split='test', download=True, size=224)\"",
            file=sys.stderr,
        )
        return 1

    try:
        report = validate_image_dataset_dir(target)
        print(f"VALID: {report}")
        return 0
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
