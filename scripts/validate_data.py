"""Executable CLI to validate PneumoniaMNIST native .npz OR exported class-directory splits.

Usage:
    python scripts/validate_data.py --npz data/medmnist/pneumoniamnist_224.npz
    python scripts/validate_data.py --data-dir data/pneumoniamnist/test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_validation import validate_image_dataset_dir, validate_pneumoniamnist_npz  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate PneumoniaMNIST .npz archive or exported class directory.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--npz", help="Path to native MedMNIST pneumoniamnist_224.npz file.")
    group.add_argument("--data-dir", help="Path to exported split directory containing Normal/ and Pneumonia/.")
    parser.add_argument("--size", type=int, default=224, help="Expected image resolution (default: 224).")
    args = parser.parse_args()

    try:
        if args.npz:
            report = validate_pneumoniamnist_npz(Path(args.npz), expected_size=args.size)
        else:
            report = validate_image_dataset_dir(Path(args.data_dir), expected_size=(args.size, args.size))
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(
            f"VALIDATION FAILED: {exc}\n"
            "Tip: Run `python scripts/download_and_prepare_data.py --dest data/medmnist --export-dir data/pneumoniamnist`",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
