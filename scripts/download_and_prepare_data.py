"""Executable CLI to acquire PneumoniaMNIST 224x224 via MedMNIST, validate native .npz,
and optionally export to deterministic class directories ({train,val,test}/{Normal,Pneumonia}).

Usage:
    python scripts/download_and_prepare_data.py --dest data/medmnist --export-dir data/pneumoniamnist
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_validation import (  # noqa: E402
    export_pneumoniamnist_npz_to_dirs,
    validate_image_dataset_dir,
    validate_pneumoniamnist_npz,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download, validate, and optionally export PneumoniaMNIST 224x224.")
    parser.add_argument("--dest", default="data/medmnist", help="Directory to store downloaded .npz archive.")
    parser.add_argument("--size", type=int, default=224, help="MedMNIST image resolution (default: 224).")
    parser.add_argument("--export-dir", default=None, help="Optional directory to export class-folder PNGs.")
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        import medmnist
    except ImportError:
        print("ERROR: `medmnist` is not installed. Run `pip install medmnist` first.", file=sys.stderr)
        return 1

    medmnist.PneumoniaMNIST(split="test", root=str(dest), download=True, size=args.size)
    npz_name = "pneumoniamnist.npz" if args.size == 28 else f"pneumoniamnist_{args.size}.npz"
    npz_path = dest / npz_name
    summary = validate_pneumoniamnist_npz(npz_path, expected_size=args.size)
    print("NATIVE NPZ VALIDATION:", json.dumps(summary, indent=2))

    if args.export_dir:
        exp_dir = Path(args.export_dir)
        counts = export_pneumoniamnist_npz_to_dirs(npz_path, exp_dir)
        test_check = validate_image_dataset_dir(exp_dir / "test", expected_size=(args.size, args.size))
        print("EXPORTED SPLITS:", json.dumps(counts))
        print("EXPORTED TEST DIR CHECK:", json.dumps(test_check, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
