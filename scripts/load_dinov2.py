r"""Load the official pretrained DINOv2 model.

Run from the project root:
  python .\scripts\load_dinov2.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model import load_dinov2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load official pretrained DINOv2.")
    parser.add_argument(
        "--model-name",
        default="dinov2_vitb14",
        choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"],
        help="Official DINOv2 model name.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_dinov2(model_name=args.model_name, device=args.device)
    print(f"Loaded pretrained DINOv2: {args.model_name}")
    print(f"Device: {args.device}")
    print(model)


if __name__ == "__main__":
    main()
