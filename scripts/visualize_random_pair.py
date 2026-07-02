r"""Visualize one random SAR/optical pair from a split CSV.

Run from the project root:
  python .\scripts\visualize_random_pair.py --split train

The script loads one random pair, applies the same default normalization used
for training, unnormalizes it back to image pixels, and saves a side-by-side
preview.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
except ModuleNotFoundError:
    venv_packages = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
    if venv_packages.is_dir():
        sys.path.insert(0, str(venv_packages))
    import torch

from sar_optical_dataset import build_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a random SAR/optical training pair.")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Dataset split to sample.")
    parser.add_argument("--image-size", type=int, default=256, help="Image size used by the dataset transform.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for repeatable sampling.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "visualizations" / "random_pair.png",
        help="Path where the visualization PNG will be saved.",
    )
    parser.add_argument("--show", action="store_true", help="Open the saved visualization after writing it.")
    return parser.parse_args()


def unnormalize_image(tensor: torch.Tensor) -> Image.Image:
    """Convert a normalized CHW tensor in [-1, 1] back to a PIL RGB image."""

    tensor = tensor.detach().cpu()
    tensor = (tensor * 0.5) + 0.5
    tensor = tensor.clamp(0.0, 1.0)
    tensor = (tensor * 255).byte()
    array = tensor.permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def make_side_by_side(sar_image: Image.Image, optical_image: Image.Image, pair_id: str) -> Image.Image:
    label_height = 32
    gap = 12
    width = sar_image.width + gap + optical_image.width
    height = max(sar_image.height, optical_image.height) + label_height
    canvas = Image.new("RGB", (width, height), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    canvas.paste(sar_image, (0, label_height))
    canvas.paste(optical_image, (sar_image.width + gap, label_height))

    draw.text((8, 8), f"SAR | pair_id={pair_id}", fill=(20, 20, 20))
    draw.text((sar_image.width + gap + 8, 8), "Optical", fill=(20, 20, 20))
    return canvas


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    dataset = build_dataset(args.split, image_size=args.image_size, augment=False)
    index = random.randrange(len(dataset))
    sample = dataset[index]

    sar_image = unnormalize_image(sample["sar"])
    optical_image = unnormalize_image(sample["optical"])
    preview = make_side_by_side(sar_image, optical_image, sample["pair_id"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(args.output)

    print(f"Split: {args.split}")
    print(f"Random index: {index}")
    print(f"Pair id: {sample['pair_id']}")
    print(f"Saved visualization: {args.output}")

    if args.show:
        preview.show()


if __name__ == "__main__":
    main()
