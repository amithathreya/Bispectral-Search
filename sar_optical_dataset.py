"""PyTorch dataset for paired SAR and optical image manifests."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


ImageTransform = Callable[[Image.Image], object]
PairTransform = Callable[[Image.Image, Image.Image], tuple[Image.Image, Image.Image]]


class SAROpticalPairsDataset(Dataset):
    """Read paired SAR/optical images from a CSV manifest.

    Expected CSV columns:
      pair_id,sar_path,opt_path

    By default, relative image paths are resolved from the project root.
    """

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path | None = None,
        sar_transform: ImageTransform | None = None,
        optical_transform: ImageTransform | None = None,
        shared_transform: ImageTransform | None = None,
        pair_transform: PairTransform | None = None,
        return_dict: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent
        self.sar_transform = sar_transform
        self.optical_transform = optical_transform
        self.shared_transform = shared_transform
        self.pair_transform = pair_transform
        self.return_dict = return_dict
        self.samples = self._read_samples()

    def _read_samples(self) -> list[dict[str, str]]:
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"CSV manifest does not exist: {self.csv_path}")

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required_columns = {"pair_id", "sar_path", "opt_path"}
            missing_columns = required_columns - set(reader.fieldnames or [])
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"CSV is missing required column(s): {missing}")

            samples = []
            for row in reader:
                samples.append(
                    {
                        "pair_id": row["pair_id"],
                        "sar_path": row["sar_path"],
                        "opt_path": row["opt_path"],
                    }
                )

        if not samples:
            raise ValueError(f"CSV manifest has no samples: {self.csv_path}")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        sar_path = self._resolve_path(sample["sar_path"])
        optical_path = self._resolve_path(sample["opt_path"])

        sar_image = Image.open(sar_path).convert("RGB")
        optical_image = Image.open(optical_path).convert("RGB")

        if self.pair_transform is not None:
            sar_image, optical_image = self.pair_transform(sar_image, optical_image)

        if self.shared_transform is not None:
            sar_image = self.shared_transform(sar_image)
            optical_image = self.shared_transform(optical_image)

        if self.sar_transform is not None:
            sar_image = self.sar_transform(sar_image)
        if self.optical_transform is not None:
            optical_image = self.optical_transform(optical_image)

        if self.return_dict:
            return {
                "pair_id": sample["pair_id"],
                "sar": sar_image,
                "optical": optical_image,
            }
        return sar_image, optical_image

    def _resolve_path(self, path: str) -> Path:
        image_path = Path(path)
        if image_path.is_absolute():
            return image_path
        return self.root_dir / image_path


class PairedRandomHorizontalFlip:
    """Flip both images together with probability p."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sar_image: Image.Image, optical_image: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() >= self.p:
            return sar_image, optical_image
        return sar_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), optical_image.transpose(
            Image.Transpose.FLIP_LEFT_RIGHT
        )


class PairedRandomVerticalFlip:
    """Flip both images together with probability p."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sar_image: Image.Image, optical_image: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() >= self.p:
            return sar_image, optical_image
        return sar_image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), optical_image.transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )


class ComposePairTransforms:
    """Compose transforms that accept and return a SAR/optical image pair."""

    def __init__(self, pair_transforms: list[PairTransform]) -> None:
        self.pair_transforms = pair_transforms

    def __call__(self, sar_image: Image.Image, optical_image: Image.Image) -> tuple[Image.Image, Image.Image]:
        for pair_transform in self.pair_transforms:
            sar_image, optical_image = pair_transform(sar_image, optical_image)
        return sar_image, optical_image


def build_default_transforms(
    image_size: int | tuple[int, int] = 256,
    normalize: bool = True,
) -> tuple[ImageTransform, ImageTransform]:
    """Build basic SAR and optical transforms for model training."""

    transform_steps = [
        transforms.Resize((image_size, image_size) if isinstance(image_size, int) else image_size),
        transforms.ToTensor(),
    ]
    if normalize:
        transform_steps.append(transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))

    image_transform = transforms.Compose(transform_steps)
    return image_transform, image_transform


def build_dataset(
    split: str = "train",
    splits_dir: str | Path = "data/splits/qxslab_saropt",
    root_dir: str | Path | None = None,
    image_size: int | tuple[int, int] = 256,
    augment: bool = False,
    return_dict: bool = True,
) -> SAROpticalPairsDataset:
    """Convenience helper for train/val/test CSVs generated by split_sar_opt_pairs.py."""

    project_root = Path(__file__).resolve().parent
    manifest_path = Path(splits_dir) / f"{split}.csv"
    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path

    sar_transform, optical_transform = build_default_transforms(image_size=image_size)
    pair_transform = None
    if augment and split == "train":
        pair_transform = ComposePairTransforms(
            [
                PairedRandomHorizontalFlip(p=0.5),
                PairedRandomVerticalFlip(p=0.5),
            ]
        )

    return SAROpticalPairsDataset(
        csv_path=manifest_path,
        root_dir=root_dir or project_root,
        sar_transform=sar_transform,
        optical_transform=optical_transform,
        pair_transform=pair_transform,
        return_dict=return_dict,
    )


if __name__ == "__main__":
    dataset = build_dataset("train")
    sample = dataset[0]
    print(f"Dataset size: {len(dataset)}")
    print(f"Pair id: {sample['pair_id']}")
    print(f"SAR tensor shape: {tuple(sample['sar'].shape)}")
    print(f"Optical tensor shape: {tuple(sample['optical'].shape)}")
