r"""Thorough smoke tests for SAROpticalPairsDataset.

Run from the project root:
  python .\scripts\test.py
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sar_optical_dataset import (  # noqa: E402
    SAROpticalPairsDataset,
    PairedRandomHorizontalFlip,
    PairedRandomVerticalFlip,
    build_dataset,
    build_default_transforms,
)


def make_rgb_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def write_manifest(csv_path: Path, rows: list[dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["pair_id", "sar_path", "opt_path"])
        writer.writeheader()
        writer.writerows(rows)


def assert_raises(expected_exception: type[Exception], fn, message_part: str | None = None) -> None:
    try:
        fn()
    except expected_exception as error:
        if message_part is not None:
            assert message_part in str(error), f"Expected {message_part!r} in {error!r}"
        return
    raise AssertionError(f"Expected {expected_exception.__name__} to be raised")


def build_temporary_dataset(root: Path) -> Path:
    colors = [
        ("1", (10, 20, 30), (40, 50, 60)),
        ("2", (70, 80, 90), (100, 110, 120)),
        ("3", (130, 140, 150), (160, 170, 180)),
    ]
    rows = []
    for pair_id, sar_color, opt_color in colors:
        sar_path = Path("sar") / f"{pair_id}.png"
        opt_path = Path("opt") / f"{pair_id}.png"
        make_rgb_image(root / sar_path, sar_color)
        make_rgb_image(root / opt_path, opt_color)
        rows.append(
            {
                "pair_id": pair_id,
                "sar_path": sar_path.as_posix(),
                "opt_path": opt_path.as_posix(),
            }
        )

    csv_path = root / "pairs.csv"
    write_manifest(csv_path, rows)
    return csv_path


def test_dataset_loads_csv_images_and_transforms() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        csv_path = build_temporary_dataset(root)
        sar_transform, optical_transform = build_default_transforms(image_size=32, normalize=False)

        dataset = SAROpticalPairsDataset(
            csv_path=csv_path,
            root_dir=root,
            sar_transform=sar_transform,
            optical_transform=optical_transform,
        )

        assert len(dataset) == 3
        sample = dataset[0]
        assert set(sample) == {"pair_id", "sar", "optical"}
        assert sample["pair_id"] == "1"
        assert isinstance(sample["sar"], torch.Tensor)
        assert isinstance(sample["optical"], torch.Tensor)
        assert sample["sar"].shape == (3, 32, 32)
        assert sample["optical"].shape == (3, 32, 32)
        assert sample["sar"].dtype == torch.float32
        assert sample["optical"].dtype == torch.float32
        assert 0.0 <= float(sample["sar"].min()) <= float(sample["sar"].max()) <= 1.0
        assert 0.0 <= float(sample["optical"].min()) <= float(sample["optical"].max()) <= 1.0


def test_dataloader_batches_pairs() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        csv_path = build_temporary_dataset(root)
        sar_transform, optical_transform = build_default_transforms(image_size=24, normalize=True)
        dataset = SAROpticalPairsDataset(
            csv_path=csv_path,
            root_dir=root,
            sar_transform=sar_transform,
            optical_transform=optical_transform,
        )

        loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
        batch = next(iter(loader))

        assert batch["pair_id"] == ["1", "2"]
        assert batch["sar"].shape == (2, 3, 24, 24)
        assert batch["optical"].shape == (2, 3, 24, 24)
        assert batch["sar"].dtype == torch.float32
        assert batch["optical"].dtype == torch.float32
        assert -1.0 <= float(batch["sar"].min()) <= float(batch["sar"].max()) <= 1.0
        assert -1.0 <= float(batch["optical"].min()) <= float(batch["optical"].max()) <= 1.0


def test_tuple_return_mode() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        csv_path = build_temporary_dataset(root)
        transform, _ = build_default_transforms(image_size=16, normalize=False)
        dataset = SAROpticalPairsDataset(
            csv_path=csv_path,
            root_dir=root,
            sar_transform=transform,
            optical_transform=transform,
            return_dict=False,
        )

        sar_image, optical_image = dataset[0]
        assert sar_image.shape == (3, 16, 16)
        assert optical_image.shape == (3, 16, 16)


def test_absolute_image_paths_are_supported() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        sar_path = root / "sar_abs.png"
        opt_path = root / "opt_abs.png"
        make_rgb_image(sar_path, (1, 2, 3))
        make_rgb_image(opt_path, (4, 5, 6))

        csv_path = root / "absolute_pairs.csv"
        write_manifest(
            csv_path,
            [
                {
                    "pair_id": "abs",
                    "sar_path": str(sar_path),
                    "opt_path": str(opt_path),
                }
            ],
        )
        transform, _ = build_default_transforms(image_size=8, normalize=False)
        dataset = SAROpticalPairsDataset(csv_path, root_dir=root, sar_transform=transform, optical_transform=transform)

        sample = dataset[0]
        assert sample["pair_id"] == "abs"
        assert sample["sar"].shape == (3, 8, 8)
        assert sample["optical"].shape == (3, 8, 8)


def test_pair_flips_transform_both_images_together() -> None:
    sar_image = Image.new("RGB", (2, 2))
    sar_image.putdata([(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)])
    optical_image = Image.new("RGB", (2, 2))
    optical_image.putdata([(10, 0, 0), (20, 0, 0), (30, 0, 0), (40, 0, 0)])

    flipped_sar, flipped_optical = PairedRandomHorizontalFlip(p=1.0)(sar_image, optical_image)
    assert list(flipped_sar.getdata()) == [(2, 0, 0), (1, 0, 0), (4, 0, 0), (3, 0, 0)]
    assert list(flipped_optical.getdata()) == [(20, 0, 0), (10, 0, 0), (40, 0, 0), (30, 0, 0)]

    flipped_sar, flipped_optical = PairedRandomVerticalFlip(p=1.0)(sar_image, optical_image)
    assert list(flipped_sar.getdata()) == [(3, 0, 0), (4, 0, 0), (1, 0, 0), (2, 0, 0)]
    assert list(flipped_optical.getdata()) == [(30, 0, 0), (40, 0, 0), (10, 0, 0), (20, 0, 0)]


def test_bad_csv_inputs_fail_clearly() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        assert_raises(
            FileNotFoundError,
            lambda: SAROpticalPairsDataset(root / "missing.csv", root_dir=root),
            "CSV manifest does not exist",
        )

        missing_columns_csv = root / "missing_columns.csv"
        with missing_columns_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["pair_id", "sar_path"])
            writer.writeheader()
            writer.writerow({"pair_id": "1", "sar_path": "sar/1.png"})
        assert_raises(
            ValueError,
            lambda: SAROpticalPairsDataset(missing_columns_csv, root_dir=root),
            "missing required column",
        )

        empty_csv = root / "empty.csv"
        write_manifest(empty_csv, [])
        assert_raises(
            ValueError,
            lambda: SAROpticalPairsDataset(empty_csv, root_dir=root),
            "has no samples",
        )


def test_real_train_manifest_if_available() -> None:
    manifest_path = PROJECT_ROOT / "data" / "splits" / "qxslab_saropt" / "train.csv"
    if not manifest_path.is_file():
        print("Skipping real manifest smoke test: train.csv not found")
        return

    dataset = build_dataset("train", image_size=64, augment=True)
    assert len(dataset) == 16000
    sample = dataset[0]
    assert sample["sar"].shape == (3, 64, 64)
    assert sample["optical"].shape == (3, 64, 64)

    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    assert batch["sar"].shape == (4, 3, 64, 64)
    assert batch["optical"].shape == (4, 3, 64, 64)


def run_all_tests() -> None:
    tests = [
        test_dataset_loads_csv_images_and_transforms,
        test_dataloader_batches_pairs,
        test_tuple_return_mode,
        test_absolute_image_paths_are_supported,
        test_pair_flips_transform_both_images_together,
        test_bad_csv_inputs_fail_clearly,
        test_real_train_manifest_if_available,
    ]

    for test in tests:
        test()
        print(f"PASS: {test.__name__}")

    print("All dataset tests passed.")


if __name__ == "__main__":
    run_all_tests()
