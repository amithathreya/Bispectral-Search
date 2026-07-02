"""Create train/val/test manifests for paired SAR and optical images.

Pairs are matched by identical filename stem, for example:
  sar_256_oc_0.2/123.png <-> opt_256_oc_0.2/123.png
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Pair:
    pair_id: str
    sar_path: Path
    opt_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split matched SAR/optical image pairs into train/val/test manifests."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data/QXSLAB_SAROPT/QXSLAB_SAROPT",
        help="Directory containing the SAR and optical modality folders.",
    )
    parser.add_argument(
        "--sar-dir",
        default="sar_256_oc_0.2",
        help="SAR image directory name under --dataset-root.",
    )
    parser.add_argument(
        "--opt-dir",
        default="opt_256_oc_0.2",
        help="Optical image directory name under --dataset-root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/splits/qxslab_saropt",
        help="Directory where split manifests and optional copied images are written.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of matched pairs assigned to training.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of matched pairs assigned to validation.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Fraction of matched pairs assigned to testing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic shuffling.",
    )
    parser.add_argument(
        "--copy-files",
        action="store_true",
        help="Also copy images into output-dir/{train,val,test}/{sar,opt}.",
    )
    return parser.parse_args()


def collect_images(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")

    images: dict[str, Path] = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images[path.stem] = path
    return images


def sort_key(pair: Pair) -> tuple[int, int | str]:
    if pair.pair_id.isdigit():
        return (0, int(pair.pair_id))
    return (1, pair.pair_id)


def build_pairs(sar_dir: Path, opt_dir: Path) -> tuple[list[Pair], list[str], list[str]]:
    sar_images = collect_images(sar_dir)
    opt_images = collect_images(opt_dir)

    matched_ids = sorted(set(sar_images) & set(opt_images), key=lambda item: int(item) if item.isdigit() else item)
    sar_only = sorted(set(sar_images) - set(opt_images))
    opt_only = sorted(set(opt_images) - set(sar_images))

    pairs = [
        Pair(pair_id=pair_id, sar_path=sar_images[pair_id], opt_path=opt_images[pair_id])
        for pair_id in matched_ids
    ]
    return pairs, sar_only, opt_only


def split_pairs(
    pairs: list[Pair], train_ratio: float, val_ratio: float, test_ratio: float, seed: int
) -> dict[str, list[Pair]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-8:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.6f} "
            f"({train_ratio} + {val_ratio} + {test_ratio})."
        )

    shuffled = pairs[:]
    random.Random(seed).shuffle(shuffled)

    train_count = int(len(shuffled) * train_ratio)
    val_count = int(len(shuffled) * val_ratio)

    train = shuffled[:train_count]
    val = shuffled[train_count : train_count + val_count]
    test = shuffled[train_count + val_count :]

    return {
        "train": sorted(train, key=sort_key),
        "val": sorted(val, key=sort_key),
        "test": sorted(test, key=sort_key),
    }


def relative_to_project_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def write_manifest(path: Path, pairs: list[Pair]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["pair_id", "sar_path", "opt_path"])
        for pair in pairs:
            writer.writerow(
                [
                    pair.pair_id,
                    relative_to_project_root(pair.sar_path),
                    relative_to_project_root(pair.opt_path),
                ]
            )


def write_unmatched_report(path: Path, sar_only: list[str], opt_only: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["modality", "pair_id"])
        for pair_id in sar_only:
            writer.writerow(["sar_only", pair_id])
        for pair_id in opt_only:
            writer.writerow(["opt_only", pair_id])


def copy_split_files(output_dir: Path, splits: dict[str, list[Pair]]) -> None:
    for split_name, pairs in splits.items():
        sar_output = output_dir / split_name / "sar"
        opt_output = output_dir / split_name / "opt"
        sar_output.mkdir(parents=True, exist_ok=True)
        opt_output.mkdir(parents=True, exist_ok=True)

        for pair in pairs:
            shutil.copy2(pair.sar_path, sar_output / pair.sar_path.name)
            shutil.copy2(pair.opt_path, opt_output / pair.opt_path.name)


def main() -> None:
    args = parse_args()

    dataset_root = args.dataset_root
    sar_dir = dataset_root / args.sar_dir
    opt_dir = dataset_root / args.opt_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs, sar_only, opt_only = build_pairs(sar_dir, opt_dir)
    if not pairs:
        raise RuntimeError(f"No matching SAR/optical pairs found in {sar_dir} and {opt_dir}.")

    splits = split_pairs(
        pairs=pairs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    for split_name, split_pairs_list in splits.items():
        write_manifest(output_dir / f"{split_name}.csv", split_pairs_list)

    write_manifest(output_dir / "all_pairs.csv", sorted(pairs, key=sort_key))
    write_unmatched_report(output_dir / "unmatched.csv", sar_only, opt_only)

    if args.copy_files:
        copy_split_files(output_dir, splits)

    print(f"Matched pairs: {len(pairs)}")
    print(f"Unmatched SAR images: {len(sar_only)}")
    print(f"Unmatched optical images: {len(opt_only)}")
    for split_name, split_pairs_list in splits.items():
        print(f"{split_name}: {len(split_pairs_list)} pairs")
    print(f"Manifests written to: {output_dir}")
    if args.copy_files:
        print(f"Copied split images under: {output_dir}")


if __name__ == "__main__":
    main()
