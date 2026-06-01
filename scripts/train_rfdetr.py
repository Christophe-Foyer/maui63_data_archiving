#!/usr/bin/env python
"""Train RF-DETR for marine mammal detection on COCO-format tile datasets.

Collects all --datasets, merges them into a single COCO dataset, then launches
RF-DETR training.  When only one dataset is found, the merge step is skipped.
Only datasets with a Roboflow-layout train split (train/_annotations.coco.json)
can be fed to RF-DETR directly; aerial-layout datasets need tiling/conversion first.

Usage:
    # Basic (uses data/external + data/processed/maui63_dolphins_split by default):
    uv run python scripts/train_rfdetr.py

    # Custom args:
    uv run python scripts/train_rfdetr.py --epochs 150 --batch-size 8 --model large

    # Resume from checkpoint:
    uv run python scripts/train_rfdetr.py --resume models/rfdetr/best.pth
"""

import argparse
from pathlib import Path

from rfdetr import RFDETRBase, RFDETRLarge

from maui63_data_archiving.ml.dataset import merge_coco_datasets

BASE_DIR = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description="Train RF-DETR detector on marine mammal tiles")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        metavar="PATH",
        help=(
            "Dataset root directories (each must have train/_annotations.coco.json). "
            "Default: all subdirs of data/external/ plus data/processed/maui63_dolphins_split."
        ),
    )
    p.add_argument(
        "--merged-dir",
        default=str(BASE_DIR / "data" / "processed" / "merged_rfdetr"),
        help="Where to write the merged COCO dataset when combining multiple sources",
    )
    p.add_argument(
        "--model",
        default="base",
        choices=["base", "large"],
        help="RF-DETR model size (default: base, 29M params)",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--output-dir",
        default=str(BASE_DIR / "models" / "rfdetr"),
        help="Where to save checkpoints and metrics",
    )
    p.add_argument("--resume", default=None, help="Resume training from a checkpoint path")
    p.add_argument(
        "--no-tensorboard", action="store_true", help="Disable TensorBoard logging"
    )
    return p.parse_args()


def _default_datasets():
    """Scan data/external/ subdirs + data/processed/maui63_dolphins_split."""
    dirs = []
    external = BASE_DIR / "data" / "external"
    if external.exists():
        dirs.extend(sorted(str(p) for p in external.iterdir() if p.is_dir()))
    processed = BASE_DIR / "data" / "processed" / "maui63_dolphins_split"
    if processed.exists():
        dirs.append(str(processed))
    return dirs


def main():
    args = parse_args()

    candidates = args.datasets if args.datasets is not None else _default_datasets()
    # RF-DETR needs standard Roboflow layout (train/_annotations.coco.json)
    dataset_dirs = [
        d for d in candidates
        if (Path(d) / "train" / "_annotations.coco.json").exists()
    ]

    if not dataset_dirs:
        raise RuntimeError(
            "No valid RF-DETR datasets found. Each must have train/_annotations.coco.json. "
            "Aerial-format datasets (train.json at root) need to be tiled and converted first."
        )

    if len(dataset_dirs) == 1:
        dataset_dir = dataset_dirs[0]
        print(f"Single dataset: {dataset_dir}")
    else:
        print(f"Merging {len(dataset_dirs)} datasets into {args.merged_dir}")
        for d in dataset_dirs:
            print(f"  {d}")
        merge_coco_datasets(dataset_dirs, args.merged_dir)
        dataset_dir = args.merged_dir

    ModelClass = RFDETRBase if args.model == "base" else RFDETRLarge
    model = ModelClass()

    print(f"\nTraining RF-DETR-{args.model.capitalize()}  |  {args.epochs} epochs")
    print(f"  dataset : {dataset_dir}")
    print(f"  output  : {args.output_dir}")

    model.train(
        dataset_dir=dataset_dir,
        dataset_file="roboflow",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        resume=args.resume,
        tensorboard=not args.no_tensorboard,
    )


if __name__ == "__main__":
    main()
