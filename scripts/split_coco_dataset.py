"""
CLI for splitting a COCO dataset into train/valid/test splits.
"""

import argparse
import logging

from maui63_data_archiving.utils.split_coco import split_coco_dataset

logging.basicConfig(level=logging.INFO)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split a COCO dataset into train/valid/test splits"
    )
    parser.add_argument(
        "input_json",
        help="Path to COCO annotations JSON (e.g. _annotations.coco.json)",
    )
    parser.add_argument(
        "images_dir",
        help="Directory containing the images referenced in the annotations",
    )
    parser.add_argument(
        "output_dir",
        help="Output directory for train/valid/test splits",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of images for training (default: 0.8)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of images for validation (default: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    split_coco_dataset(
        args.input_json,
        args.images_dir,
        args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
