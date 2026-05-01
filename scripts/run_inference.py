#!/usr/bin/env python3
"""
CLI for running object detection or classification inference on a folder or video.
Outputs COCO JSON (detection) or classifications JSON, optionally pushes to PostgreSQL.
"""

import argparse
from pathlib import Path

from maui63_data_archiving.ml.cosine_sim import CosineSimilarityClassifier
from maui63_data_archiving.pipelines.prelabel import run_prelabel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run detection or classification on folder/video (pre-labeling)"
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Path to folder of images or video file",
    )
    parser.add_argument(
        "--pipeline",
        "-p",
        choices=["detection", "classification"],
        default="detection",
        help="Pipeline type (default: detection)",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        default=None,
        help="Path to checkpoint (detection: RF-DETR; ignored for classification)",
    )
    parser.add_argument(
        "--positive-refs",
        type=Path,
        nargs="+",
        default=None,
        help="Positive reference images (classification only)",
    )
    parser.add_argument(
        "--negative-refs",
        type=Path,
        nargs="+",
        default=None,
        help="Negative reference images (classification only)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output path (COCO JSON or classifications.json)",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=0.3,
        help="Threshold (detection confidence or classification score)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=640,
        help="Tile size for tiled inference, 0 for full frame (default: 640)",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="PostgreSQL connection URI to store results",
    )
    parser.add_argument(
        "--no-output",
        action="store_true",
        help="Do not write output files",
    )
    args = parser.parse_args()

    if not args.source.exists():
        parser.error(f"Source does not exist: {args.source}")

    model = None
    if args.pipeline == "classification":
        if not args.positive_refs:
            parser.error("Classification pipeline requires --positive-refs")
        model = CosineSimilarityClassifier(
            positive_refs=[str(p) for p in args.positive_refs],
            negative_refs=[str(p) for p in args.negative_refs] if args.negative_refs else None,
            threshold=args.threshold,
        )

    output_path = None
    output_coco = None
    if not args.no_output:
        base = args.output or (args.source if args.source.is_dir() else args.source.parent)
        base = Path(base)
        if args.pipeline == "detection":
            output_coco = base / "_annotations.coco.json" if base.is_dir() else base
        else:
            output_path = base / "classifications.json" if base.is_dir() else base

    results = run_prelabel(
        source_path=args.source,
        model=model,
        model_path=args.model,
        pipeline_type=args.pipeline,
        output_path=output_path,
        output_coco=output_coco,
        output_db=bool(args.db),
        db_uri=args.db,
        threshold=args.threshold,
        tile_size=args.tile_size if args.tile_size else None,
    )

    if args.pipeline == "detection":
        n_with = sum(1 for r in results if r.get("detections"))
        print(f"Found {n_with} images/frames with detections (of {len(results)} total)")
    else:
        n_pos = sum(1 for r in results if r.get("classification", {}).get("label") == "positive")
        print(f"Found {n_pos} positive frames (of {len(results)} total)")
    if output_path or output_coco:
        print("Wrote output")
    if args.db:
        print("Stored results in PostgreSQL")


if __name__ == "__main__":
    main()
