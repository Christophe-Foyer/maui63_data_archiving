"""
Pre-labeling pipeline: run inference and optionally write output or push to DB.
Supports detection (COCO JSON) and classification (JSON) pipelines.
"""

import json
from pathlib import Path
from typing import Any, List, Literal, Optional, Union

from maui63_data_archiving.pipelines.inference import (
    run_classification_inference,
    run_detection_inference,
    run_inference,
)


def detections_to_coco(
    results: List[dict],
    output_path: Union[str, Path],
    source_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Write detection results to a COCO-format JSON file.

    Args:
        results: Output from run_detection_inference().
        output_path: Path to write _annotations.coco.json.
        source_path: Optional base path for image file_name resolution.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    categories_set = set()
    ann_id = 0

    for r in results:
        image_id = len(images) + 1
        file_name = r["image_id"]
        w = r.get("width", 0)
        h = r.get("height", 0)

        images.append({
            "id": image_id,
            "file_name": file_name,
            "width": w,
            "height": h,
        })

        for det in r.get("detections", []):
            ann_id += 1
            bbox = det["bbox"]
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]

            categories_set.add(det["class_name"])

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": det["class_id"],
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
                "segmentation": [],
                "score": det["confidence"],
            })

    categories = [
        {"id": i, "name": name, "supercategory": "animal"}
        for i, name in enumerate(sorted(categories_set), start=1)
    ]

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    with open(output_path, "w") as f:
        json.dump(coco, f, indent=2)


def classifications_to_json(
    results: List[dict],
    output_path: Union[str, Path],
) -> None:
    """
    Write classification results to a JSON file.

    Args:
        results: Output from run_classification_inference().
        output_path: Path to write JSON.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    out = [
        {
            "image_id": r["image_id"],
            "image_index": r["image_index"],
            "label": r["classification"]["label"],
            "score": r["classification"]["score"],
        }
        for r in results
    ]

    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)


def run_prelabel(
    source_path: Union[str, Path],
    model: Optional[Any] = None,
    model_path: Optional[Union[str, Path]] = None,
    pipeline_type: Literal["detection", "classification"] = "detection",
    output_path: Optional[Union[str, Path]] = None,
    output_coco: Optional[Union[str, Path]] = None,
    output_db: bool = False,
    db_uri: Optional[str] = None,
    threshold: float = 0.3,
    tile_size: Optional[int] = 640,
    **kwargs,
) -> List[dict]:
    """
    Run inference and optionally write output or push to PostgreSQL.

    Args:
        source_path: Folder or video to process.
        model: Model instance (detector or classifier). If None, uses model_path for detection.
        model_path: Path to checkpoint. Used for detection when model is None.
        pipeline_type: "detection" or "classification".
        output_path: Generic output path. For detection -> COCO JSON. For classification -> JSON.
        output_coco: Explicit path for COCO JSON (detection only). Overrides output_path.
        output_db: If True, push to PostgreSQL (requires db_uri).
        db_uri: PostgreSQL connection string.
        threshold: Detection/classification threshold.
        tile_size: Tile size for inference.
        **kwargs: Passed to run_inference.

    Returns:
        List of results from run_inference().
    """
    results = run_inference(
        source_path=source_path,
        model=model,
        model_path=model_path,
        pipeline_type=pipeline_type,
        threshold=threshold,
        tile_size=tile_size,
        progress=True,
        **kwargs,
    )

    if pipeline_type == "detection":
        coco_path = output_coco or output_path
        if coco_path is not None:
            out = Path(coco_path)
            if out.suffix != ".json":
                out = out / "_annotations.coco.json"
            detections_to_coco(results, out, source_path)

    elif pipeline_type == "classification":
        if output_path:
            out = Path(output_path)
            if out.suffix != ".json":
                out = out / "classifications.json"
            classifications_to_json(results, out)

    if output_db and db_uri:
        try:
            from maui63_data_archiving.db.repository import insert_detections_batch
            if pipeline_type == "detection":
                insert_detections_batch(db_uri, results, source=str(source_path))
            else:
                # Classification: store as detections with special format, or skip for now
                # For now we only support DB insert for detection
                pass
        except ImportError:
            raise ImportError(
                "DB support requires psycopg2. Install with: pip install psycopg2-binary"
            )

    return results
