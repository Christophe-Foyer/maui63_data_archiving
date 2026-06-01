"""
Inference pipeline: run detector or classifier on folder or video.
Supports detection (bounding boxes) and classification (positive/negative) pipelines.
Designed to be callable from Airflow tasks.
"""

import hashlib
from pathlib import Path
from typing import Any, Iterator, List, Literal, Optional, Union

from tqdm import tqdm

from maui63_data_archiving.image_source.dataset import FrameDataset
from maui63_data_archiving.image_source.folder import FolderSource
from maui63_data_archiving.ml.detection import RFDETRDetector


def _iter_frames(
    source_path: Union[str, Path],
    tile_size: Optional[int] = 640,
) -> Iterator[tuple[int, str, Any, Optional[dict]]]:
    """
    Yield (index, identifier, image, tile_info) from folder or video.
    For video with tile_size, uses FrameDataset for tiled inference.
    tile_info: when tiling, dict with bbox, tile_x, tile_y, img_w, img_h; else None.
    """
    source = Path(source_path)
    if source.is_dir():
        folder = FolderSource(source, pattern="*")
        for i in range(len(folder)):
            path = folder.get_image_path(i)
            img = folder.get_image(i)
            ident = Path(path).name if path else str(path)
            yield (i, ident, img, None)
    else:
        dataset = FrameDataset(source, tile_size=tile_size or 640)
        for idx in range(len(dataset)):
            frame_idx = idx // dataset.tiles_per_frame
            tile_idx = idx % dataset.tiles_per_frame
            ty = tile_idx // dataset.tiles_x
            tx = tile_idx % dataset.tiles_x
            tile = dataset._get_tile(idx)
            x0 = int(tx * dataset.stride_x)
            y0 = int(ty * dataset.stride_y)
            x1 = min(x0 + dataset.tile_size, dataset.img_w)
            y1 = min(y0 + dataset.tile_size, dataset.img_h)
            tile_info = {
                "bbox": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
                "tile_x": tx,
                "tile_y": ty,
                "img_w": dataset.img_w,
                "img_h": dataset.img_h,
            }
            ident = f"{source.stem}_f{frame_idx:06d}_t{tx}_{ty}"
            yield (idx, ident, tile, tile_info)


def run_detection_inference(
    source_path: Union[str, Path],
    model: Optional[Any] = None,
    model_path: Optional[Union[str, Path]] = None,
    threshold: float = 0.3,
    tile_size: Optional[int] = 640,
    progress: bool = True,
    include_empty: bool = False,
) -> List[dict]:
    """
    Run object detection on folder or video.

    Args:
        source_path: Path to folder of images or video file.
        model: Detector instance with predict(image) -> List[dict]. If None, uses model_path.
        model_path: Path to RF-DETR checkpoint. Used only if model is None.
        threshold: Detection confidence threshold.
        tile_size: Tile size for tiled inference. None = full frame.
        progress: Show tqdm progress bar.
        include_empty: If True, include frames with no detections.

    Returns:
        List of dicts with image_id, image_index, detections, content_hash, width, height.
    """
    source = Path(source_path)
    if not source.exists():
        raise FileNotFoundError(source)

    if model is None:
        model = RFDETRDetector(
            checkpoint_path=model_path,
            threshold=threshold,
            optimize_for_inference=True,
        )

    results = []
    iterator = _iter_frames(source, tile_size)

    if progress:
        if source.is_dir():
            folder = FolderSource(source, pattern="*")
            total = len(folder)
        else:
            dataset = FrameDataset(source, tile_size=tile_size or 640)
            total = len(dataset)
        iterator = tqdm(iterator, total=total, desc="Detection")

    for idx, ident, img, tile_info in iterator:
        detections = model.predict(img, threshold=threshold)

        if detections or include_empty:
            content_hash = hashlib.sha256(img.tobytes()).hexdigest()[:16]
            result = {
                "image_id": ident,
                "image_index": idx,
                "detections": detections or [],
                "content_hash": content_hash,
                "width": img.shape[1],
                "height": img.shape[0],
            }
            if tile_info:
                result["bbox"] = tile_info["bbox"]
                result["tile_x"] = tile_info["tile_x"]
                result["tile_y"] = tile_info["tile_y"]
            results.append(result)

    return results


def run_classification_inference(
    source_path: Union[str, Path],
    model: Any,
    threshold: float = 0.0,
    tile_size: Optional[int] = 640,
    progress: bool = True,
    include_negative: bool = True,
) -> List[dict]:
    """
    Run classification on folder or video.

    Args:
        source_path: Path to folder of images or video file.
        model: Classifier with predict(image) and optionally predict_tiled(image, tile_size).
        tile_size: Tile size for tiled inference. None = full frame.
        progress: Show tqdm progress bar.
        include_negative: If True, include frames classified as negative.

    Returns:
        List of dicts with image_id, image_index, classification, content_hash, width, height.
        When tiling, also includes bbox, tile_x, tile_y.
    """
    source = Path(source_path)
    if not source.exists():
        raise FileNotFoundError(source)

    results = []
    iterator = _iter_frames(source, tile_size)

    if progress:
        if source.is_dir():
            folder = FolderSource(source, pattern="*")
            total = len(folder)
        else:
            dataset = FrameDataset(source, tile_size=tile_size or 640)
            total = len(dataset)
        iterator = tqdm(iterator, total=total, desc="Classification")

    use_predict_tiled = (
        source.is_dir()
        and tile_size
        and hasattr(model, "predict_tiled")
    )

    for idx, ident, img, tile_info in iterator:
        if use_predict_tiled:
            tile_results = model.predict_tiled(img, tile_size, threshold=threshold)
            for tr in tile_results:
                if include_negative or tr.get("label") == "positive":
                    x0, y0 = tr["bbox"]["x"], tr["bbox"]["y"]
                    w, h = tr["bbox"]["w"], tr["bbox"]["h"]
                    tile_slice = img[y0 : y0 + h, x0 : x0 + w]
                    content_hash = hashlib.sha256(tile_slice.tobytes()).hexdigest()[:16]
                    results.append({
                        "image_id": f"{ident}_t{tr['tile_x']}_{tr['tile_y']}",
                        "image_index": idx,
                        "classification": {"label": tr["label"], "score": tr["score"]},
                        "content_hash": content_hash,
                        "width": tr["bbox"]["w"],
                        "height": tr["bbox"]["h"],
                        "bbox": tr["bbox"],
                        "tile_x": tr["tile_x"],
                        "tile_y": tr["tile_y"],
                    })
        else:
            classification = model.predict(img, threshold=threshold)
            if include_negative or classification.get("label") == "positive":
                content_hash = hashlib.sha256(img.tobytes()).hexdigest()[:16]
                result = {
                    "image_id": ident,
                    "image_index": idx,
                    "classification": classification,
                    "content_hash": content_hash,
                    "width": img.shape[1],
                    "height": img.shape[0],
                }
                if tile_info:
                    result["bbox"] = tile_info["bbox"]
                    result["tile_x"] = tile_info["tile_x"]
                    result["tile_y"] = tile_info["tile_y"]
                results.append(result)

    return results


def run_inference(
    source_path: Union[str, Path],
    model: Optional[Any] = None,
    model_path: Optional[Union[str, Path]] = None,
    pipeline_type: Literal["detection", "classification"] = "detection",
    threshold: float = 0.3,
    tile_size: Optional[int] = 640,
    progress: bool = True,
    **kwargs,
) -> List[dict]:
    """
    Run inference with detection or classification pipeline.

    Args:
        source_path: Path to folder of images or video file.
        model: Model instance. If None, a default is created from model_path (detection only).
        model_path: Path to checkpoint. Used for detection when model is None.
        pipeline_type: "detection" or "classification".
        threshold: Detection/classification threshold.
        tile_size: Tile size for tiled inference.
        progress: Show tqdm progress bar.
        **kwargs: Passed to run_detection_inference or run_classification_inference.

    Returns:
        List of result dicts (format depends on pipeline_type).
    """
    if pipeline_type == "detection":
        return run_detection_inference(
            source_path=source_path,
            model=model,
            model_path=model_path,
            threshold=threshold,
            tile_size=tile_size,
            progress=progress,
            **kwargs,
        )
    if pipeline_type == "classification":
        if model is None:
            if model_path is None:
                raise ValueError(
                    "Classification pipeline requires either a model object "
                    "or model_path pointing to a DinoV3 checkpoint."
                )
            from maui63_data_archiving.ml.classifier import DinoV3TileClassifier
            model = DinoV3TileClassifier(
                checkpoint_path=model_path,
                threshold=threshold,
            )
        return run_classification_inference(
            source_path=source_path,
            model=model,
            threshold=threshold,
            tile_size=tile_size,
            progress=progress,
            **kwargs,
        )
    raise ValueError(f"Unknown pipeline_type: {pipeline_type}")
