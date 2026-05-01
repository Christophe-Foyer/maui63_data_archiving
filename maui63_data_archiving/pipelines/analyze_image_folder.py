import os
import json
import logging
import argparse
from typing import List, Optional, Dict, Any
import numpy as np

from sahi.predict import get_sliced_prediction
from sahi.utils.cv import (
    read_image,
    visualize_object_predictions,
    crop_object_predictions,
)
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.slicing import slice_image

# Configuration
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


class GenericModelWrapper(DetectionModel):
    """
    SAHI wrapper for any model instance that has a .predict(img) method.
    The predict method should return:
    - For Detection: List[Dict] with keys "bbox" ([x1, y1, x2, y2]), "score", and "category_id".
    - For Classification: List[Dict] with keys "score" and "category_id" (bbox is assumed to be the tile).
    """

    def __init__(
        self,
        model_instance: Any,
        confidence_threshold: float = 0.5,
        category_mapping: Optional[Dict[int, str]] = None,
        is_classification: bool = False,
        **kwargs,
    ):
        self.model_instance = model_instance
        self.is_classification = is_classification
        self._category_mapping = category_mapping or {0: "object"}
        super().__init__(
            model=model_instance,
            confidence_threshold=confidence_threshold,
            category_mapping=self._category_mapping,
            **kwargs,
        )

    def load_model(self):
        # Already loaded via constructor
        pass

    def set_model(self, model: Any):
        self.model_instance = model
        self.model = model

    def perform_inference(self, image: np.ndarray):
        """
        Runs prediction on the tile image (np.ndarray RGB).
        Stores results in self._original_predictions for SAHI to use.
        """
        # image is (H, W, 3)
        h, w = image.shape[:2]

        # Enforce model prediction format
        raw_predictions = self.model_instance.predict(image)
        print(
            f"DEBUG: perform_inference on {w}x{h} image, found {len(raw_predictions)} raw preds"
        )

        formatted_predictions = []
        for pred in raw_predictions:
            score = pred.get("score", pred.get("confidence", 1.0))
            if score < self.confidence_threshold:
                continue

            category_id = pred.get("category_id", pred.get("class_id", 0))

            if self.is_classification:
                # Use whole tile as bbox [x_min, y_min, x_max, y_max]
                bbox = [0, 0, w, h]
            else:
                bbox = pred.get("bbox")
                if bbox is None:
                    # Fallback to whole tile if bbox missing in detection mode?
                    # Probably shouldn't happen but let's be safe.
                    bbox = [0, 0, w, h]

            formatted_predictions.append(
                {
                    "bbox": bbox,
                    "score": score,
                    "category_id": category_id,
                    "category_name": self._category_mapping.get(category_id, "unknown"),
                }
            )

        self._original_predictions = formatted_predictions

    @property
    def category_names(self):
        return list(self._category_mapping.values())

    def _create_object_prediction_list_from_original_predictions(
        self,
        shift_amount_list: Optional[List[List[int]]] = [[0, 0]],
        full_shape_list: Optional[List[List[int]]] = None,
    ) -> List[ObjectPrediction]:
        """
        Converts the results from self.perform_inference() into SAHI ObjectPrediction list.
        """
        object_prediction_list = []

        # In this basic implementation, we assume original_predictions is already populated for a single image/tile
        # If SAHI batch inference is used, we'd need to handle lists more carefully.
        # Safely handle shifts and shapes (SAHI may pass nested or flat lists)
        shift = [0, 0]
        if shift_amount_list:
            if isinstance(shift_amount_list[0], (list, tuple)):
                shift = shift_amount_list[0]
            else:
                shift = shift_amount_list

        full_shape = None
        if full_shape_list:
            if isinstance(full_shape_list[0], (list, tuple)):
                full_shape = full_shape_list[0]
            else:
                full_shape = full_shape_list

        for pred in self._original_predictions:
            object_prediction = ObjectPrediction(
                bbox=pred["bbox"],
                category_id=pred["category_id"],
                category_name=pred["category_name"],
                score=pred["score"],
                shift_amount=shift,
                full_shape=full_shape,
            )
            object_prediction_list.append(object_prediction)
        return object_prediction_list


def analyze_single_image(
    image_path: str,
    model_instance: Any,
    is_classification: bool = False,
    tile_size: int = 1024,
    overlap_ratio: float = 0.2,
    confidence_threshold: float = 0.5,
    category_mapping: Optional[Dict[int, str]] = None,
    output_dir: Optional[str] = None,
    export_coco: bool = True,
    visualize: bool = True,
    visualize_type: str = "full",  # "full" or "tiles"
) -> Dict[str, Any]:
    """
    Run tiled inference on a single large image.

    Args:
        image_path: Path to the image file.
        model_instance: An object with a .predict(img: np.ndarray) -> List[Dict] method.
        is_classification: If True, the model is a tile classifier (bbox = tile).
        tile_size: Slicing size (default 1024).
        overlap_ratio: Overlap between tiles (default 0.2).
        confidence_threshold: Minimum prediction score.
        category_names: Map {id: name}.
        output_dir: Directory to save results.
        export_coco: Export results to COCO JSON format.
        visualize: Whether to perform visualization.
        visualize_type: "full" - show bboxes on the large image.
                       "tiles" - save the 1024x1024 tiles that had detections.
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 1. Create SAHI model wrapper
    sahi_model = GenericModelWrapper(
        model_instance=model_instance,
        confidence_threshold=confidence_threshold,
        category_mapping=category_mapping,
        is_classification=is_classification,
    )

    # 2. Run sliced inference
    logger.info(
        f"Analyzing {image_path} (Tiling: {tile_size}x{tile_size}, Overlap: {overlap_ratio})"
    )

    # We use get_sliced_prediction for the main logic (merging bboxes, etc.)
    result = get_sliced_prediction(
        image_path,
        sahi_model,
        slice_height=tile_size,
        slice_width=tile_size,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
        verbose=1,
        num_workers=0,  # Single-process for debugging
    )

    results_summary = {
        "num_detections": len(result.object_prediction_list),
        "image_path": image_path,
    }

    # 3. Handle COCO output
    if export_coco and output_dir:
        coco_dict = result.to_coco_annotations()
        coco_path = os.path.join(
            output_dir, f"{os.path.basename(image_path)}_coco.json"
        )
        with open(coco_path, "w") as f:
            json.dump(coco_dict, f, indent=2)
        results_summary["coco_path"] = coco_path
        logger.info(f"COCO annotations saved to {coco_path}")

    # 4. Handle Visualizations
    if visualize and output_dir:
        image = read_image(image_path)

        if visualize_type == "full":
            vis_file_name = f"{os.path.basename(image_path)}_vis_full"
            visualize_object_predictions(
                image=image,
                object_prediction_list=result.object_prediction_list,
                output_dir=output_dir,
                file_name=vis_file_name,
                export_format="jpg",
            )
            results_summary["visualization_full"] = os.path.join(
                output_dir, vis_file_name + ".jpg"
            )

        elif visualize_type == "tiles":
            # Identify which tiles were flagged.
            # For classification, bboxes ARE the tiles.
            # For detection, we might want the tiles themselves or crops around bboxes.
            # The user asked for "tiles that get flagged".

            tiles_dir = os.path.join(output_dir, "flagged_tiles")
            os.makedirs(tiles_dir, exist_ok=True)

            if is_classification:
                # bboxes are exactly the tiles in the original image.
                # crop_object_predictions will save them as individual images.
                crop_object_predictions(
                    image=image,
                    object_prediction_list=result.object_prediction_list,
                    output_dir=tiles_dir,
                    file_name="tile",
                    export_format="jpg",
                )
            else:
                # For detection, if we want the actual 1024x1024 tiles that had ANY detection:
                # We can use the result of get_sliced_prediction and find unique tiles or
                # just crop around the detections (user might prefer this if they are small).
                # To be literal about "tiles that get flagged", we'd need to re-slice or
                # keep track of slices during get_sliced_prediction.

                # Simple approach: Save crops around detections.
                # If they want the full 1024 tile, we can expand the bbox or use is_classification=True logic.
                crop_object_predictions(
                    image=image,
                    object_prediction_list=result.object_prediction_list,
                    output_dir=tiles_dir,
                    file_name="flagged_detection",
                    export_format="jpg",
                )

            results_summary["tiles_dir"] = tiles_dir
            logger.info(f"Flagged items saved to {tiles_dir}")

    return {
        "object_prediction_list": result.object_prediction_list,
        "summary": results_summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tiled inference using SAHI.")
    parser.add_argument("--image", type=str, required=True, help="Path to the image.")
    parser.add_argument(
        "--output", type=str, default="inference_results", help="Output directory."
    )
    parser.add_argument("--tile_size", type=int, default=1024, help="Tile size.")
    parser.add_argument(
        "--type",
        type=str,
        choices=["full", "tiles"],
        default="full",
        help="Visualization type.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["detection", "classification"],
        default="detection",
        help="Model mode.",
    )

    # args = parser.parse_args() # Uncomment for CLI use

    # Example Mock usage:
    class MockDolphinDetector:
        def predict(self, image):
            # Simulate a detection in the center of the tile
            h, w = image.shape[:2]
            return [
                {
                    "bbox": [w // 4, h // 4, 3 * w // 4, 3 * h // 4],
                    "score": 0.95,
                    "category_id": 0,
                }
            ]

    args = parser.parse_args()

    output = analyze_single_image(
        image_path=args.image,
        model_instance=MockDolphinDetector(),
        output_dir=args.output,
        tile_size=args.tile_size,
        visualize_type=args.type,
        is_classification=args.mode == "classification",
    )

    print(output)

    # To run: uv run python -m maui63_data_archiving.pipelines.analyze_image_folder --image sample.jpg
