import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import torchvision
import mlflow
from tqdm import tqdm
import supervision as sv

from rfdetr import RFDETRBase
from maui63_data_archiving.image_source.dataset import FrameDataset
from maui63_data_archiving.utils import split_coco_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RFDETRMLFlowCallback:
    def __init__(
        self,
        model_wrapper,
        experiment_name: str,
        tracking_uri: str,
        data_path: str,
        tile_size=640,
        threshold=0.3,
    ):
        self.model_wrapper = model_wrapper
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.data_path = data_path
        self.tile_size = tile_size
        self.threshold = threshold
        self.dataset = None

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    def on_fit_epoch_end(self, log_stats: dict):
        epoch = log_stats.get("epoch", 0)

        metrics = {}
        for k, v in log_stats.items():
            if isinstance(v, (int, float, np.number)):
                metrics[k.replace("test_coco_eval_bbox", "metrics/mAP")] = float(v)

        if "test_coco_eval_bbox" in log_stats:
            ce = log_stats["test_coco_eval_bbox"]
            metrics["val/mAP"] = float(ce[0])
            metrics["val/mAP_50"] = float(ce[1])

        mlflow.log_metrics(metrics, step=epoch)

        if not os.path.exists(self.data_path):
            return

        if self.dataset is None:
            try:
                self.dataset = FrameDataset(
                    self.data_path, tile_size=self.tile_size, use_cache=True
                )
                self.dataset.cache_all()
            except Exception as e:
                logger.warning("Could not load evaluation dataset: %s", e)
                return

        indices = list(range(len(self.dataset)))
        random.shuffle(indices)

        search_limit = 100
        flagged_tiles = []

        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        logger.info("Epoch %s: Searching for detections in tiled dataset...", epoch)

        for idx in indices[:search_limit]:
            try:
                sample = self.dataset[idx]
                image_np = sample["image"]

                detections = self.model_wrapper.predict(
                    image_np, threshold=self.threshold
                )

                if isinstance(detections, list):
                    detections = detections[0]

                if len(detections.xyxy) > 0:
                    annotated_img = box_annotator.annotate(
                        scene=image_np.copy(), detections=detections
                    )
                    labels = [f"score: {conf:.2f}" for conf in detections.confidence]
                    annotated_img = label_annotator.annotate(
                        scene=annotated_img, detections=detections, labels=labels
                    )

                    img_tensor = (
                        torch.from_numpy(annotated_img).permute(2, 0, 1).float() / 255.0
                    )
                    flagged_tiles.append(img_tensor)

                if len(flagged_tiles) >= 16:
                    break
            except Exception as e:
                logger.warning("Error processing visual tile %s: %s", idx, e)
                continue

        if flagged_tiles:
            logger.info(
                "Epoch %s: Flagged %s tiles with detections. Logging to MLflow.",
                epoch,
                len(flagged_tiles),
            )
            grid = torchvision.utils.make_grid(
                flagged_tiles, nrow=4, padding=4, pad_value=1.0
            )
            grid_np = grid.permute(1, 2, 0).cpu().numpy()
            mlflow.log_image(grid_np, artifact_file=f"detections/epoch_{epoch:03}.png")

    def on_train_batch_start(self, batch_stats):
        pass

    def on_train_end(self):
        logger.info("Training ended.")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent

    maui_dolphins_dir = base_dir / "data" / "maui63" / "202508-dolphins"
    input_json = maui_dolphins_dir / "all.json"
    images_source = maui_dolphins_dir / "all"

    processed_dir = base_dir / "data" / "processed"
    tiled_dir = processed_dir / "maui63_dolphins_tiled"
    tiled_json = tiled_dir / "sliced_annotations_coco.json"

    if not tiled_json.exists():
        logger.info("Producing tiles using SAHI for training (small objects)...")
        from sahi.slicing import slice_coco

        slice_coco(
            coco_annotation_file_path=str(input_json),
            image_dir=str(images_source),
            output_coco_annotation_file_name="sliced_annotations",
            output_dir=str(tiled_dir),
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
        )

    input_json = tiled_json
    images_source = tiled_dir

    split_dir = processed_dir / "maui63_dolphins_split"

    maui_eval_path = base_dir / "data" / "maui63" / "maui63_images"

    if not input_json.exists():
        logger.error("Input annotations not found at %s", input_json)
        return

    split_coco_dataset(str(input_json), str(images_source), str(split_dir))

    logger.info("Initializing RF-DETR-Base model...")
    model = RFDETRBase()

    experiment_name = "maui63_rfdetr_dolphins"
    tracking_uri = "http://localhost:5000"

    mlflow_callback = RFDETRMLFlowCallback(
        model_wrapper=model,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        data_path=str(maui_eval_path) if maui_eval_path.exists() else str(images_source),
        tile_size=640,
        threshold=0.3,
    )

    model.callbacks["on_fit_epoch_end"].append(mlflow_callback.on_fit_epoch_end)
    model.callbacks["on_train_batch_start"].append(mlflow_callback.on_train_batch_start)
    model.callbacks["on_train_end"].append(mlflow_callback.on_train_end)

    logger.info("Starting training with MLflow logging...")

    with mlflow.start_run():
        mlflow.log_param("model_type", "rf-detr-base")
        mlflow.log_param("dataset", "maui63_202508-dolphins")

        try:
            model.train(
                dataset_dir=str(split_dir),
                dataset_file="roboflow",
                epochs=100,
                imgsz=560,
                batch=4,
                grad_accum_steps=4,
                project="maui63_det",
                name="rf-detr-base_dolphins",
                exist_ok=True,
            )
            logger.info("Training completed successfully.")
        except Exception as e:
            logger.error("Training failed: %s", e)
            raise


if __name__ == "__main__":
    main()
