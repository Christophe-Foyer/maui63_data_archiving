"""
Inference wrapper for object detection models (RF-DETR).
"""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from PIL import Image

from rfdetr import RFDETRBase


def _detections_to_dicts(detections, class_names: dict) -> List[dict]:
    """Convert supervision Detections to list of dicts with class_name, bbox, confidence."""
    if detections is None or len(detections.xyxy) == 0:
        return []

    results = []
    for i in range(len(detections.xyxy)):
        x1, y1, x2, y2 = detections.xyxy[i]
        w = float(x2 - x1)
        h = float(y2 - y1)
        class_id = int(detections.class_id[i]) if detections.class_id is not None else 0
        class_name = class_names.get(class_id, f"class_{class_id}")
        confidence = float(detections.confidence[i]) if detections.confidence is not None else 0.0

        results.append({
            "class_name": class_name,
            "class_id": class_id,
            "bbox": {"x": float(x1), "y": float(y1), "w": w, "h": h},
            "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "confidence": confidence,
        })
    return results


class RFDETRDetector:
    """
    Thin inference wrapper for RF-DETR object detection.
    Loads model from checkpoint or uses pretrained weights.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        threshold: float = 0.3,
        optimize_for_inference: bool = True,
    ):
        """
        Args:
            checkpoint_path: Path to trained weights. If None, uses pretrained RF-DETR-Base.
            threshold: Minimum confidence for detections.
            optimize_for_inference: Call optimize_for_inference() for faster inference.
        """
        self.threshold = threshold
        self.model = RFDETRBase()

        if checkpoint_path is not None:
            import torch
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "model" in ckpt:
                self.model.model.model.load_state_dict(ckpt["model"], strict=False)
            else:
                self.model.model.model.load_state_dict(ckpt, strict=False)

        if optimize_for_inference:
            self.model.optimize_for_inference(compile=False, batch_size=1)

        self._class_names = getattr(
            self.model, "class_names", None
        ) or {0: "animal"}

    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
    ) -> List[dict]:
        """
        Run detection on a single image.

        Args:
            image: Image path, numpy array (HWC RGB), or PIL Image.
            threshold: Override instance threshold for this call.

        Returns:
            List of dicts with keys: class_name, class_id, bbox, bbox_xyxy, confidence.
        """
        thresh = threshold if threshold is not None else self.threshold

        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = np.stack([image] * 3, axis=-1)
            image = Image.fromarray(image)

        detections = self.model.predict(image, threshold=thresh)

        if isinstance(detections, list):
            detections = detections[0]

        return _detections_to_dicts(detections, self._class_names)

    @property
    def class_names(self) -> dict:
        """Mapping of class_id to class_name."""
        return self._class_names
