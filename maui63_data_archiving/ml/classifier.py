"""
Inference wrapper for the trained DINOv3 tile classifier.

Loads a Lightning .ckpt or plain .pth state dict and exposes predict() /
predict_tiled(), matching the interface expected by run_classification_inference().

Threshold defaults to 0.3 — lower than the standard 0.5 to bias toward recall
(fewer missed detections at the cost of more false positives).  Tune via the
`threshold` constructor arg or at call time.
"""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from maui63_data_archiving.ml.cosine_sim import _tile_bboxes, _to_pil

DEFAULT_MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"


class DinoV3TileClassifier:
    """
    Inference wrapper for the trained DINOv3 binary tile classifier.

    Loads backbone + MLP head from a Lightning checkpoint (.ckpt) or a plain
    state-dict (.pth).  Exposes predict() for single tiles and predict_tiled()
    for full high-resolution images, both compatible with run_classification_inference().
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        model_name: str = DEFAULT_MODEL,
        threshold: float = 0.3,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            checkpoint_path: Path to .ckpt (Lightning) or .pth state dict.
            model_name: HuggingFace model name — must match what was used during training.
            threshold: Score above which a tile is "positive".  Default 0.3 favours recall.
            device: Inference device.  Defaults to CUDA if available.
        """
        self.threshold = threshold
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._backbone = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self._processor = AutoProcessor.from_pretrained(model_name)

        hidden_dim = self._backbone.config.hidden_size
        self._head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        ).to(self.device).eval()

        self._load_weights(checkpoint_path)

    def _load_weights(self, checkpoint_path: Union[str, Path]) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state = ckpt.get("state_dict", ckpt)

        backbone_state = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
        if backbone_state:
            self._backbone.load_state_dict(backbone_state, strict=False)

        head_state = {k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")}
        if head_state:
            self._head.load_state_dict(head_state)

    @torch.no_grad()
    def _score_batch(self, images: List[Image.Image]) -> np.ndarray:
        inputs = self._processor(images=images, return_tensors="pt").to(self.device)
        out = self._backbone(**inputs)
        feats = out.last_hidden_state[:, 1:, :].mean(dim=1)
        scores = torch.sigmoid(self._head(feats)).squeeze(-1)
        return scores.cpu().numpy()

    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
    ) -> dict:
        """
        Classify a single tile.

        Returns:
            {"label": "positive" | "negative", "score": float}
        """
        thresh = threshold if threshold is not None else self.threshold
        score = float(self._score_batch([_to_pil(image)])[0])
        return {"label": "positive" if score > thresh else "negative", "score": score}

    def predict_tiled(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        tile_size: int,
        threshold: Optional[float] = None,
        batch_size: int = 16,
    ) -> List[dict]:
        """
        Tile a full image and classify every tile.

        Args:
            image: Full high-resolution image.
            tile_size: Edge length of each square tile in pixels.
            threshold: Override instance threshold.
            batch_size: Tiles per forward pass.

        Returns:
            One dict per tile: label, score, bbox (COCO x/y/w/h), tile_x, tile_y.
        """
        thresh = threshold if threshold is not None else self.threshold
        arr = np.array(_to_pil(image))
        h, w = arr.shape[:2]
        bboxes = _tile_bboxes(h, w, tile_size)
        tiles = [arr[y0:y1, x0:x1] for x0, y0, x1, y1, _, _ in bboxes]

        results = []
        for i in range(0, len(tiles), batch_size):
            batch = tiles[i : i + batch_size]
            batch_bboxes = bboxes[i : i + batch_size]
            scores = self._score_batch([Image.fromarray(t) for t in batch])
            for j, (x0, y0, x1, y1, tx, ty) in enumerate(batch_bboxes):
                score = float(scores[j])
                results.append({
                    "label": "positive" if score > thresh else "negative",
                    "score": score,
                    "bbox": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
                    "tile_x": tx,
                    "tile_y": ty,
                })
        return results

    def __call__(self, image, threshold=None):
        return self.predict(image, threshold)
