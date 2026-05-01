"""
Cosine similarity classifier: positive/negative classification based on
reference embeddings. Uses DINOv3 by default.
"""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


def _tile_bboxes(
    height: int,
    width: int,
    tile_size: int,
) -> List[tuple[int, int, int, int, int, int]]:
    """
    Compute tile bounding boxes (x0, y0, x1, y1, tile_x, tile_y) for an image.
    Uses same stride logic as FrameDataset.
    """
    tiles_x = max(1, int(np.ceil(width / tile_size)))
    tiles_y = max(1, int(np.ceil(height / tile_size)))
    stride_x = (width - tile_size) / max(tiles_x - 1, 1)
    stride_y = (height - tile_size) / max(tiles_y - 1, 1)

    bboxes = []
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            x0 = int(tx * stride_x)
            y0 = int(ty * stride_y)
            x1 = min(x0 + tile_size, width)
            y1 = min(y0 + tile_size, height)
            x0, y0 = max(0, x0), max(0, y0)
            bboxes.append((x0, y0, x1, y1, tx, ty))
    return bboxes


def _to_pil(image) -> Image.Image:
    """Convert image to PIL Image."""
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        return Image.fromarray(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def _compute_embeddings(
    model,
    processor,
    images: List[Image.Image],
    device: torch.device,
) -> torch.Tensor:
    """Compute normalized DINOv3 embeddings for a list of PIL images."""
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    embeds = (
        outputs.pooler_output
        if hasattr(outputs, "pooler_output")
        else outputs.last_hidden_state[:, 1:, :].mean(dim=1)
    )
    embeds = embeds / (embeds.norm(dim=-1, keepdim=True) + 1e-6)
    return embeds


class CosineSimilarityClassifier:
    """
    Binary classifier based on cosine similarity to positive and negative references.
    Score = MaxSimilarity(query, positive_refs) - MaxSimilarity(query, negative_refs).
    Returns "positive" if score > threshold, else "negative".
    """

    def __init__(
        self,
        positive_refs: Optional[List[Union[str, Path, np.ndarray, Image.Image]]] = None,
        negative_refs: Optional[List[Union[str, Path, np.ndarray, Image.Image]]] = None,
        model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        threshold: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            positive_refs: List of positive reference images (paths or arrays).
            negative_refs: List of negative reference images (paths or arrays).
            model_name: DINOv3 model for embeddings.
            threshold: Score threshold. positive if score > threshold.
            device: Device for inference.
        """
        self.model_name = model_name
        self.threshold = threshold
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)

        self._pos_embeds: Optional[torch.Tensor] = None
        self._neg_embeds: Optional[torch.Tensor] = None

        if positive_refs:
            self.set_positive_refs(positive_refs)
        if negative_refs:
            self.set_negative_refs(negative_refs)

    def set_positive_refs(
        self,
        refs: List[Union[str, Path, np.ndarray, Image.Image]],
    ) -> None:
        """Set positive reference images and compute embeddings."""
        images = [_to_pil(r) for r in refs]
        self._pos_embeds = _compute_embeddings(
            self.model, self.processor, images, self.device
        )

    def set_negative_refs(
        self,
        refs: List[Union[str, Path, np.ndarray, Image.Image]],
    ) -> None:
        """Set negative reference images and compute embeddings."""
        images = [_to_pil(r) for r in refs]
        self._neg_embeds = _compute_embeddings(
            self.model, self.processor, images, self.device
        )

    def _score(self, query_embed: torch.Tensor) -> float:
        """Compute score: max_sim_pos - max_sim_neg."""
        if self._pos_embeds is None:
            raise ValueError("Positive references not set. Call set_positive_refs().")

        pos_sims = query_embed.matmul(self._pos_embeds.T)
        max_pos = pos_sims.max().item()

        if self._neg_embeds is not None:
            neg_sims = query_embed.matmul(self._neg_embeds.T)
            max_neg = neg_sims.max().item()
            return max_pos - max_neg
        return max_pos

    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
    ) -> dict:
        """
        Classify a single image.

        Args:
            image: Image path, numpy array (HWC RGB), or PIL Image.
            threshold: Override instance threshold for this call.

        Returns:
            {"label": "positive" | "negative", "score": float}
        """
        thresh = threshold if threshold is not None else self.threshold
        pil_img = _to_pil(image)
        embed = _compute_embeddings(
            self.model, self.processor, [pil_img], self.device
        ).squeeze(0)
        score = self._score(embed)
        label = "positive" if score > thresh else "negative"
        return {"label": label, "score": float(score)}

    def predict_tiled(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        tile_size: int,
        threshold: Optional[float] = None,
        batch_size: int = 32,
    ) -> List[dict]:
        """
        Tile an image, classify each tile, and return per-tile results with bbox.

        Args:
            image: Full image (path, numpy HWC RGB, or PIL).
            tile_size: Size of each tile (width and height).
            threshold: Override instance threshold for this call.
            batch_size: Number of tiles to process in one embedding batch.

        Returns:
            List of dicts, one per tile:
            - label: "positive" | "negative"
            - score: float
            - bbox: {"x": x0, "y": y0, "w": width, "h": height} (COCO-style)
            - tile_x, tile_y: tile indices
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
            pil_batch = [Image.fromarray(t) for t in batch]
            embeds = _compute_embeddings(
                self.model, self.processor, pil_batch, self.device
            )
            for j, (x0, y0, x1, y1, tx, ty) in enumerate(batch_bboxes):
                score = self._score(embeds[j])
                label = "positive" if score > thresh else "negative"
                results.append({
                    "label": label,
                    "score": float(score),
                    "bbox": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
                    "tile_x": tx,
                    "tile_y": ty,
                })
        return results

    def __call__(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
    ) -> dict:
        """Alias for predict()."""
        return self.predict(image, threshold)


# %%

if __name__ == "__main__":
    import os
    from maui63_data_archiving.pipelines.prelabel import run_classification_inference

    _script_dir = os.path.dirname(os.path.abspath(__file__))

    # Classification with cosine similarity
    ref_dir = os.path.abspath(os.path.join(_script_dir, "../../data/references"))
    classifier = CosineSimilarityClassifier(
        positive_refs=[
            os.path.join(ref_dir, "positive", f)
            for f in os.listdir(os.path.join(ref_dir, "positive"))
        ],
        negative_refs=[
            os.path.join(ref_dir, "negative", f)
            for f in os.listdir(os.path.join(ref_dir, "negative"))
        ],
        threshold=0.0,
    )
    results = run_classification_inference(
        os.path.abspath(os.path.join(_script_dir, "../../data/inbox/")),
        tile_size=1024,
        model=classifier,
    )

# %%
