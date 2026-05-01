"""
Split a single COCO dataset into train, valid, and test sets.
Ensures categories have 'supercategory' for RF-DETR compatibility.
"""

import json
import logging
import os
import random
import shutil
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger(__name__)


def split_coco_dataset(
    input_json: str,
    images_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """
    Splits a single COCO dataset into train, valid, and test sets.
    Ensures categories have 'supercategory' for RF-DETR compatibility.
    """
    output_dir = Path(output_dir)
    if (output_dir / "train" / "_annotations.coco.json").exists():
        logger.info("Dataset already split in %s. Skipping split.", output_dir)
        return

    logger.info("Splitting dataset %s...", input_json)
    with open(input_json) as f:
        data = json.load(f)

    images = data["images"]
    img_id_to_anns = {img["id"]: [] for img in images}
    for ann in data["annotations"]:
        if "area" not in ann:
            ann["area"] = ann["bbox"][2] * ann["bbox"][3]
        if "iscrowd" not in ann:
            ann["iscrowd"] = 0
        if "segmentation" not in ann:
            ann["segmentation"] = []

        img_id_to_anns[ann["image_id"]].append(ann)

    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)

    splits = {
        "train": images[:train_n],
        "valid": images[train_n : train_n + val_n],
        "test": images[train_n + val_n :],
    }

    categories = data["categories"]
    for cat in categories:
        if "supercategory" not in cat or cat["supercategory"] == "none":
            cat["supercategory"] = "animal"

    for split_name, split_images in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        split_anns = []
        for img in tqdm(split_images, desc=f"Processing {split_name}"):
            split_anns.extend(img_id_to_anns[img["id"]])

            src = Path(images_dir) / img["file_name"]
            dst = split_dir / img["file_name"]

            if src.exists():
                if not dst.exists():
                    try:
                        os.symlink(os.path.abspath(src), dst)
                    except OSError:
                        shutil.copy2(src, dst)
            else:
                logger.warning("Image not found: %s", src)

        split_data = {
            "images": split_images,
            "annotations": split_anns,
            "categories": categories,
        }

        with open(split_dir / "_annotations.coco.json", "w") as f:
            json.dump(split_data, f)

    logger.info("Dataset split completed. Output in %s", output_dir)
