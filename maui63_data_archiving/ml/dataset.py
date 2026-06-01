# %%

from pycocotools.coco import COCO
import os
import numpy as np
import torch
import time
from functools import wraps
from pycocotools import mask as coco_mask
import json
from pathlib import Path
import cv2
import heapq


def timer(threshold=0.1):
    """Only log if function takes longer than threshold seconds"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start

            if elapsed > threshold:
                if args and hasattr(args[0].__class__, "__name__"):
                    class_name = args[0].__class__.__name__
                    print(f"SLOW: {class_name}.{func.__name__} took {elapsed:.3f}s")
                else:
                    print(f"SLOW: {func.__name__} took {elapsed:.3f}s")

            return result

        return wrapper

    return decorator


# @timer(threshold=0.5)
# def ann_to_mask(segmentation, h, w):
#     mask = np.zeros((h, w), dtype=np.uint8)

#     # COCO segmentation is a list of polygons [[x1, y1, x2, y2...], ...]
#     # Your data seems to have it wrapped in a numpy array, handling both:
#     if isinstance(segmentation, np.ndarray):
#         segmentation = segmentation.tolist()

#     for poly in segmentation:
#         # Reshape to (N, 2)
#         poly_coords = np.array(poly).reshape(-1, 2)

#         # Get pixel coordinates inside the polygon
#         rr, cc = skimage.draw.polygon(
#             poly_coords[:, 1], poly_coords[:, 0], shape=(h, w)
#         )
#         mask[rr, cc] = 1

#     return mask


@timer(threshold=3)
def ann_to_mask(segmentation, h, w):
    # pycocotools has optimized C code for this
    rle = coco_mask.frPyObjects(segmentation, h, w)
    mask = coco_mask.decode(rle)

    # If multiple polygons, merge them
    if len(mask.shape) == 3:
        mask = mask.max(axis=2)

    return mask.astype(np.uint8)


# %%


import albumentations as A


class CocoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dir,
        annotations_file="_annotations.coco.json",
        transforms=None,
        cache_masks=True,
        include_masks=True,
        max_cache_size=0.25,  # So we don't fill up memory too much, store slowest masks (0-1 for percentage)
    ):
        self.dataset_dir = dataset_dir
        self.coco = COCO(os.path.join(dataset_dir, annotations_file))
        self.ids = list(self.coco.imgs.keys())
        self.transforms = transforms

        self.cache_masks = cache_masks
        self.include_masks = include_masks

        # Convert float to int based on dataset size
        if max_cache_size <= 1:
            self.max_cache_size = int(max_cache_size * len(self.ids))
        else:
            self.max_cache_size = max_cache_size

        self._mask_cache = {} if cache_masks else None
        # Min-heap to track the fastest items currently in our "Top Slowest" cache
        # Stores (creation_time, idx)
        self._mask_priority_heap = [] if cache_masks else None

    def __len__(self):
        return len(self.ids)

    @timer(threshold=10)
    def __getitem__(self, idx):
        # Image info
        image_id = self.ids[idx]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.dataset_dir, image_info["file_name"])

        # OpenCV is typically faster than PIL for decoding and NumPy conversion
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get annotations once
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(ann_ids)

        # Get or create mask
        h, w = image.shape[:2]
        instance_mask = None
        if self.include_masks:
            if self.cache_masks:
                if idx in self._mask_cache:
                    instance_mask = self._mask_cache[idx]
                else:
                    # Time the mask creation
                    start = time.perf_counter()
                    instance_mask = self._create_mask_optimized(annotations, h, w)
                    elapsed = time.perf_counter() - start

                    # Add to cache using a Min-Heap to maintain the "Slowest K" items
                    # Overhead: O(log N) to insert/evict instead of O(N)
                    if len(self._mask_cache) < self.max_cache_size:
                        self._mask_cache[idx] = instance_mask
                        heapq.heappush(self._mask_priority_heap, (elapsed, idx))
                    else:
                        # Peek at the fastest mask currently in our cache
                        fastest_in_cache_time, fastest_idx = self._mask_priority_heap[0]

                        if elapsed > fastest_in_cache_time:
                            # The new mask is slower than our fastest cached mask, swap them
                            heapq.heapreplace(self._mask_priority_heap, (elapsed, idx))
                            del self._mask_cache[fastest_idx]
                            self._mask_cache[idx] = instance_mask
                        # else: new mask is faster than everything in cache, don't store it
            else:
                instance_mask = self._create_mask_optimized(annotations, h, w)
        else:
            # Return a dummy mask if masks are not requested
            instance_mask = np.zeros((h, w), dtype=np.int32)

        result = {"image": image, "id": image_info["id"]}
        if self.include_masks:
            result["masks"] = instance_mask
        else:
            result["masks"] = (
                instance_mask  # Still include it as zero for compatibility
            )

        # Add basic detection info (will be overwritten by transforms if they exist)
        result["bboxes"] = [ann["bbox"] for ann in annotations]
        result["category_ids"] = [ann["category_id"] for ann in annotations]

        if self.transforms is not None:
            result = self._apply_transforms(result, annotations)

        return result

    def _create_mask_optimized(self, annotations, h, w):
        """Batch processed mask creation using pycocotools C-optimizations."""
        instance_mask = np.zeros((h, w), dtype=np.int32)
        if not annotations:
            return instance_mask

        # Filter out annotations without segmentation or with unsupported formats
        # pycocotools.mask.frPyObjects expects a list of polygons (list of float lists)
        valid_segmentations = []
        valid_anns = []
        for ann in annotations:
            if "segmentation" in ann and ann["segmentation"]:
                seg = ann["segmentation"]
                # Standard COCO polygon is a list of lists of floats
                if isinstance(seg, list):
                    valid_segmentations.append(seg)
                    valid_anns.append(ann)
                # If it's a dict, it might be RLE (pycocotools handles this differently)
                # But here we focus on fixing the polygon crash

        if not valid_segmentations:
            return instance_mask

        # pycocotools can batch process segmentations
        try:
            rles = coco_mask.frPyObjects(valid_segmentations, h, w)
            masks = coco_mask.decode(rles)  # Returns (h, w, n)
        except Exception as e:
            print(f"Warning: pycocotools failed for some segmentations: {e}")
            return instance_mask

        if len(masks.shape) == 3:
            for i, ann in enumerate(valid_anns):
                m = masks[:, :, i]
                instance_mask[m > 0] = ann["id"]
        else:
            # Single annotation case
            instance_mask[masks > 0] = valid_anns[0]["id"]

        return instance_mask

    def _create_mask(self, image_id, h, w):
        # Kept for backward compatibility but deprecated
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(ann_ids)
        return self._create_mask_optimized(annotations, h, w)

    def _apply_transforms(self, result, annotations):
        image = result["image"]
        instance_mask = result["masks"]

        # Prepare input for albumentations
        transform_inputs = {"image": image, "mask": instance_mask}

        # Introspect transforms to handle bboxes automatically
        bbox_params = None
        if (
            hasattr(self.transforms, "processors")
            and "bboxes" in self.transforms.processors
        ):
            bbox_params = self.transforms.processors["bboxes"].params

            bboxes_list = [ann["bbox"] for ann in annotations]
            category_ids = [ann["category_id"] for ann in annotations]

            if bbox_params.label_fields:
                for field in bbox_params.label_fields:
                    transform_inputs[field] = category_ids
                transform_inputs["bboxes"] = bboxes_list
            else:
                # Append label to bbox if no label_fields
                bboxes_with_labels = []
                for bbox, label in zip(bboxes_list, category_ids):
                    bboxes_with_labels.append(list(bbox) + [label])
                transform_inputs["bboxes"] = bboxes_with_labels

        # Apply transforms
        transformed = self.transforms(**transform_inputs)

        # Update result
        result["image"] = transformed["image"]
        result["masks"] = transformed["mask"]

        if "bboxes" in transformed:
            result["bboxes"] = transformed["bboxes"]

        # Retrieve label fields if present
        if bbox_params and bbox_params.label_fields:
            for field in bbox_params.label_fields:
                if field in transformed:
                    result[field] = transformed[field]

        return result


# class TiledCocoDataset(torch.utils.data.Dataset):
#     """
#     Tiles full images from a COCO dataset at load time.

#     Unlike CocoDataset (which assumes images are already tile-sized), this class
#     slices each source image into a grid of fixed-size tiles and assigns a binary
#     label per tile based on annotation overlap.  Tile coordinates are preserved in
#     each sample so results can be localized back to the source image.

#     Designed as a drop-in for CocoDataset in visualization and training pipelines
#     when the raw data consists of large aerial/drone frames rather than pre-tiled
#     images.

#     Args:
#         dataset_dir: Directory containing images and _annotations.coco.json.
#         tile_size: Edge length (px) of each square tile.
#         overlap_ratio: Fractional overlap between adjacent tiles (0 = no overlap).
#         annotations_file: COCO annotation filename.
#         transforms: Albumentations transform applied to each tile.
#         min_annotation_overlap: Fraction of an annotation's area that must fall
#             inside a tile for the tile to be labelled positive.  Avoids labelling
#             tiles that barely clip a bbox.
#     """

#     def __init__(
#         self,
#         dataset_dir: str,
#         tile_size: int = 640,
#         overlap_ratio: float = 0.1,
#         annotations_file: str = "_annotations.coco.json",
#         transforms=None,
#         min_annotation_overlap: float = 0.1,
#     ):
#         self.dataset_dir = dataset_dir
#         self.tile_size = tile_size
#         self.overlap_ratio = overlap_ratio
#         self.transforms = transforms
#         self.min_overlap = min_annotation_overlap

#         self.coco = COCO(os.path.join(dataset_dir, annotations_file))
#         self._img_ids = list(self.coco.imgs.keys())

#         # Pre-compute tile list: (img_id, x0, y0, x1, y1, tx, ty)
#         self._tiles: list = []
#         self._labels: list = []
#         self._build_index()

#     def _build_index(self):
#         for img_id in self._img_ids:
#             info = self.coco.loadImgs(img_id)[0]
#             W, H = info["width"], info["height"]
#             anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))
#             # Filter degenerate annotations (zero-area) before any area calculations
#             anns = [a for a in anns if a.get("bbox") and a["bbox"][2] > 0 and a["bbox"][3] > 0]

#             for tile_box in self._tile_bboxes(W, H):
#                 x0, y0, x1, y1, tx, ty = tile_box
#                 label = 1.0 if self._tile_has_annotation(x0, y0, x1, y1, anns) else 0.0
#                 self._tiles.append((img_id, x0, y0, x1, y1, tx, ty))
#                 self._labels.append(label)

#     def _tile_bboxes(self, W: int, H: int):
#         stride = max(1, int(self.tile_size * (1 - self.overlap_ratio)))
#         results = []
#         ty = 0
#         y = 0
#         while True:
#             tx = 0
#             x = 0
#             while True:
#                 x0, y0 = x, y
#                 x1, y1 = min(x + self.tile_size, W), min(y + self.tile_size, H)
#                 results.append((x0, y0, x1, y1, tx, ty))
#                 if x1 == W:
#                     break
#                 x = min(x + stride, W - self.tile_size)
#                 tx += 1
#             if y1 == H:
#                 break
#             y = min(y + stride, H - self.tile_size)
#             ty += 1
#         return results

#     def _tile_has_annotation(self, x0: int, y0: int, x1: int, y1: int, anns: list) -> bool:
#         tw, th = x1 - x0, y1 - y0
#         for ann in anns:
#             ax, ay, aw, ah = ann["bbox"]
#             ix0 = max(x0, ax)
#             iy0 = max(y0, ay)
#             ix1 = min(x1, ax + aw)
#             iy1 = min(y1, ay + ah)
#             if ix1 > ix0 and iy1 > iy0:
#                 intersection = (ix1 - ix0) * (iy1 - iy0)
#                 ann_area = aw * ah
#                 if intersection / ann_area >= self.min_overlap:
#                     return True
#         return False

#     def __len__(self) -> int:
#         return len(self._tiles)

#     def __getitem__(self, idx: int) -> dict:
#         img_id, x0, y0, x1, y1, tx, ty = self._tiles[idx]
#         info = self.coco.loadImgs(img_id)[0]
#         img_path = os.path.join(self.dataset_dir, info["file_name"])

#         img = cv2.imread(img_path)
#         if img is None:
#             raise FileNotFoundError(f"Cannot load: {img_path}")
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#         tile = img[y0:y1, x0:x1]

#         # Pad edge tiles to full tile_size so batch shapes are consistent
#         pad_h = self.tile_size - tile.shape[0]
#         pad_w = self.tile_size - tile.shape[1]
#         if pad_h > 0 or pad_w > 0:
#             tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

#         if self.transforms is not None:
#             tile = self.transforms(image=tile)["image"]

#         return {
#             "image": tile,
#             "image_id": img_id,
#             "source_file": info["file_name"],
#             "bbox": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
#             "tile_x": tx,
#             "tile_y": ty,
#             "source_width": info["width"],
#             "source_height": info["height"],
#             "bboxes": [],
#         }

#     @property
#     def ids(self):
#         return list(range(len(self._tiles)))

#     @property
#     def labels(self) -> list:
#         return self._labels


# %%


def find_split(dataset_root, split: str):
    """
    Locate the image directory and annotation file for a given split.

    Supports two on-disk layouts:

    Layout A — Roboflow/pre-tiled (annotations inside split dir):
        {root}/{split}/_annotations.coco.json
        {root}/{split}/<images>

    Layout B — Raw aerial frames (annotations at dataset root):
        {root}/{split}.json
        {root}/{split}/<images>

    Returns (image_dir: str, annotations_file: str) or None if no data found.
    The annotations_file is relative to image_dir, so it can be passed directly
    to CocoDataset or TiledCocoDataset.
    """
    root = Path(dataset_root)
    split_dir = root / split

    if (split_dir / "_annotations.coco.json").exists():
        return str(split_dir), "_annotations.coco.json"

    if (root / f"{split}.json").exists() and split_dir.is_dir():
        # "../{split}.json" resolves correctly via os.path.join(split_dir, ...)
        return str(split_dir), f"../{split}.json"

    return None


def detect_nonstandard_splits(dataset_root):
    """
    Return split names present in dataset_root that are not train/valid/test.

    Checks both Layout A ({split}/_annotations.coco.json) and
    Layout B ({split}.json + {split}/ directory).
    """
    standard = {"train", "valid", "test"}
    root = Path(dataset_root)
    found = set()
    for d in root.iterdir():
        if d.is_dir() and d.name not in standard:
            if (d / "_annotations.coco.json").exists():
                found.add(d.name)
    for j in root.glob("*.json"):
        name = j.stem
        if name not in standard and (root / name).is_dir():
            found.add(name)
    return sorted(found)


def split_dataset(
    dataset_root,
    source_split: str,
    ratios: tuple = (0.8, 0.1, 0.1),
    seed: int = 42,
    target_splits: tuple = ("train", "valid", "test"),
):
    """
    Randomly split a COCO dataset into train/valid/test and write the results to disk.

    Writes {root}/{split}/_annotations.coco.json for each target split.
    Image file_names in each JSON are relative paths back to the source image
    directory (e.g. ../all/img.jpg), so CocoDataset can resolve them without
    copying or symlinking any files.

    The split is stratified: positive images (with annotations) are distributed
    proportionally across splits so each split has a representative class balance.

    Args:
        dataset_root: Path to the dataset root directory.
        source_split: Name of the existing split to divide (e.g. "all").
        ratios: Fractional sizes for each target split (must sum to 1).
        seed: Random seed for reproducibility.
        target_splits: Names of the output splits.

    Returns:
        dict mapping split name → number of images written.
    """
    import random
    from collections import defaultdict

    root = Path(dataset_root)
    result = find_split(root, source_split)
    if result is None:
        raise ValueError(f"Source split '{source_split}' not found in {root}")

    image_dir, annotations_file = result
    ann_path = (Path(image_dir) / annotations_file).resolve()
    data = json.loads(ann_path.read_text())

    images = data["images"]
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    annotated_ids = {ann["image_id"] for ann in annotations}
    pos_imgs = [img for img in images if img["id"] in annotated_ids]
    neg_imgs = [img for img in images if img["id"] not in annotated_ids]

    rng = random.Random(seed)
    rng.shuffle(pos_imgs)
    rng.shuffle(neg_imgs)

    ann_by_image: dict = defaultdict(list)
    for ann in annotations:
        ann_by_image[ann["image_id"]].append(ann)

    # Relative path from any target split subdir (e.g. {root}/train/) to
    # the source image directory (e.g. {root}/all/), used in file_name fields.
    source_image_dir = Path(image_dir).resolve()

    counts: dict = {}
    for split_name, ratio in zip(target_splits, ratios):
        split_dir = root / split_name
        split_dir.mkdir(exist_ok=True)

        rel_prefix = os.path.relpath(source_image_dir, split_dir.resolve())

        # Take proportional slices of positives and negatives separately
        n_pos = round(len(pos_imgs) * ratio)
        n_neg = round(len(neg_imgs) * ratio)

        split_images = pos_imgs[:n_pos] + neg_imgs[:n_neg]
        # Pre-compute per-split sizes from original totals so rounding errors
    # don't compound across iterations.
    total_pos, total_neg = len(pos_imgs), len(neg_imgs)
    pos_sizes, neg_sizes = [], []
    for i, ratio in enumerate(ratios):
        if i < len(ratios) - 1:
            pos_sizes.append(round(total_pos * ratio))
            neg_sizes.append(round(total_neg * ratio))
        else:
            pos_sizes.append(total_pos - sum(pos_sizes))
            neg_sizes.append(total_neg - sum(neg_sizes))

    pos_cursor, neg_cursor = 0, 0
    for split_name, n_pos, n_neg, split_dir_path in zip(
        target_splits, pos_sizes, neg_sizes,
        [root / s for s in target_splits]
    ):
        split_dir_path.mkdir(exist_ok=True)
        rel_prefix = os.path.relpath(source_image_dir, split_dir_path.resolve())

        split_images = (
            pos_imgs[pos_cursor : pos_cursor + n_pos]
            + neg_imgs[neg_cursor : neg_cursor + n_neg]
        )
        pos_cursor += n_pos
        neg_cursor += n_neg

        split_anns = []
        for img in split_images:
            split_anns.extend(ann_by_image[img["id"]])

        adjusted_images = []
        for img in split_images:
            img = img.copy()
            img["file_name"] = str(Path(rel_prefix) / img["file_name"])
            adjusted_images.append(img)

        out_path = split_dir_path / "_annotations.coco.json"
        out_path.write_text(
            json.dumps({"images": adjusted_images, "annotations": split_anns,
                        "categories": categories})
        )
        counts[split_name] = len(adjusted_images)
        print(f"  {split_name}: {len(adjusted_images)} images, "
              f"{len(split_anns)} annotations → {out_path}")

    return counts


def tile_coco_with_sahi(
    ann_path,
    image_dir: str,
    output_dir: str,
    tile_size: int = 640,
    overlap_ratio: float = 0.1,
    min_visibility: float = 0.1,
) -> str:
    """
    Tile a COCO dataset using SAHI slice_coco and write results to output_dir.

    Filters zero-area annotations before slicing to avoid the ZeroDivisionError
    in sahi/slicing.py:138 (area / coco_annotation.area when area==0).

    Args:
        ann_path: Path to the COCO JSON (absolute, or resolved before calling).
        image_dir: Directory containing the source images referenced by ann_path.
        output_dir: Destination for tiled images + _annotations.coco.json.
        tile_size: Tile edge length in pixels.
        overlap_ratio: Fractional tile overlap (applied to both axes).
        min_visibility: Min fraction of an annotation's area that must fall
            inside a tile for the annotation to be kept.

    Returns:
        output_dir (str) — ready to pass to CocoDataset.
    """
    import tempfile

    from sahi.slicing import slice_coco

    ann_path = Path(ann_path).resolve()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    data = json.loads(ann_path.read_text())
    n_before = len(data.get("annotations", []))
    data["annotations"] = [
        a
        for a in data.get("annotations", [])
        if a.get("bbox") and a["bbox"][2] > 0 and a["bbox"][3] > 0
    ]
    if n_before != len(data["annotations"]):
        print(f"  Filtered {n_before - len(data['annotations'])} zero-area annotations")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=output_dir
    ) as f:
        json.dump(data, f)
        filtered_ann = Path(f.name)

    try:
        # SAHI appends "_coco.json" to whatever name is given, so pass a plain stem.
        # Capture the return value to get the actual save path, then rename to the
        # standard _annotations.coco.json that CocoDataset expects.
        _, save_path = slice_coco(
            coco_annotation_file_path=str(filtered_ann),
            image_dir=image_dir,
            output_coco_annotation_file_name="annotations",
            output_dir=output_dir,
            slice_height=tile_size,
            slice_width=tile_size,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
            min_area_ratio=min_visibility,
            ignore_negative_samples=False,
            verbose=False,
        )
        # save_path → output_dir/annotations_coco.json; rename to standard name
        Path(save_path).rename(Path(output_dir) / "_annotations.coco.json")
    finally:
        filtered_ann.unlink(missing_ok=True)

    return output_dir


def merge_coco_datasets(dataset_dirs, output_dir):
    """
    Merges multiple COCO datasets into one.
    Assumes each directory has a 'train', 'valid', and 'test' subdirectory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "valid", "test"]:
        split_out_dir = output_dir / split
        split_out_dir.mkdir(exist_ok=True)
        images_out_dir = split_out_dir

        merged_images = []
        merged_annotations = []
        merged_categories = []
        cat_name_to_new_id = {}

        image_id_offset = 0
        ann_id_offset = 0

        for ds_dir in dataset_dirs:
            ds_dir = Path(ds_dir)
            split_dir = ds_dir / split
            ann_file = split_dir / "_annotations.coco.json"

            if not ann_file.exists():
                continue

            with open(ann_file, "r") as f:
                coco_data = json.load(f)

            # 1. Normalize Categories
            current_ds_cat_id_to_new_id = {}
            for cat in coco_data.get("categories", []):
                name = cat["name"]
                if name not in cat_name_to_new_id:
                    # Create new category in merged list
                    new_id = len(merged_categories) + 1  # COCO usually uses 1-based IDs
                    cat_name_to_new_id[name] = new_id
                    new_cat = cat.copy()
                    new_cat["id"] = new_id
                    merged_categories.append(new_cat)

                current_ds_cat_id_to_new_id[cat["id"]] = cat_name_to_new_id[name]

            # 2. Images
            img_id_map = {}
            for img in coco_data.get("images", []):
                old_id = img["id"]
                new_id = old_id + image_id_offset
                img_id_map[old_id] = new_id

                # Copy or symlink image
                src_path = split_dir / img["file_name"]
                dst_name = f"{ds_dir.name}_{img['file_name']}"
                dst_path = images_out_dir / dst_name

                if src_path.exists():
                    # Use unique name to avoid collisions
                    img["file_name"] = dst_name
                    img["id"] = new_id
                    if not dst_path.exists():
                        os.symlink(os.path.abspath(src_path), dst_path)
                    merged_images.append(img)

            # 3. Annotations
            for ann in coco_data.get("annotations", []):
                ann["id"] = ann["id"] + ann_id_offset
                ann["image_id"] = img_id_map.get(ann["image_id"])
                # Update category_id using the map
                ann["category_id"] = current_ds_cat_id_to_new_id.get(
                    ann["category_id"], ann["category_id"]
                )
                if ann["image_id"] is not None:
                    merged_annotations.append(ann)

            # Increment offsets (using max ids to be safe)
            if coco_data.get("images"):
                image_id_offset = max([img["id"] for img in merged_images]) + 1
            if coco_data.get("annotations"):
                ann_id_offset = max([ann["id"] for ann in merged_annotations]) + 1

        if merged_images:
            merged_coco = {
                "images": merged_images,
                "annotations": merged_annotations,
                "categories": merged_categories,
            }
            with open(split_out_dir / "_annotations.coco.json", "w") as f:
                json.dump(merged_coco, f)
            print(
                f"Split '{split}': Merged {len(merged_images)} images and {len(merged_annotations)} annotations."
            )


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    _script_dir = os.path.dirname(os.path.abspath(__file__))
    external_dir = os.path.join(_script_dir, "../../data/external")

    # Define transforms
    transforms = A.Compose(
        [
            A.Resize(800, 800),
            A.RandomRotate90(p=0.5),
            # CenterCrop to test coordinate clipping/transformation
            A.CenterCrop(600, 600),
        ],
        bbox_params=A.BboxParams(format="coco", label_fields=["category_ids"]),
    )

    datasets = []

    # Iterate over directories in data/external
    if os.path.exists(external_dir):
        for dataset_name in os.listdir(external_dir):
            train_dir = os.path.join(external_dir, dataset_name, "train")
            # Check if train dir and annotations exist
            if os.path.isdir(train_dir) and os.path.exists(
                os.path.join(train_dir, "_annotations.coco.json")
            ):
                print(f"Loading dataset: {dataset_name}")
                try:
                    ds = CocoDataset(train_dir, transforms=transforms)
                    if len(ds) > 0:
                        datasets.append(ds)
                except Exception as e:
                    print(f"Failed to load {dataset_name}: {e}")

    if not datasets:
        print("No valid datasets found in data/external")
    else:
        concat_dataset = torch.utils.data.ConcatDataset(datasets)
        print(f"Total samples: {len(concat_dataset)}")

        # Plot a few examples
        num_examples = 5
        indices = np.linspace(0, len(concat_dataset) - 1, num_examples, dtype=int)

        for idx in indices:
            sample = concat_dataset[idx]
            image = sample["image"]
            masks = sample["masks"]

            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            ax.imshow(image)

            # Plot contours for masks
            if np.max(masks) > 0:
                ax.contour(masks > 0, levels=[0.5], colors="red", linewidths=2)

            # Plot bboxes if present
            if "bboxes" in sample:
                for bbox in sample["bboxes"]:
                    # bbox is [x, y, w, h] for COCO
                    x, y, w, h = bbox
                    # Very thin / dotted / semitransparent bbox
                    rect = patches.Rectangle(
                        (x, y),
                        w,
                        h,
                        linewidth=0.5,
                        edgecolor="white",
                        facecolor="none",
                        linestyle="--",
                        alpha=0.7,
                    )
                    ax.add_patch(rect)

            ax.set_title(f"Sample {idx} (Image ID: {sample['id']})")
            ax.axis("off")
            plt.show()

# %%
