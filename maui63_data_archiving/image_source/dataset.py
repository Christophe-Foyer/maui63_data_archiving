import tempfile
import hashlib
from pathlib import Path
from typing import Optional, Union

import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from maui63_data_archiving.image_source.folder import FolderSource
from maui63_data_archiving.image_source.video import VideoSource


# TODO: There's no reason why this can only handle video sources, could also handle folder sources


# TODO: Integrate a labeling pipeline where we can include masks
# Should also default to an empty mask so we don't have to label most images, just those with "anomalies"
class FrameDataset(Dataset):
    def __init__(
        self,
        data_path: Union[str, Path],
        tile_size: int = None,
        transform=None,
        labels=None,
        use_cache: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        source = Path(data_path)
        if source.is_dir():
            self.source = FolderSource(source, pattern="*")
        elif source.is_file():
            # TODO: Preloading/caching frames would probably help a lot on the video data
            self.source = VideoSource(source)
        else:
            raise FileNotFoundError(source)

        self.framecount = len(self.source)
        self.transform = transform

        self.labels = labels

        # Assumes the image shape doesn't change in the source (could be an issue with folders?)
        # TODO: Move this to a subfunction so we can call it on each getitem (probably with caching)
        im = self.source.get_image(0)
        self.img_h, self.img_w = im.shape[:2]

        self.tile_size = tile_size
        if tile_size:
            self.tiles_x = int(np.ceil(self.img_w / tile_size))
            self.tiles_y = int(np.ceil(self.img_h / tile_size))
            self.tiles_per_frame = self.tiles_x * self.tiles_y

            # Compute overlap strides
            self.stride_x = (self.img_w - tile_size) / max(self.tiles_x - 1, 1)
            self.stride_y = (self.img_h - tile_size) / max(self.tiles_y - 1, 1)
        else:
            self.tiles_x = self.tiles_y = 1
            self.tiles_per_frame = 1
            self.stride_x = self.stride_y = 0

        self.use_cache = use_cache
        if self.use_cache:
            if cache_dir:
                self.cache_dir = Path(cache_dir)
            else:
                path_hash = hashlib.md5(str(source.absolute()).encode()).hexdigest()[:8]
                self.cache_dir = (
                    Path(tempfile.gettempdir())
                    / "maui63_tiles"
                    / f"{source.stem}_{path_hash}"
                )

            self.cache_dir = self.cache_dir / f"tile_{tile_size or 'none'}"
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return self.framecount * self.tiles_per_frame

    def _get_tile(self, idx):
        frame_idx = idx // self.tiles_per_frame
        tile_idx = idx % self.tiles_per_frame

        tile_y_idx = tile_idx // self.tiles_x
        tile_x_idx = tile_idx % self.tiles_x

        frame = self.source.get_image(frame_idx)

        if self.tile_size:
            x0 = int(tile_x_idx * self.stride_x)
            y0 = int(tile_y_idx * self.stride_y)
            x1 = x0 + self.tile_size
            y1 = y0 + self.tile_size

            # Clip just in case of floating-point rounding
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(self.img_w, x1), min(self.img_h, y1)

            tile = frame[y0:y1, x0:x1, :]
            tile_bbox = (x0, y0, x1, y1)
        else:
            tile = frame
            tile_bbox = (0, 0, self.img_w, self.img_h)

        return tile, tile_bbox

    def cache_all(self):
        """Pre-tiles all images and saves them to the cache directory."""
        if not self.use_cache:
            raise ValueError("Cache is not enabled. Initialize with use_cache=True.")

        print(f"Caching {len(self)} tiles to {self.cache_dir}...")
        for idx in tqdm(range(len(self))):
            cache_file = self.cache_dir / f"{idx:08d}.npy"
            if not cache_file.exists():
                tile, _ = self._get_tile(idx)
                np.save(cache_file, tile)

    def __getitem__(self, idx):
        if self.use_cache:
            cache_file = self.cache_dir / f"{idx:08d}.npy"
            if cache_file.exists():
                try:
                    tile = np.load(cache_file)
                    tile_bbox = np.load(cache_file.with_suffix(".npy"))
                except Exception:
                    tile, tile_bbox = self._get_tile(idx)
                    np.save(cache_file, tile)
                    np.save(cache_file.with_suffix(".npy"), tile_bbox)
            else:
                tile, tile_bbox = self._get_tile(idx)
                np.save(cache_file, tile)
                np.save(cache_file.with_suffix(".npy"), tile_bbox)
        else:
            tile, tile_bbox = self._get_tile(idx)

        out = {"image": tile, **({"tile_bbox": tile_bbox} if self.tile_size else {})}

        if self.transform:
            out = self.transform(**out)

        return out
