import os
import random
import time
from datetime import datetime

import albumentations as A
import cv2
import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
import torchmetrics
import torchvision
from albumentations.core.transforms_interface import DualTransform
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from transformers import AutoModel, AutoProcessor

from maui63_data_archiving.image_source.dataset import FrameDataset
from maui63_data_archiving.ml.dataset import CocoDataset, find_split, tile_coco_with_sahi


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        return (self.alpha * (1 - p_t) ** self.gamma * bce).mean()


class AddSyntheticBlob(DualTransform):
    """Randomly paint a solid-color ellipse onto a tile to augment with synthetic occlusions."""

    def __init__(self, p=0.5, always_apply=False):
        super().__init__(always_apply, p)

    def get_params(self):
        return {
            "center_x": np.random.uniform(0.1, 0.9),
            "center_y": np.random.uniform(0.1, 0.9),
            "radius": np.random.uniform(0.05, 0.15),
            "color": np.random.randint(0, 255, 3).tolist(),
        }

    def apply(self, img, center_x=0, center_y=0, radius=0.1, color=(0, 0, 0), **params):
        h, w = img.shape[:2]
        center = (int(center_x * w), int(center_y * h))
        r = int(radius * min(h, w))
        return cv2.circle(img.copy(), center, r, color, -1)

    def apply_to_mask(self, mask, center_x=0, center_y=0, radius=0.1, **params):
        h, w = mask.shape[:2]
        center = (int(center_x * w), int(center_y * h))
        r = int(radius * min(h, w))
        return cv2.circle(mask.copy(), center, r, 1, -1)


class LogFlaggedImagesCallback(pl.Callback):
    """Sample random tiles from the raw survey data and log flagged ones to MLflow."""

    def __init__(self, data_path, num_images=16, tile_size=224, threshold=0.5):
        super().__init__()
        self.data_path = data_path
        self.num_images = num_images
        self.tile_size = tile_size
        self.threshold = threshold
        self.dataset = None

    def on_validation_epoch_end(self, trainer, pl_module):
        if not os.path.exists(self.data_path):
            return

        if self.dataset is None:
            self.dataset = FrameDataset(self.data_path, tile_size=self.tile_size)

        indices = list(range(len(self.dataset)))
        random.shuffle(indices)

        from torch.utils.data import Subset

        search_subset = Subset(self.dataset, indices[:200])
        loader = DataLoader(search_subset, batch_size=8, num_workers=8, pin_memory=True)

        flagged_images = []
        pl_module.eval()
        with torch.no_grad():
            for batch in loader:
                images_batch = batch["image"]
                imgs_list = [img.numpy() for img in images_batch]
                inputs = pl_module.processor(images=imgs_list, return_tensors="pt")
                inputs = {k: v.to(pl_module.device) for k, v in inputs.items()}
                probs = torch.sigmoid(pl_module(inputs)).squeeze(-1)
                for j in range(len(probs)):
                    if probs[j] > self.threshold:
                        flagged_images.append(
                            images_batch[j].permute(2, 0, 1).float() / 255.0
                        )
                    if len(flagged_images) >= self.num_images:
                        break
                if len(flagged_images) >= self.num_images:
                    break

        if not flagged_images or not trainer.logger:
            return

        grid = torchvision.utils.make_grid(
            flagged_images, nrow=int(np.sqrt(self.num_images))
        )
        grid_np = grid.permute(1, 2, 0).cpu().numpy()
        try:
            if hasattr(trainer.logger, "log_image"):
                trainer.logger.log_image(
                    key="flagged_detections", image=grid_np, step=trainer.global_step
                )
            elif hasattr(trainer.logger, "experiment") and hasattr(
                trainer.logger.experiment, "log_image"
            ):
                trainer.logger.experiment.log_image(
                    run_id=trainer.logger.run_id,
                    image=grid_np,
                    artifact_file=f"flagged_detections/step_{trainer.global_step:010}.png",
                )
            print(f"Logged {len(flagged_images)} flagged images at step {trainer.global_step}.")
        except Exception as e:
            print(f"Failed to log flagged images: {e}")


class DinoV3LightningModule(pl.LightningModule):
    def __init__(
        self,
        model_name="facebook/dinov3-vits16-pretrain-lvd1689m",
        lr=1e-4,
        focal_alpha=1.0,
        focal_gamma=2.0,
        unfreeze_last_layer=False,
        verbose=True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model_name = model_name
        self.lr = lr
        self.unfreeze_last_layer = unfreeze_last_layer
        self.verbose = verbose

        t0 = time.time()
        if verbose:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading backbone: {model_name}...")

        self.model = AutoModel.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)

        if verbose:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Backbone loaded in {time.time() - t0:.2f}s")

        if unfreeze_last_layer:
            for param in self.model.parameters():
                param.requires_grad = False
            try:
                if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layer"):
                    for param in self.model.encoder.layer[-1].parameters():
                        param.requires_grad = True
                    if hasattr(self.model.encoder, "norm"):
                        for param in self.model.encoder.norm.parameters():
                            param.requires_grad = True
                elif hasattr(self.model, "layernorm"):
                    for param in self.model.layernorm.parameters():
                        param.requires_grad = True
                print("Unfroze last transformer block.")
            except Exception as e:
                print(f"Warning: could not unfreeze last layer: {e}")
        else:
            for param in self.model.parameters():
                param.requires_grad = False

        hidden_dim = self.model.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        )
        self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        self.accuracy = torchmetrics.Accuracy(task="binary")
        self.precision_metric = torchmetrics.Precision(task="binary")
        self.recall_metric = torchmetrics.Recall(task="binary")
        self.f1 = torchmetrics.F1Score(task="binary")

    def forward(self, inputs):
        if self.unfreeze_last_layer:
            outputs = self.model(**inputs)
        else:
            with torch.no_grad():
                outputs = self.model(**inputs)
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        return self.head(features)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        loss = self.criterion(self(inputs), labels)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        logits = self(inputs)
        loss = self.criterion(logits, labels)
        preds = torch.sigmoid(logits)
        self.accuracy.update(preds, labels)
        self.precision_metric.update(preds, labels)
        self.recall_metric.update(preds, labels)
        self.f1.update(preds, labels)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        self.log("val_acc", self.accuracy.compute(), prog_bar=True)
        self.log("val_precision", self.precision_metric.compute(), prog_bar=True)
        self.log("val_recall", self.recall_metric.compute(), prog_bar=True)
        self.log("val_f1", self.f1.compute(), prog_bar=True)
        self.accuracy.reset()
        self.precision_metric.reset()
        self.recall_metric.reset()
        self.f1.reset()

    def test_step(self, batch, batch_idx):
        inputs, labels = batch
        logits = self(inputs)
        loss = self.criterion(logits, labels)
        preds = torch.sigmoid(logits)
        self.log("test_loss", loss)
        self.log("test_acc", self.accuracy(preds, labels))
        self.log("test_precision", self.precision_metric(preds, labels))
        self.log("test_recall", self.recall_metric(preds, labels))
        self.log("test_f1", self.f1(preds, labels))
        return loss

    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.05)
        max_epochs = self.trainer.max_epochs if self.trainer is not None else 50
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


class CocoDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset_dirs,
        batch_size=4,
        model_name="facebook/dinov3-vits16-pretrain-lvd1689m",
        verbose=True,
        tile_size=224,
    ):
        super().__init__()
        self.dataset_dirs = list(dataset_dirs)
        self.batch_size = batch_size
        self.verbose = verbose
        self.tile_size = tile_size
        self._tile_tmps: list = []  # TemporaryDirectory objects kept alive for training

        if verbose:
            print(f"Initializing CocoDataModule (processor: {model_name})...")

        self.processor = AutoProcessor.from_pretrained(model_name)

        self.train_transforms = A.Compose(
            [
                A.PadIfNeeded(min_height=tile_size, min_width=tile_size),
                A.RandomCrop(width=tile_size, height=tile_size),
                AddSyntheticBlob(p=0.2),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
                A.OneOf([A.MotionBlur(p=0.2), A.GaussianBlur(p=0.2), A.MedianBlur(blur_limit=3, p=0.2)], p=0.3),
                A.OneOf([A.CLAHE(clip_limit=2), A.Sharpen(), A.RandomBrightnessContrast()], p=0.3),
                A.HueSaturationValue(p=0.3),
                A.GaussNoise(p=0.2),
            ]
        )
        self.val_transforms = A.Compose(
            [
                A.PadIfNeeded(min_height=tile_size, min_width=tile_size),
                A.CenterCrop(width=tile_size, height=tile_size),
            ]
        )

    def setup(self, stage=None):
        t0 = time.time()
        if self.verbose:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Setting up datasets...")

        self.train_dataset, self.train_labels = self._load_dataset_split("train")
        self.val_dataset, _ = self._load_dataset_split("valid")
        self.test_dataset, _ = self._load_dataset_split("test")

        if self.verbose:
            n_pos = sum(self.train_labels)
            n_neg = len(self.train_labels) - n_pos
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Setup in {time.time() - t0:.1f}s")
            print(
                f"  Train: {len(self.train_dataset) if self.train_dataset else 0} "
                f"(pos={int(n_pos)}, neg={int(n_neg)}, ratio={n_neg / (n_pos + 1e-6):.1f}:1)"
            )
            print(f"  Valid: {len(self.val_dataset) if self.val_dataset else 0}")
            print(f"  Test:  {len(self.test_dataset) if self.test_dataset else 0}")

    def _load_dataset_split(self, split_name):
        import tempfile

        datasets, labels = [], []
        transforms = self.train_transforms if split_name == "train" else self.val_transforms

        def _load_one(image_dir, annotations_file, name):
            try:
                ds = CocoDataset(image_dir, annotations_file=annotations_file,
                                 transforms=transforms, include_masks=False)
                if len(ds) == 0:
                    return
                datasets.append(ds)
                for img_id in ds.ids:
                    labels.append(1.0 if ds.coco.getAnnIds(imgIds=img_id) else 0.0)
            except Exception as e:
                print(f"Skipping {name}: {e}")

        for i, root in enumerate(self.dataset_dirs):
            name = os.path.basename(root)
            if self.verbose:
                print(f"  [{split_name}] {name} ({i+1}/{len(self.dataset_dirs)})...", end="\r")
            result = find_split(root, split_name)
            if result is None:
                continue
            image_dir, annotations_file = result
            if annotations_file.startswith("../"):
                # Layout B: raw aerial frames — tile with SAHI into a tempdir
                ann_path = (Path(image_dir) / annotations_file).resolve()
                tmp = tempfile.TemporaryDirectory(prefix=f"maui63_tiles_{name}_{split_name}_")
                self._tile_tmps.append(tmp)  # keep alive for the training run
                if self.verbose:
                    print(f"\n  [{split_name}] Tiling {name} with SAHI (tile_size={self.tile_size})...")
                image_dir = tile_coco_with_sahi(ann_path, image_dir, tmp.name, self.tile_size)
                annotations_file = "_annotations.coco.json"
            _load_one(image_dir, annotations_file, name)

        if self.verbose:
            print()

        return (ConcatDataset(datasets), labels) if datasets else ([], [])

    def collate_fn(self, batch):
        images = [item["image"] for item in batch]
        labels = [1.0 if item.get("bboxes") else 0.0 for item in batch]
        inputs = self.processor(images=images, return_tensors="pt")
        return inputs, torch.tensor(labels).unsqueeze(1)

    def train_dataloader(self):
        if not self.train_dataset:
            return None
        n_pos = sum(self.train_labels)
        n_neg = len(self.train_labels) - n_pos
        if n_pos == 0 or n_neg == 0:
            # Single-class dataset — uniform sampling, no rebalancing needed
            weights = [1.0] * len(self.train_labels)
        else:
            weights = [n_neg / n_pos if l == 1.0 else 1.0 for l in self.train_labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        return DataLoader(self.train_dataset, batch_size=self.batch_size, sampler=sampler,
                          collate_fn=self.collate_fn, num_workers=16)

    def val_dataloader(self):
        if not self.val_dataset:
            return None
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False,
                          collate_fn=self.collate_fn, num_workers=16)

    def test_dataloader(self):
        if not self.test_dataset:
            return None
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False,
                          collate_fn=self.collate_fn, num_workers=16)
