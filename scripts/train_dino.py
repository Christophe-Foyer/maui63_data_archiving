#!/usr/bin/env python
"""Train DINO binary tile classifier for marine mammal detection.

Usage:
    uv run python scripts/train_dino.py
    uv run python scripts/train_dino.py --epochs 100 --batch-size 8 --unfreeze-last-layer
    uv run python scripts/train_dino.py --checkpoint path/to/run.ckpt  # resume
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger

from maui63_data_archiving.ml.dataset import detect_nonstandard_splits, split_dataset
from maui63_data_archiving.ml.lightning import (
    CocoDataModule,
    DinoV3LightningModule,
    LogFlaggedImagesCallback,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"


def parse_args():
    p = argparse.ArgumentParser(description="Train DINO tile classifier")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        metavar="PATH",
        help=(
            "Dataset root directories (each contains train/valid/test subdirs). "
            "Supports Roboflow layout ({split}/_annotations.coco.json) and "
            "aerial layout ({split}.json at root, images in {split}/ subdir). "
            "Default: all subdirs of data/external/ plus data/processed/maui63_dolphins_split."
        ),
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model name")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--focal-alpha",
        type=float,
        default=1.0,
        help="Focal loss alpha (class weight for positives)",
    )
    p.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal loss gamma (focusing parameter, 0 = standard BCE)",
    )
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument(
        "--unfreeze-last-layer",
        action="store_true",
        default=True,
        help="Fine-tune last transformer block in addition to head",
    )
    p.add_argument("--mlflow-uri", default="http://localhost:5000")
    p.add_argument(
        "--checkpoint", default=None, help="Resume training from a Lightning .ckpt file"
    )
    p.add_argument(
        "--recall-target",
        type=float,
        default=None,
        metavar="R",
        help=(
            "After training, calibrate the inference threshold so val recall >= R "
            "(0–1).  The threshold is saved as <weights>.threshold.json.  "
            "Tip: for max recall with controlled false positives, also increase "
            "--focal-alpha (e.g. 4–8) and reduce --focal-gamma (e.g. 0.5–1.0)."
        ),
    )
    return p.parse_args()


def _calibrate_threshold(model, dm, recall_target: float, weights_path: Path) -> None:
    """Run val set, find the lowest threshold that achieves recall >= recall_target."""
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    all_scores, all_labels = [], []
    val_loader = dm.val_dataloader()
    if val_loader is None:
        print("No val data — skipping threshold calibration.")
        return

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(inputs)
            scores = torch.sigmoid(logits).squeeze(-1)
            all_scores.extend(scores.cpu().tolist())
            all_labels.extend(labels.squeeze(-1).cpu().tolist())

    precision, recall, thresholds = precision_recall_curve(all_labels, all_scores)
    # thresholds has one fewer element than precision/recall
    meets = recall[:-1] >= recall_target
    if meets.any():
        # Highest threshold that still meets the recall target
        threshold = float(thresholds[np.where(meets)[0][-1]])
        prec_at_thresh = float(precision[np.where(meets)[0][-1]])
        print(
            f"Recall target {recall_target:.2f} met at threshold {threshold:.4f} "
            f"(precision {prec_at_thresh:.4f})"
        )
    else:
        threshold = 0.0
        print(
            f"Warning: recall target {recall_target:.2f} not achievable on val set — "
            f"using threshold 0.0"
        )

    thresh_path = weights_path.with_suffix(".threshold.json")
    thresh_path.write_text(
        json.dumps({"recall_target": recall_target, "threshold": threshold}, indent=2)
    )
    print(f"Saved threshold config → {thresh_path}")


def _default_datasets():
    """Scan data/external/ subdirs + data/processed/maui63_dolphins_split."""
    dirs = []
    # external = BASE_DIR / "data" / "external"
    # if external.exists():
    #     dirs.extend(sorted(str(p) for p in external.iterdir() if p.is_dir()))
    processed = BASE_DIR / "data" / "processed" / "maui63_dolphins_split"
    if processed.exists():
        dirs.append(str(processed))
    return dirs


def _check_and_split_datasets(dataset_dirs):
    """
    For any dataset that lacks train/valid/test splits but has a non-standard split
    (e.g. 'all'), prompt the user to auto-split it before training starts.
    Writes split files to disk so the split is persistent and reproducible.
    """
    for root in dataset_dirs:
        from maui63_data_archiving.ml.dataset import find_split
        has_train = find_split(root, "train") is not None
        has_valid = find_split(root, "valid") is not None
        if has_train and has_valid:
            continue
        nonstandard = detect_nonstandard_splits(root)
        if not nonstandard:
            continue
        name = Path(root).name
        missing = [s for s in ("train", "valid", "test") if find_split(root, s) is None]
        print(f"\nDataset '{name}' has split(s) {nonstandard} but is missing: {missing}.")
        answer = input(
            f"Auto-split '{nonstandard[0]}' into 80/10/10 train/valid/test? [y/N] "
        ).strip().lower()
        if answer in ("y", "yes"):
            split_dataset(root, source_split=nonstandard[0])
        else:
            print(f"Skipping auto-split for '{name}'. "
                  f"It will be excluded from training (no valid split).")


def main():
    args = parse_args()

    dataset_dirs = args.datasets if args.datasets is not None else _default_datasets()

    _check_and_split_datasets(dataset_dirs)

    pl.seed_everything(42)

    dm = CocoDataModule(
        dataset_dirs=dataset_dirs,
        batch_size=args.batch_size,
        model_name=args.model,
        tile_size=args.tile_size,
    )

    model = DinoV3LightningModule(
        model_name=args.model,
        lr=args.lr,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        unfreeze_last_layer=args.unfreeze_last_layer,
    )

    logger = MLFlowLogger(
        experiment_name="dinov3_classifier",
        tracking_uri=args.mlflow_uri,
    )

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            monitor="val_f1",
            mode="max",
            save_top_k=3,
            filename="dinov3-epoch{epoch:02d}-f1{val_f1:.3f}",
            save_last=True,
        ),
    ]

    maui_data_path = BASE_DIR / "data" / "maui63" / "maui63_images"
    if maui_data_path.exists():
        callbacks.append(
            LogFlaggedImagesCallback(
                data_path=str(maui_data_path),
                num_images=16,
                threshold=0.5,
                tile_size=args.tile_size,
            )
        )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        log_every_n_steps=5,
        val_check_interval=0.5,
        logger=logger,
        callbacks=callbacks,
    )

    trainer.fit(model, datamodule=dm, ckpt_path=args.checkpoint)

    out = BASE_DIR / "models" / f"dinov3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
    out.parent.mkdir(exist_ok=True)

    # Reload best checkpoint weights before saving
    best_ckpt = trainer.checkpoint_callback.best_model_path
    if best_ckpt:
        model = DinoV3LightningModule.load_from_checkpoint(best_ckpt)
        print(f"Loaded best checkpoint: {best_ckpt}")

    torch.save(model.state_dict(), out)
    print(f"Saved weights to {out}")

    if args.recall_target is not None:
        _calibrate_threshold(model, dm, args.recall_target, out)


if __name__ == "__main__":
    main()
