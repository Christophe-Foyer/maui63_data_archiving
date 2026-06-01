#!/usr/bin/env python
"""Supervised-UMAP visualization of DINOv2 tile embeddings colored by class.

Produces an interactive HTML (default) or static PNG showing how the backbone
separates background ocean tiles from tiles containing marine mammals.

Raw aerial datasets (Layout B: {split}.json at root) are tiled with SAHI into a
temporary directory on first run.  Pre-tiled Roboflow datasets are used as-is.

Usage:
    # Interactive HTML (default, supervised UMAP):
    uv run python scripts/visualize_embeddings.py

    # For raw aerial datasets, set tile size:
    uv run python scripts/visualize_embeddings.py --tile-size 640

    # With fine-tuned checkpoint for PR curve:
    uv run python scripts/visualize_embeddings.py --checkpoint models/dinov3_20250502.pth

    # Static PNG:
    uv run python scripts/visualize_embeddings.py --format png

    # Fall back to t-SNE:
    uv run python scripts/visualize_embeddings.py --reduction tsne
"""

import argparse
import base64
import json
import tempfile
from io import BytesIO
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    precision_recall_curve,
)
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from maui63_data_archiving.ml.dataset import CocoDataset, find_split, tile_coco_with_sahi

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"


def parse_args():
    p = argparse.ArgumentParser(description="t-SNE visualization of DINO embeddings")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        metavar="PATH",
        help=(
            "Dataset root directories (each contains train/valid/test subdirs). "
            "Supports Roboflow layout ({split}/_annotations.coco.json) and "
            "aerial layout ({split}.json at root, images in {split}/ subdir). "
            "Default: all subdirs of data/maui63/ plus data/processed/maui63_dolphins_split."
        ),
    )
    p.add_argument("--split", default="test",
                   help="Dataset split to visualize (default: test). Any split name works "
                        "— e.g. 'train', 'valid', 'test', 'all'.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--checkpoint",
        default=None,
        help=".pth state dict or Lightning .ckpt — loads fine-tuned weights",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="Cap on total tiles (keeps all positives, samples negatives)",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--output",
        default=None,
        help="Output path (default: results/tsne_<split>.html or .png)",
    )
    p.add_argument(
        "--reduction",
        default="umap",
        choices=["umap", "tsne"],
        help="Dimensionality reduction method. 'umap' uses supervised UMAP (default); "
             "'tsne' falls back to t-SNE.",
    )
    p.add_argument("--umap-neighbors", type=int, default=30,
                   help="UMAP n_neighbors (default 30)")
    p.add_argument("--umap-min-dist", type=float, default=0.1,
                   help="UMAP min_dist (default 0.1)")
    p.add_argument("--tsne-perplexity", type=float, default=30.0)
    p.add_argument(
        "--format",
        default="html",
        choices=["html", "png"],
        help="html = interactive Plotly (default), png = static matplotlib",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=640,
        help="Tile size (px) when SAHI-tiling raw aerial datasets (Layout B). "
             "Ignored for pre-tiled Roboflow datasets. (default: 640)",
    )
    p.add_argument(
        "--thumbnail-size",
        type=int,
        default=160,
        help="Thumbnail edge length stored per tile (smaller = faster/smaller output, default 160)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def build_dataset(dataset_dirs, split, tile_size=640, work_dir=None):
    """
    Load all datasets for a given split.

    Layout A (Roboflow/pre-tiled): loaded directly as CocoDataset.
    Layout B (raw aerial frames):  tiled with SAHI into work_dir/<name>_<split>/,
        then loaded as CocoDataset.  work_dir must be provided for Layout B.
    """
    datasets, labels = [], []

    for root in dataset_dirs:
        name = Path(root).name
        result = find_split(root, split)
        if result is None:
            continue
        image_dir, annotations_file = result

        if annotations_file.startswith("../"):
            # Layout B — raw aerial frames need SAHI tiling first
            if work_dir is None:
                print(f"Skipping {name}: raw aerial dataset requires --tile-size and a work_dir")
                continue
            ann_path = (Path(image_dir) / annotations_file).resolve()
            tiled_dir = str(Path(work_dir) / f"{name}_{split}")
            print(f"Tiling {name}/{split} with SAHI (tile_size={tile_size})...")
            image_dir = tile_coco_with_sahi(ann_path, image_dir, tiled_dir, tile_size)
            annotations_file = "_annotations.coco.json"

        try:
            ds = CocoDataset(image_dir, annotations_file=annotations_file, include_masks=False)
            if len(ds) == 0:
                continue
            datasets.append(ds)
            for img_id in ds.ids:
                labels.append(1.0 if ds.coco.getAnnIds(imgIds=img_id) else 0.0)
        except Exception as e:
            print(f"Skipping {name}: {e}")

    if not datasets:
        raise RuntimeError(f"No datasets found for split='{split}'. Check --datasets.")

    return ConcatDataset(datasets), np.array(labels)


def stratified_subset(labels, max_samples, seed=42):
    """Keep all positives, randomly downsample negatives to fit max_samples."""
    rng = np.random.default_rng(seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    budget = max_samples - len(pos)
    if budget < len(neg):
        neg = rng.choice(neg, max(budget, 0), replace=False)
    idx = np.concatenate([pos, neg])
    rng.shuffle(idx)
    return idx


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_backbone_and_head(model_name, checkpoint_path, device):
    print(f"Loading backbone: {model_name}")
    backbone = AutoModel.from_pretrained(model_name).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_name)
    head = None

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt)

        backbone_state = {
            k.removeprefix("model."): v
            for k, v in state.items()
            if k.startswith("model.")
        }
        if backbone_state:
            backbone.load_state_dict(backbone_state, strict=False)
            print(f"  Loaded fine-tuned backbone from {checkpoint_path}")

        head_state = {
            k.removeprefix("head."): v
            for k, v in state.items()
            if k.startswith("head.")
        }
        if head_state:
            hidden_dim = backbone.config.hidden_size
            head = (
                torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, 512),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.1),
                    torch.nn.Linear(512, 1),
                )
                .to(device)
                .eval()
            )
            head.load_state_dict(head_state)
            print(f"  Loaded fine-tuned head from {checkpoint_path}")

    return backbone, processor, head


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------


def extract(
    backbone,
    processor,
    head,
    dataset,
    idx,
    batch_size,
    device,
    thumbnail_size: int = 96,
):
    """
    Extract patch-mean embeddings and collect image thumbnails + tile metadata.

    Returns:
        embeds     — (N, D) float32
        scores     — (N,) float32 or None (only when head is loaded)
        thumbnails — list of (H, W, 3) uint8 arrays
        tile_infos — list of dicts with source_file, bbox, tile_x, tile_y (or None entries)
    """
    subset = Subset(dataset, idx.tolist())

    def collate(batch):
        return batch  # keep full dicts

    loader = DataLoader(
        subset, batch_size=batch_size, collate_fn=collate, num_workers=4
    )
    all_embeds, all_scores, thumbnails, tile_infos = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting embeddings"):
            imgs = [item["image"] for item in batch]
            inputs = processor(images=imgs, return_tensors="pt").to(device)
            out = backbone(**inputs)
            feats = out.last_hidden_state[:, 1:, :].mean(dim=1)
            embeds = F.normalize(feats, dim=-1)
            all_embeds.append(embeds.cpu().numpy())

            if head is not None:
                scores = torch.sigmoid(head(feats)).squeeze(-1)
                all_scores.extend(scores.cpu().numpy())

            for img, item in zip(imgs, batch):
                pil = Image.fromarray(img) if isinstance(img, np.ndarray) else img
                pil = pil.convert("RGB")

                # Draw bboxes before thumbnailing so stroke scales down proportionally.
                bboxes = item.get("bboxes") or []
                if bboxes:
                    from PIL import ImageDraw
                    draw = ImageDraw.Draw(pil)
                    # Stroke ~2% of tile width, min 3px, so it's visible after downscale
                    stroke = max(3, pil.width // 50)
                    for bbox in bboxes:
                        x, y, w, h = bbox[:4]
                        draw.rectangle(
                            [x, y, x + w, y + h],
                            outline=(255, 60, 60),
                            width=stroke,
                        )

                pil.thumbnail((thumbnail_size, thumbnail_size), Image.LANCZOS)
                thumbnails.append(np.array(pil))
                tile_infos.append(
                    {
                        "source_file": item.get("source_file"),
                        "bbox": item.get("bbox"),
                        "tile_x": item.get("tile_x"),
                        "tile_y": item.get("tile_y"),
                    }
                )

    return (
        np.concatenate(all_embeds),
        np.array(all_scores) if all_scores else None,
        thumbnails,
        tile_infos,
    )


# ---------------------------------------------------------------------------
# Interactive HTML plot (Plotly — tiles as actual markers)
# ---------------------------------------------------------------------------


def _b64_jpeg(arr: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def make_interactive_plot(
    reduced, labels, scores, thumbnails, tile_infos, split, output_path
):
    """
    Plotly HTML with colored dot markers and a floating image overlay on hover.

    Dots are visible and color-coded by class, so the legend toggle correctly
    shows/hides each group.  Hovering over any dot displays the tile thumbnail
    in a fixed corner overlay — fast to render because images are loaded on
    demand rather than all at once.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    has_pr = scores is not None and int(labels.sum()) > 0

    cols = 2 if has_pr else 1
    fig = make_subplots(
        rows=1,
        cols=cols,
        column_widths=[0.7, 0.3] if has_pr else [1.0],
        subplot_titles=[
            f"t-SNE — DINOv2 embeddings  [{split}]",
            "Precision-Recall" if has_pr else "",
        ],
    )

    neg_idx = np.where(labels == 0)[0]
    pos_idx = np.where(labels == 1)[0]

    def _hover_text(idxs, label_str):
        parts = []
        for i in idxs:
            lines = [f"<b>{label_str}</b>"]
            if scores is not None:
                lines.append(f"score: {scores[i]:.3f}")
            info = tile_infos[i] if tile_infos else {}
            if info.get("source_file"):
                lines.append(f"file: {Path(info['source_file']).name}")
            if info.get("bbox"):
                b = info["bbox"]
                lines.append(f"tile @ ({b['x']}, {b['y']})  {b['w']}×{b['h']} px")
            parts.append("<br>".join(lines))
        return parts

    # Trace 0: background, Trace 1: marine mammal
    # JS overlay uses this order to map pointIndex → global thumbnail index.
    for grp_idx, color, name, label_str in [
        (neg_idx, "#4c8cbf", f"Background  (n={len(neg_idx)})", "Background"),
        (pos_idx, "#d94f3d", f"Marine mammal  (n={len(pos_idx)})", "Marine mammal"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=reduced[grp_idx, 0],
                y=reduced[grp_idx, 1],
                mode="markers",
                name=name,
                marker=dict(
                    color=color,
                    size=9,
                    opacity=0.75,
                    line=dict(color="white", width=0.5),
                ),
                customdata=_hover_text(grp_idx, label_str),
                hovertemplate="%{customdata}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if has_pr:
        ap = average_precision_score(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"AP = {ap:.3f}",
                line=dict(color="#d94f3d", width=2),
                hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig.update_xaxes(title_text="Recall", row=1, col=2)
        fig.update_yaxes(title_text="Precision", row=1, col=2, range=[0, 1.05])
        print(f"Average Precision on {split} split: {ap:.4f}")
        print(f"  Positive tiles: {int(labels.sum())}  /  Total: {len(labels)}")

    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=1)
    fig.update_yaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=1,
    )

    fig.update_layout(
        hovermode="closest",
        height=720,
        width=1100 if has_pr else 800,
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor="#ccc"),
        margin=dict(l=10, r=10, t=40, b=10),
    )

    # Encode thumbnails as data URIs — stored in JS, loaded only on hover.
    print(f"Encoding {len(thumbnails)} tile thumbnails for hover overlay…")
    b64_images = [
        f"data:image/jpeg;base64,{_b64_jpeg(t)}"
        for t in tqdm(thumbnails, desc="Encoding thumbnails")
    ]
    # Maps trace index → ordered list of global thumbnail indices
    trace_map = [neg_idx.tolist(), pos_idx.tolist()]

    overlay_html = f"""
<div id="tile-preview" style="
    position:fixed; top:12px; right:12px; z-index:9999;
    background:#fff; border:2px solid #888; border-radius:8px;
    padding:8px; display:none; pointer-events:none;
    box-shadow:3px 3px 10px rgba(0,0,0,0.35); max-width:220px;">
  <img id="tile-img" src="" style="display:block;max-width:200px;max-height:200px;border-radius:4px;">
  <div id="tile-caption" style="font-size:11px;margin-top:5px;line-height:1.4;color:#333;"></div>
</div>
<script>
(function() {{
    var images = {json.dumps(b64_images)};
    var traceMap = {json.dumps(trace_map)};
    function init() {{
        var gd = document.querySelector('.js-plotly-plot');
        if (!gd || typeof gd.on !== 'function') {{ setTimeout(init, 150); return; }}
        var box = document.getElementById('tile-preview');
        var imgEl = document.getElementById('tile-img');
        var capEl = document.getElementById('tile-caption');
        gd.on('plotly_hover', function(data) {{
            var pt = data.points[0];
            var cn = pt.curveNumber;
            if (cn >= traceMap.length) return;
            var gi = traceMap[cn][pt.pointIndex];
            imgEl.src = images[gi];
            capEl.innerHTML = pt.customdata || '';
            box.style.display = 'block';
        }});
        gd.on('plotly_unhover', function() {{
            box.style.display = 'none';
        }});
    }}
    init();
}})();
</script>
"""

    html_str = fig.to_html(include_plotlyjs="cdn", full_html=True)
    html_str = html_str.replace("</body>", overlay_html + "\n</body>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_str)
    print(f"Saved → {output_path}")


# ---------------------------------------------------------------------------
# Static PNG (matplotlib — OffsetImage tiles as markers)
# ---------------------------------------------------------------------------


def make_static_plot(reduced, labels, scores, thumbnails, split, output_path):
    """
    Matplotlib figure where each t-SNE point is rendered as its tile image.
    Color-coded border (blue = background, red = marine mammal).
    Tip: use --max-samples 400-600 for readable static output.
    """
    has_pr = scores is not None and labels.sum() > 0
    fig = plt.figure(figsize=(20 if has_pr else 14, 12))
    gs = gridspec.GridSpec(1, 2 if has_pr else 1, figure=fig)
    ax = fig.add_subplot(gs[0])

    n = len(reduced)
    # Adaptive zoom: keep thumbnails legible without total overlap
    zoom = max(0.12, min(0.45, 60 / n))

    for i, (x, y) in enumerate(reduced):
        is_pos = labels[i] == 1
        color = "#d94f3d" if is_pos else "#4c8cbf"
        lw = 4.0 if is_pos else 1.5
        imagebox = OffsetImage(thumbnails[i], zoom=zoom)
        ab = AnnotationBbox(
            imagebox,
            (x, y),
            frameon=True,
            bboxprops=dict(edgecolor=color, linewidth=lw, boxstyle="square,pad=0.1"),
            pad=0,
        )
        ax.add_artist(ab)

    # Invisible scatter to set axis limits correctly
    ax.scatter(reduced[:, 0], reduced[:, 1], alpha=0)

    # Legend proxies — squares with matching border colors
    ax.scatter(
        [],
        [],
        s=80,
        facecolors="none",
        edgecolors="#4c8cbf",
        linewidths=1.5,
        marker="s",
        label=f"Background  (n={(labels == 0).sum()})",
    )
    ax.scatter(
        [],
        [],
        s=80,
        facecolors="none",
        edgecolors="#d94f3d",
        linewidths=4.0,
        marker="s",
        label=f"Marine mammal  (n={(labels == 1).sum()})",
    )

    ax.set_title(f"t-SNE — DINOv2 embeddings  [{split} split]", fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=10, markerscale=1.4)

    if has_pr:
        ap = average_precision_score(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        ax2 = fig.add_subplot(gs[1])
        PrecisionRecallDisplay(
            precision=precision, recall=recall, average_precision=ap
        ).plot(ax=ax2)
        ax2.set_title(f"Precision-Recall  (AP = {ap:.3f})", fontsize=13)
        ax2.grid(True, alpha=0.3)
        print(f"Average Precision on {split} split: {ap:.4f}")
        print(f"  Positive tiles: {int(labels.sum())}  /  Total: {len(labels)}")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {output_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _default_datasets():
    """Scan data/maui63/ subdirs + data/processed/maui63_dolphins_split."""
    dirs = []
    maui63_dir = BASE_DIR / "data" / "maui63"
    if maui63_dir.exists():
        dirs.extend(sorted(str(p) for p in maui63_dir.iterdir() if p.is_dir()))
    processed = BASE_DIR / "data" / "processed" / "maui63_dolphins_split"
    if processed.exists():
        dirs.append(str(processed))
    return dirs


def reduce_embeddings(embeds, labels, method="umap", n_neighbors=30, min_dist=0.1,
                      tsne_perplexity=30.0):
    """
    Reduce (N, D) embeddings to (N, 2).

    'umap': supervised UMAP — uses class labels to pull same-class points together.
        Cosine metric matches the L2-normalised embedding space.
    'tsne': standard t-SNE (unsupervised fallback).
    """
    if method == "umap":
        import umap as umap_lib
        reducer = umap_lib.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric="cosine",
            random_state=42,
        )
        print(f"Running supervised UMAP on {len(embeds)} × {embeds.shape[1]}-d embeddings…")
        return reducer.fit_transform(embeds, y=labels)
    else:
        from sklearn.manifold import TSNE
        print(f"Running t-SNE on {len(embeds)} × {embeds.shape[1]}-d embeddings…")
        return TSNE(
            n_components=2, perplexity=tsne_perplexity, random_state=42, n_jobs=-1
        ).fit_transform(embeds)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    dataset_dirs = args.datasets if args.datasets is not None else _default_datasets()
    print(f"Datasets ({len(dataset_dirs)}): {[Path(d).name for d in dataset_dirs]}")

    with tempfile.TemporaryDirectory(prefix="maui63_tiles_") as tile_tmp:
        dataset, labels = build_dataset(
            dataset_dirs, args.split, tile_size=args.tile_size, work_dir=tile_tmp
        )
        n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
        print(f"Dataset: {len(dataset)} total  (pos={n_pos}, neg={n_neg})")

        idx = stratified_subset(labels, args.max_samples)
        subset_labels = labels[idx]
        print(
            f"Subsample: {len(idx)} tiles  "
            f"(pos={int(subset_labels.sum())}, neg={int((subset_labels == 0).sum())})"
        )

        backbone, processor, head = load_backbone_and_head(
            args.model, args.checkpoint, device
        )

        embeds, scores, thumbnails, tile_infos = extract(
            backbone, processor, head, dataset, idx, args.batch_size, device,
            thumbnail_size=args.thumbnail_size,
        )

    # Tempdir cleaned up here — embeddings and thumbnails are already in memory
    reduced = reduce_embeddings(
        embeds, subset_labels,
        method=args.reduction,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        tsne_perplexity=args.tsne_perplexity,
    )

    ext = "html" if args.format == "html" else "png"
    out = (
        Path(args.output)
        if args.output
        else BASE_DIR / "results" / f"embeddings_{args.split}.{ext}"
    )

    if args.format == "html":
        make_interactive_plot(
            reduced, subset_labels, scores, thumbnails, tile_infos, args.split, out
        )
    else:
        if args.max_samples > 600:
            print(
                f"Note: PNG with {len(idx)} tiles may be crowded. "
                f"Consider --max-samples 400 for static output."
            )
        make_static_plot(reduced, subset_labels, scores, thumbnails, args.split, out)


if __name__ == "__main__":
    main()
