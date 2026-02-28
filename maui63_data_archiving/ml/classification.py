# %%

from transformers import AutoModel, AutoProcessor
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
import torch

# %%


class FewShotClassifier:
    def __init__(
        self,
        model_name="facebook/dinov3-vits16-pretrain-lvd1689m",
        batch_size=64,
        device=None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_name)

    @torch.inference_mode()
    def compute_embeddings(self, dataset):
        all_embeds = []

        def list_collate(batch):
            return batch

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=8,
            collate_fn=list_collate,
        )

        for batch in tqdm(loader, desc="Extracting DINOv3 embeddings"):
            # Handle different dataset output formats and collation styles
            if isinstance(batch, list):
                # Custom collate or size mismatch might result in a list
                images = []
                for item in batch:
                    # If item is a dict (e.g. from CocoDataset), extract "image"
                    if isinstance(item, dict) and "image" in item:
                        im = item["image"]
                    else:
                        im = item

                    if isinstance(im, np.ndarray):
                        images.append(Image.fromarray(im))
                    else:
                        images.append(im)
            elif isinstance(batch, dict) and "image" in batch:
                imgs = batch["image"]
                if isinstance(imgs, torch.Tensor):
                    if imgs.ndim == 4:
                        if imgs.shape[-1] == 3:  # B, H, W, C
                            images = [
                                Image.fromarray(im.cpu().numpy().astype(np.uint8))
                                for im in imgs
                            ]
                        else:  # B, C, H, W
                            images = [
                                Image.fromarray(
                                    im.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                                )
                                for im in imgs
                            ]
                    else:
                        images = [
                            Image.fromarray(im.cpu().numpy().astype(np.uint8))
                            for im in imgs
                        ]
                else:
                    images = [
                        Image.fromarray(im) if isinstance(im, np.ndarray) else im
                        for im in imgs
                    ]
            elif isinstance(batch, (list, tuple)) and len(batch) > 0:
                # Handle standard (img, label) tuple
                imgs = batch[0]
                if isinstance(imgs, torch.Tensor):
                    images = [
                        Image.fromarray(im.cpu().numpy().astype(np.uint8))
                        for im in imgs
                    ]
                else:
                    images = [
                        Image.fromarray(im) if isinstance(im, np.ndarray) else im
                        for im in imgs
                    ]
            else:
                # Fallback for other formats
                images = [
                    Image.fromarray(im) if isinstance(im, np.ndarray) else im
                    for im in batch
                ]

            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)

            # use global pooled representation
            embeds = (
                outputs.pooler_output
                if hasattr(outputs, "pooler_output")
                else outputs.last_hidden_state.mean(1)
            )

            embeds = embeds / (embeds.norm(dim=-1, keepdim=True) + 1e-6)
            all_embeds.append(embeds.cpu())

        return torch.cat(all_embeds, dim=0)

    @torch.inference_mode()
    def get_embeddings_for_images(self, image_paths):
        """
        Compute normalized embeddings for a list of image paths.
        """
        images = []
        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
            except Exception as e:
                print(f"Failed to load image {path}: {e}")

        if not images:
            return None

        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        embeds = (
            outputs.pooler_output
            if hasattr(outputs, "pooler_output")
            else outputs.last_hidden_state.mean(1)
        )
        embeds = embeds / (embeds.norm(dim=-1, keepdim=True) + 1e-6)
        return embeds.cpu()

    def classify_with_references(self, query_embeds, pos_ref_embeds, neg_ref_embeds):
        """
        Classify query embeddings based on similarity to positive and negative reference sets.
        Score = MaxSimilarity(query, POS) - MaxSimilarity(query, NEG)
        """
        # Similarity to positive examples
        pos_sims = query_embeds.matmul(pos_ref_embeds.T)
        max_pos_sim, _ = pos_sims.max(dim=1)

        # Similarity to negative examples
        neg_sims = query_embeds.matmul(neg_ref_embeds.T)
        max_neg_sim, _ = neg_sims.max(dim=1)

        # Final score: higher means more similar to positive than negative
        return (max_pos_sim - max_neg_sim).numpy()

    @staticmethod
    def find_similar_images(
        dataset_embeds, reference_embeds, top_k=-1, use_reference_mean=True
    ):
        if use_reference_mean:
            # compute cosine similarity between dataset and mean of reference embeddings
            mean_ref_embeds = reference_embeds.mean(dim=0)
            mean_ref_embeds = mean_ref_embeds / (
                mean_ref_embeds.norm(dim=-1) + 1e-6
            )  # Re-normalize mean vector
            sims = dataset_embeds.matmul(mean_ref_embeds)
            max_sim = sims
        else:
            # compute cosine similarity between dataset and reference embeddings
            sims = dataset_embeds.matmul(reference_embeds.T)

            # best match per dataset image
            max_sim, _ = sims.max(dim=1)

        if top_k > 0:
            top_indices = torch.topk(max_sim, min(top_k, len(max_sim))).indices.numpy()
        else:
            top_indices = torch.topk(max_sim, len(max_sim)).indices.numpy()
        return top_indices, max_sim.numpy()

    def evaluate_retrieval(self, dataset_embeds, labels, reference_indices):
        """
        Evaluate precision/recall of retrieval.
        labels: binary array (1 for positive, 0 for negative)
        reference_indices: indices of images to use as reference
        """
        ref_embeds = dataset_embeds[reference_indices]

        # Exclude reference images from the evaluation to avoid trivial match
        eval_mask = torch.ones(len(dataset_embeds), dtype=torch.bool)
        eval_mask[reference_indices] = False

        eval_embeds = dataset_embeds[eval_mask]
        eval_labels = labels[eval_mask]

        # Compute similarity (using max similarity across references)
        _, scores = self.find_similar_images(
            eval_embeds, ref_embeds, use_reference_mean=False
        )

        # Benchmarking
        from sklearn.metrics import precision_recall_curve, average_precision_score

        ap = average_precision_score(eval_labels, scores)
        precision, recall, thresholds = precision_recall_curve(eval_labels, scores)

        return {
            "average_precision": ap,
            "precision": precision,
            "recall": recall,
            "thresholds": thresholds,
            "scores": scores,
            "labels": eval_labels,
        }


class DinoV3Classifier(torch.nn.Module):
    def __init__(
        self,
        model_name="facebook/dinov3-vits16-pretrain-lvd1689m",
        batch_size=32,
        device=None,
    ):
        super().__init__()
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_name)

        # Freeze backbone to allow gradient flow for GradCAM (unlike torch.no_grad())
        self.model.requires_grad_(False)

        # MLP Head for classification
        hidden_dim = self.model.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        )

    def forward(self, x):
        # Handle list of images (inference/training with raw images)
        if isinstance(x, list):
            x = self.processor(images=x, return_tensors="pt").to(self.device)
        # Handle Tensor (pixel_values directly, e.g. for GradCAM)
        elif isinstance(x, torch.Tensor):
            x = {"pixel_values": x}

        # x is now a dict/BatchEncoding compatible with **x
        # We removed torch.no_grad() to support GradCAM, but model is frozen in __init__
        x = self.model(**x)
        x = x.last_hidden_state[:, 1:, :].mean(
            dim=1
        )  # Should this be the mean of [1:]? I think this is based on patch embeddings
        return self.head(x)


# %% Simple Train Loop

if __name__ == "__main__":
    import os
    import numpy as np
    import albumentations as A
    from maui63_data_archiving.ml.dataset import CocoDataset
    import torch.optim as optim

    # Setup paths
    # Assuming running from the repo root
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    external_dir = os.path.join(_script_dir, "../../data/external")

    # 1. Define transforms for training
    transforms = A.Compose(
        [
            A.PadIfNeeded(min_height=512, min_width=512),
            A.RandomCrop(width=512, height=512),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ]
    )

    # 2. Setup Dataset
    datasets = []
    if os.path.exists(external_dir):
        for dataset_name in os.listdir(external_dir):
            train_dir = os.path.join(external_dir, dataset_name, "train")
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
        print("No datasets found. Exiting.")
    else:
        full_dataset = torch.utils.data.ConcatDataset(datasets)
        print(f"Total training samples: {len(full_dataset)}")

        # 3. DataLoader & Collate Function
        def collate_fn(batch):
            images = [item["image"] for item in batch]
            # Improved robust label calculation: check for mask presence safely
            labels = []
            for item in batch:
                has_obj = False
                if "masks" in item and item["masks"] is not None:
                    try:
                        has_obj = np.max(item["masks"]) > 0
                    except (ValueError, TypeError, AttributeError):
                        has_obj = False

                if not has_obj and "bboxes" in item and item["bboxes"]:
                    has_obj = len(item["bboxes"]) > 0

                labels.append(1.0 if has_obj else 0.0)

            return images, torch.tensor(labels).unsqueeze(1)  # (B, 1)

        dataloader = DataLoader(
            full_dataset,
            batch_size=4,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=12,
        )

        # 4. Model, Optimizer, Loss
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")

        classifier = DinoV3Classifier(device=device).to(device)
        optimizer = optim.AdamW(classifier.parameters(), lr=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()

        # 5. Training Loop
        model_save_path = os.path.join(_script_dir, "dinov3_classifier.pth")

        if os.path.exists(model_save_path):
            print(f"Loading existing model from {model_save_path}")
            classifier.load_state_dict(torch.load(model_save_path, map_location=device))
        else:
            num_epochs = 10
            classifier.train()

            print("Starting training...")
            for epoch in range(num_epochs):
                total_loss = 0
                num_batches = 0

                pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
                for images, labels in pbar:
                    labels = labels.to(device)

                    # Forward
                    outputs = classifier(images)
                    loss = criterion(outputs, labels)

                    # Backward
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    num_batches += 1

                    pbar.set_postfix({"loss": f"{loss.item():.4f}"})

                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                print(f"Epoch {epoch + 1} finished. Average Loss: {avg_loss:.4f}")

            print("Training complete.")
            torch.save(classifier.state_dict(), model_save_path)
            print(f"Model saved to {model_save_path}")

# %%

if __name__ == "__main__":
    from maui63_data_archiving.ml.dataset import CocoDataset
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay
    import pickle

    # Setup paths
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    tiled_dir = os.path.abspath(
        os.path.join(_script_dir, "../../data/processed/maui63_dolphins_tiled")
    )
    tiled_json = os.path.join(tiled_dir, "sliced_annotations_coco.json")

    embeds_cache_path = os.path.join(_script_dir, "tiled_embeddings_cache.pkl")

    # 1. Benchmark on Labeled Tiled Dataset (SAHI pre-computed)
    if os.path.exists(tiled_json):
        print("--- Benchmarking on Labeled Tiled Dataset ---")
        print(f"Loading labeled tiled dataset from {tiled_json}")
        try:
            dataset_bench = CocoDataset(
                tiled_dir,
                annotations_file="sliced_annotations_coco.json",
                include_masks=False,
            )

            # Identify positive samples
            positive_indices = []
            for i in range(len(dataset_bench)):
                img_id = dataset_bench.ids[i]
                ann_ids = dataset_bench.coco.getAnnIds(imgIds=img_id)
                if len(ann_ids) > 0:
                    positive_indices.append(i)

            print(
                f"Found {len(positive_indices)} positive tiles out of {len(dataset_bench)} total tiles."
            )

            if len(positive_indices) > 0:
                few_shot = FewShotClassifier()

                # Embedding Calculation (with caching)
                if os.path.exists(embeds_cache_path):
                    print(f"Loading embeddings from cache: {embeds_cache_path}")
                    with open(embeds_cache_path, "rb") as f:
                        cache_data = pickle.load(f)
                        all_embeds = cache_data["embeds"]
                        subset_indices = cache_data["indices"]
                else:
                    # Use a subset if dataset is very large
                    subset_indices = list(range(len(dataset_bench)))
                    if len(dataset_bench) > 10000:
                        print(
                            "Dataset very large, sub-sampling negatives for faster benchmark."
                        )
                        neg_indices = [
                            i
                            for i in range(len(dataset_bench))
                            if i not in positive_indices
                        ]
                        np.random.seed(42)
                        keep_neg = np.random.choice(
                            neg_indices, 10000 - len(positive_indices), replace=False
                        ).tolist()
                        subset_indices = positive_indices + keep_neg
                        subset_indices.sort()

                    subset_dataset = torch.utils.data.Subset(
                        dataset_bench, subset_indices
                    )
                    all_embeds = few_shot.compute_embeddings(subset_dataset)

                    print(f"Saving embeddings to cache: {embeds_cache_path}")
                    with open(embeds_cache_path, "wb") as f:
                        pickle.dump(
                            {"embeds": all_embeds, "indices": subset_indices}, f
                        )

                # Prepare binary labels for evaluation
                # labels[i] = 1 if subset_indices[i] is positive
                labels = torch.zeros(len(subset_indices))
                subset_positive_indices = [
                    i for i, idx in enumerate(subset_indices) if idx in positive_indices
                ]
                labels[subset_positive_indices] = 1

                # Select Reference Set (e.g., first 5 positives)
                # In a real scenario, these would be the "query" images
                ref_indices_in_subset = subset_positive_indices[:5]
                print(
                    f"Using {len(ref_indices_in_subset)} positive tiles as query references."
                )

                # Run Benchmark
                results = few_shot.evaluate_retrieval(
                    all_embeds, labels.numpy(), ref_indices_in_subset
                )
                print("Benchmark Results:")
                print(f"  Average Precision (AP): {results['average_precision']:.4f}")

                # Plot and save Precision-Recall curve
                plt.figure(figsize=(8, 6))
                display = PrecisionRecallDisplay(
                    recall=results["recall"],
                    precision=results["precision"],
                    average_precision=results["average_precision"],
                )
                display.plot()
                plt.title(
                    f"DINOv3 Few-Shot Retrieval (AP={results['average_precision']:.3f})"
                )
                plt.grid(True, alpha=0.3)
                pr_curve_path = os.path.join(_script_dir, "benchmark_pr_curve.png")
                plt.savefig(pr_curve_path)
                print(f"Precision-Recall curve saved to {pr_curve_path}")

                # 1.1 Optional: Benchmark with explicit POS/NEG folders
                ref_root = os.path.abspath(os.path.join(_script_dir, "../../data/references"))
                ref_pos_dir = os.path.join(ref_root, "positive")
                ref_neg_dir = os.path.join(ref_root, "negative")

                if os.path.exists(ref_pos_dir) and os.path.exists(ref_neg_dir):
                    pos_files = [
                        os.path.join(ref_pos_dir, f)
                        for f in os.listdir(ref_pos_dir)
                        if f.lower().endswith((".png", ".jpg", ".jpeg"))
                    ]
                    neg_files = [
                        os.path.join(ref_neg_dir, f)
                        for f in os.listdir(ref_neg_dir)
                        if f.lower().endswith((".png", ".jpg", ".jpeg"))
                    ]

                    if len(pos_files) > 0:
                        print(f"\n--- Dual-Class Similarity Benchmark ---")
                        print(
                            f"Found {len(pos_files)} positive and {len(neg_files)} negative reference images."
                        )
                        pos_ref_embeds = few_shot.get_embeddings_for_images(pos_files)

                        if len(neg_files) > 0:
                            neg_ref_embeds = few_shot.get_embeddings_for_images(
                                neg_files
                            )
                            # Score is MaxPosSim - MaxNegSim
                            dual_scores = few_shot.classify_with_references(
                                all_embeds, pos_ref_embeds, neg_ref_embeds
                            )
                        else:
                            # Fallback to standard similarities if no negatives provided
                            _, dual_scores = few_shot.find_similar_images(
                                all_embeds, pos_ref_embeds, use_reference_mean=False
                            )

                        # Evaluate
                        from sklearn.metrics import (
                            average_precision_score,
                            precision_recall_curve,
                        )

                        dual_ap = average_precision_score(labels.numpy(), dual_scores)
                        print(f"Dual-Class AP Score: {dual_ap:.4f}")

                        # Plot
                        plt.figure(figsize=(8, 6))
                        prec, rec, _ = precision_recall_curve(
                            labels.numpy(), dual_scores
                        )
                        display = PrecisionRecallDisplay(
                            recall=rec, precision=prec, average_precision=dual_ap
                        )
                        display.plot()
                        plt.title(f"DINOv3 Dual-Class Similarity (AP={dual_ap:.3f})")
                        plt.grid(True, alpha=0.3)
                        dual_pr_path = os.path.join(
                            _script_dir, "benchmark_dual_pr_curve.png"
                        )
                        plt.savefig(dual_pr_path)
                        print(f"Dual-Class PR curve saved to {dual_pr_path}")

        except Exception as e:
            print(f"Benchmarking failed: {e}")
            import traceback

            traceback.print_exc()

    # 2. Regular Inference Evaluation on Maui63 images (if requested/available)
    tiled_eval_dir = os.path.abspath(
        os.path.join(_script_dir, "../../data/maui63/maui63_images")
    )
    if os.path.exists(tiled_eval_dir):
        print(f"\n--- Running evaluation on tiled dataset: {tiled_eval_dir} ---")
        # This section can be kept for GradCAM visualization on a few frames
        # ...


# %%
