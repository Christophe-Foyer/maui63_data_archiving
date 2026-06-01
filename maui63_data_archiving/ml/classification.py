"""
Standalone DINOv3 classifier module.

DinoV3Classifier is a self-contained PyTorch nn.Module that bundles the frozen
backbone and MLP head.  It is useful for GradCAM and other gradient-based
analysis where you need direct access to the computation graph.

For training, use scripts/train_dino.py (Lightning-based).
For inference in the pipeline, use maui63_data_archiving.ml.classifier.DinoV3TileClassifier.
For zero-shot cosine-similarity classification, use maui63_data_archiving.ml.cosine_sim.
"""

import torch
from transformers import AutoModel, AutoProcessor


class DinoV3Classifier(torch.nn.Module):
    """
    Frozen DINOv3 backbone + trainable MLP head.

    The backbone is frozen via requires_grad_(False) rather than torch.no_grad() so
    that gradient-based attribution methods (GradCAM, etc.) can still backprop
    through the frozen layers.
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        device: str = None,
    ):
        super().__init__()
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name).to(self.device_str)
        self.processor = AutoProcessor.from_pretrained(model_name)

        self.model.requires_grad_(False)

        hidden_dim = self.model.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        )

    def forward(self, x):
        if isinstance(x, list):
            x = self.processor(images=x, return_tensors="pt").to(self.device_str)
        elif isinstance(x, torch.Tensor):
            x = {"pixel_values": x}

        out = self.model(**x)
        feats = out.last_hidden_state[:, 1:, :].mean(dim=1)
        return self.head(feats)
