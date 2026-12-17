"""Appearance embedders: turn a person crop into a unit vector for matching.

Two implementations behind one interface:

* ``ColorHistogramEmbedder`` — a dependency-light HSV colour histogram. No model
  download, runs anywhere, and is enough to tell people in different clothing
  apart. It is the default so the demo runs offline out of the box.
* ``TorchReIDEmbedder`` — an ImageNet-pretrained CNN backbone (torchvision,
  optional) whose global-pooled features are a much stronger appearance
  descriptor for real footage. Lazily imported so torch is never required
  unless you ask for it.

Both return L2-normalised vectors, so cosine similarity is a plain dot product.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, crop: np.ndarray) -> np.ndarray:
        """crop: HxWx3 uint8 BGR image → 1-D float32 unit vector."""
        ...


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v.astype(np.float32)


class ColorHistogramEmbedder:
    """HSV colour histogram descriptor (hue-heavy, value-light for lighting).

    Splits the crop into an upper and lower half so "red top, blue jeans" and
    "blue top, red jeans" do not collide — a cheap nod to the part-based
    descriptors real Re-ID systems use.
    """

    def __init__(self, h_bins: int = 12, s_bins: int = 4) -> None:
        self.h_bins = int(h_bins)
        self.s_bins = int(s_bins)

    def _hist(self, region: np.ndarray) -> np.ndarray:
        import cv2

        if region.size == 0:
            return np.zeros(self.h_bins * self.s_bins, dtype=np.float32)
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [self.h_bins, self.s_bins],
                            [0, 180, 0, 256])
        return hist.flatten().astype(np.float32)

    def embed(self, crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            return np.zeros(2 * self.h_bins * self.s_bins, dtype=np.float32)
        mid = crop.shape[0] // 2
        upper = self._hist(crop[:mid])
        lower = self._hist(crop[mid:])
        return _l2(np.concatenate([upper, lower]))


class TorchReIDEmbedder:
    """Global-pooled features from an ImageNet-pretrained backbone (optional).

    Not a Re-ID-trained model — a strong, licence-clean baseline that shows the
    interface is model-agnostic. Swap in an OSNet/SOLIDER checkpoint by
    replacing ``_forward`` if you have one you are licensed to redistribute.
    """

    def __init__(self, device: str | None = None) -> None:
        import torch
        from torchvision import models, transforms

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if getattr(torch.backends, "mps", None)
                                 and torch.backends.mps.is_available() else "cpu")
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = torch.nn.Sequential(*list(net.children())[:-1]).eval().to(self.device)
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((256, 128), antialias=True),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def embed(self, crop: np.ndarray) -> np.ndarray:
        import cv2

        if crop.size == 0:
            return np.zeros(2048, dtype=np.float32)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            x = self.tf(rgb).unsqueeze(0).to(self.device)
            feat = self.backbone(x).flatten().cpu().numpy()
        return _l2(feat)
