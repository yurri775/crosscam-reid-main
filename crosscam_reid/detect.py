"""Person detectors for real footage (optional; the synthetic demo needs none).

``TorchPersonDetector`` wraps torchvision's COCO-pretrained Faster R-CNN and
keeps only the ``person`` class. Lazily imports torch so the core package
stays NumPy + OpenCV only. Any callable ``frame -> list[Box]`` works in its
place.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .geometry import Box

_COCO_PERSON = 1


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Box]:
        """frame: HxWx3 uint8 BGR image → person boxes (x1, y1, x2, y2)."""
        ...


class TorchPersonDetector:
    """COCO Faster R-CNN (torchvision), filtered to the person class."""

    def __init__(self, device: str | None = None, score_threshold: float = 0.6,
                 min_height: int = 32) -> None:
        import torch
        from torchvision import models

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if getattr(torch.backends, "mps", None)
                                 and torch.backends.mps.is_available() else "cpu")
        weights = models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=weights).eval().to(self.device)
        self.score_threshold = float(score_threshold)
        self.min_height = int(min_height)

    def detect(self, frame: np.ndarray) -> list[Box]:
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        x = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        with self.torch.no_grad():
            out = self.model([x.to(self.device)])[0]
        boxes = out["boxes"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        keep = (labels == _COCO_PERSON) & (scores >= self.score_threshold)
        result: list[Box] = []
        for x1, y1, x2, y2 in boxes[keep]:
            if y2 - y1 >= self.min_height:
                result.append((float(x1), float(y1), float(x2), float(y2)))
        return result
