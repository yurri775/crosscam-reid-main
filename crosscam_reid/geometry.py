"""Bounding-box helpers.

Boxes are ``(x1, y1, x2, y2)`` in pixels, top-left origin.
"""

from __future__ import annotations

from typing import Sequence

Box = tuple[float, float, float, float]


def area(box: Box) -> float:
    w = max(0.0, box[2] - box[0])
    h = max(0.0, box[3] - box[1])
    return w * h


def iou(a: Box, b: Box) -> float:
    """Intersection-over-union of two boxes; 0 when they do not overlap."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0.0 else 0.0


def centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def clip(box: Box, width: int, height: int) -> Box:
    return (
        max(0.0, min(box[0], width - 1.0)),
        max(0.0, min(box[1], height - 1.0)),
        max(0.0, min(box[2], width - 1.0)),
        max(0.0, min(box[3], height - 1.0)),
    )


def iou_matrix(a: Sequence[Box], b: Sequence[Box]) -> list[list[float]]:
    """Full IoU matrix between two lists of boxes (rows = a, cols = b)."""
    return [[iou(x, y) for y in b] for x in a]
