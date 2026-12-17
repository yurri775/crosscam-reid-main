"""Drawing helpers: label people with their global id and stack the camera
views into one frame for a combined video."""

from __future__ import annotations

import numpy as np

from .geometry import Box
from .pipeline import PersonResult

# A fixed palette so a given global id keeps one colour across the video.
_ID_COLOURS = [
    (66, 133, 244), (219, 68, 55), (244, 180, 0), (15, 157, 88),
    (171, 71, 188), (0, 172, 193), (255, 112, 67), (158, 157, 36),
]


def id_colour(global_id: int) -> tuple[int, int, int]:
    return _ID_COLOURS[(global_id - 1) % len(_ID_COLOURS)]


def draw(frame: np.ndarray, people: list[PersonResult], camera: int,
         label: str | None = None) -> np.ndarray:
    import cv2

    out = frame.copy()
    for p in people:
        if p.camera != camera:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in p.box)
        colour = id_colour(p.global_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        tag = f"ID {p.global_id}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 6, y1), colour, -1)
        cv2.putText(out, tag, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, label or f"camera {camera + 1}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    return out


def stack(views: list[np.ndarray]) -> np.ndarray:
    """Lay camera views side by side (2 up) or in a 2xN grid."""
    import cv2

    if len(views) == 1:
        return views[0]
    h = min(v.shape[0] for v in views)
    views = [cv2.resize(v, (int(v.shape[1] * h / v.shape[0]), h)) for v in views]
    if len(views) == 2:
        return np.hstack(views)
    row = np.hstack(views)
    return row
