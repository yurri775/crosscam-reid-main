"""The end-to-end multi-camera Re-ID pipeline.

Per frame, for each camera: detections → per-camera tracker → an appearance
embedding per confirmed track → a shared cross-camera gallery that maps the
track to a global id. The result is that one person carries the same global id
in every camera that can see them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedding import ColorHistogramEmbedder, Embedder
from .fusion import CrossCameraGallery
from .geometry import Box
from .tracking import IouTracker


@dataclass
class PersonResult:
    camera: int
    box: Box
    global_id: int
    local_track_id: int


def crop(frame: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    return frame[y1:y2, x1:x2]


class MultiCameraReID:
    def __init__(self, num_cameras: int, embedder: Embedder | None = None,
                 max_identities: int = 0) -> None:
        self.trackers = [IouTracker() for _ in range(num_cameras)]
        self.embedder: Embedder = embedder or ColorHistogramEmbedder()
        self.gallery = CrossCameraGallery(max_identities=max_identities)

    def step(self, frames: list[np.ndarray],
             detections: list[list[Box]]) -> list[PersonResult]:
        """Advance one synchronised frame across all cameras.

        ``detections[c]`` are the person boxes for camera ``c``. Returns the
        people with their assigned global ids.
        """
        results: list[PersonResult] = []
        for cam, (frame, dets) in enumerate(zip(frames, detections)):
            tracks = self.trackers[cam].update(dets)
            for tr in tracks:
                vec = self.embedder.embed(crop(frame, tr.box))
                if not np.any(vec):
                    continue
                gid = self.gallery.assign(vec)
                results.append(PersonResult(cam, tr.box, gid, tr.track_id))
        return results
