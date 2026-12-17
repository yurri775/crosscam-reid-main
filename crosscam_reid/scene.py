"""A synthetic two-camera scene, so the demo runs with zero downloads and has
ground truth to score against.

Several "people" (each a solid colour = their appearance identity) move along
smooth paths around a shared arena. Two virtual cameras view the arena from
different offsets and zooms, so the *same* person appears at different pixel
locations and sizes in each view — exactly the cross-camera situation — while
their colour (appearance) stays consistent. Because the generator knows which
colour is which person, it also returns the ground-truth id per detection, so
the pipeline's global-id assignment can be scored.

This is deliberately simple and self-contained: no dataset, no model, no
network. It exercises detection→track→embed→fuse end to end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import Box, clip


@dataclass
class Sighting:
    box: Box
    true_id: int          # ground-truth person id (for scoring only)


# Distinct, well-separated clothing colours (BGR).
_PALETTE = [
    (60, 60, 220), (60, 200, 60), (220, 120, 40), (40, 200, 220),
    (200, 60, 200), (30, 140, 240), (170, 170, 60), (110, 60, 180),
]


class SyntheticScene:
    def __init__(self, n_people: int = 4, width: int = 480, height: int = 360,
                 seed: int = 7) -> None:
        self.n = min(int(n_people), len(_PALETTE))
        self.w, self.h = int(width), int(height)
        rng = np.random.default_rng(seed)
        # each person: a phase, speed and radius on an elliptical arena path
        self._phase = rng.uniform(0, 2 * math.pi, self.n)
        self._speed = rng.uniform(0.6, 1.2, self.n)
        self._rx = rng.uniform(0.22, 0.38, self.n)
        self._ry = rng.uniform(0.18, 0.34, self.n)
        # two cameras: (dx, dy) pan in arena units and a zoom factor
        self._cams = [(-0.08, 0.02, 1.0), (0.10, -0.03, 1.15)]

    @property
    def num_cameras(self) -> int:
        return len(self._cams)

    def _arena_pos(self, person: int, t: float) -> tuple[float, float]:
        a = self._phase[person] + self._speed[person] * t * 0.15
        return 0.5 + self._rx[person] * math.cos(a), 0.5 + self._ry[person] * math.sin(a)

    def render(self, camera: int, t: float) -> tuple[np.ndarray, list[Sighting]]:
        """Return (BGR frame, ground-truth sightings) for one camera at time t."""
        import cv2

        dx, dy, zoom = self._cams[camera]
        frame = np.full((self.h, self.w, 3), 30, np.uint8)
        # faint floor grid so the two viewpoints read as different cameras
        for gx in range(0, self.w, 40):
            cv2.line(frame, (gx, 0), (gx, self.h), (45, 45, 45), 1)
        for gy in range(0, self.h, 40):
            cv2.line(frame, (0, gy), (self.w, gy), (45, 45, 45), 1)

        sightings: list[Sighting] = []
        for pid in range(self.n):
            ax, ay = self._arena_pos(pid, t)
            # arena → this camera's image plane
            cx = (0.5 + (ax - 0.5 + dx) * zoom) * self.w
            cy = (0.5 + (ay - 0.5 + dy) * zoom) * self.h
            bw, bh = 26 * zoom, 60 * zoom
            box = clip((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), self.w, self.h)
            colour = _PALETTE[pid]
            # torso (upper) and legs (lower), a slight per-camera lighting tint
            tint = 1.0 if camera == 0 else 0.9
            body = tuple(int(c * tint) for c in colour)
            x1, y1, x2, y2 = (int(v) for v in box)
            ymid = (y1 + y2) // 2
            cv2.rectangle(frame, (x1, y1), (x2, ymid), body, -1)
            cv2.rectangle(frame, (x1, ymid), (x2, y2), tuple(int(0.55 * c) for c in body), -1)
            sightings.append(Sighting(box=box, true_id=pid))
        return frame, sightings
