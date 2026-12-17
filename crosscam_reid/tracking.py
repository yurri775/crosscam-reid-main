"""A small single-camera multi-object tracker.

Greedy IoU association of detections to existing tracks — the standard
"tracking by detection" baseline. Each track keeps a stable local id for its
life, ages out after a few missed frames, and is confirmed once it has been
seen a couple of times (so a one-frame false positive never becomes a track).

Local track ids are unique *within one camera*; turning them into identities
that are consistent *across* cameras is the fusion layer's job (``fusion.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Box, iou


@dataclass
class Track:
    track_id: int
    box: Box
    hits: int = 1
    age: int = 0            # frames since the last matched detection
    confirmed: bool = False


@dataclass
class IouTracker:
    iou_threshold: float = 0.3
    max_age: int = 15        # drop a track unseen for this many frames
    min_hits: int = 2        # confirm a track after this many matched frames
    _next_id: int = 1
    tracks: list[Track] = field(default_factory=list)

    def update(self, detections: list[Box]) -> list[Track]:
        """Advance one frame; returns the currently confirmed tracks."""
        # Greedy association: best IoU pair first, each det/track used once.
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(detections):
                score = iou(tr.box, det)
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for score, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            tr = self.tracks[ti]
            tr.box = detections[di]
            tr.hits += 1
            tr.age = 0
            if tr.hits >= self.min_hits:
                tr.confirmed = True
            matched_tracks.add(ti)
            matched_dets.add(di)

        # Unmatched existing tracks age; drop the stale ones.
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_tracks:
                tr.age += 1
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]

        # Unmatched detections start new tracks.
        for di, det in enumerate(detections):
            if di not in matched_dets:
                self.tracks.append(Track(track_id=self._next_id, box=det))
                self._next_id += 1

        return [t for t in self.tracks if t.confirmed and t.age == 0]
