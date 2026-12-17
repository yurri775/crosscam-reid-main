"""Unit tests for the pieces, plus an end-to-end synthetic accuracy check."""

from __future__ import annotations

import numpy as np

from crosscam_reid.fusion import CrossCameraGallery
from crosscam_reid.geometry import iou
from crosscam_reid.pipeline import MultiCameraReID
from crosscam_reid.scene import SyntheticScene
from crosscam_reid.tracking import IouTracker


def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50 / 150)) < 1e-6


def test_tracker_confirms_and_keeps_id():
    tr = IouTracker(min_hits=2, max_age=3)
    box = (10, 10, 30, 60)
    assert tr.update([box]) == []                 # first sighting not yet confirmed
    out = tr.update([(11, 11, 31, 61)])           # second overlapping sighting
    assert len(out) == 1 and out[0].track_id == 1
    tid = out[0].track_id
    out = tr.update([(12, 12, 32, 62)])
    assert out[0].track_id == tid                 # id is stable while tracked


def test_gallery_mints_then_matches():
    g = CrossCameraGallery(match_threshold=0.5, margin=0.05)
    a = np.array([1.0, 0.0, 0.0], np.float32)
    b = np.array([0.0, 1.0, 0.0], np.float32)
    id_a = g.assign(a)
    id_b = g.assign(b)
    assert id_a != id_b                           # different appearance -> different id
    assert g.assign(np.array([0.98, 0.2, 0.0], np.float32) / np.linalg.norm([0.98, 0.2, 0.0])) == id_a


def test_gallery_closed_world_does_not_overflow():
    g = CrossCameraGallery(match_threshold=0.9, margin=0.05, max_identities=2)
    for v in (np.eye(3)[0], np.eye(3)[1]):
        g.assign(v.astype(np.float32))
    # a third, dissimilar appearance cannot mint a 3rd id in a closed room of 2
    g.assign(np.eye(3)[2].astype(np.float32))
    assert len(g.identities) == 2


def test_end_to_end_synthetic_accuracy():
    scene = SyntheticScene(n_people=4, seed=1)
    reid = MultiCameraReID(num_cameras=scene.num_cameras)
    from collections import Counter, defaultdict

    gid_of_true: dict[int, Counter] = defaultdict(Counter)
    for f in range(80):
        t = f / 10.0
        frames, truth = [], []
        for cam in range(scene.num_cameras):
            frame, sightings = scene.render(cam, t)
            frames.append(frame)
            truth.append(sightings)
        people = reid.step(frames, [[s.box for s in cam] for cam in truth])
        for p in people:
            best, best_iou = None, 0.0
            for s in truth[p.camera]:
                v = iou(p.box, s.box)
                if v > best_iou:
                    best, best_iou = s.true_id, v
            if best is not None and best_iou > 0.3:
                gid_of_true[best][p.global_id] += 1

    total = sum(sum(c.values()) for c in gid_of_true.values())
    consistent = sum(c.most_common(1)[0][1] for c in gid_of_true.values())
    assert total > 0
    acc = consistent / total
    # a from-scratch colour embedder should keep people consistent across the
    # two views the large majority of the time on this clean scene
    assert acc >= 0.85, f"cross-camera consistency too low: {acc:.2%}"
