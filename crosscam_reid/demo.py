"""Command-line demo.

    python -m crosscam_reid.demo                       # synthetic, offline, scored
    python -m crosscam_reid.demo --frames 200 --people 5
    python -m crosscam_reid.demo --videos a.mp4 b.mp4  # real footage (needs torch)

The synthetic mode needs nothing but numpy + OpenCV and prints a cross-camera
matching accuracy against ground truth. Real-video mode reads one video per
camera, detects people with torchvision's COCO Faster R-CNN
(``pip install '.[torch]'``) and writes the stacked, ID-labelled video; there
is no ground truth, so it reports identity counts rather than an accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .geometry import iou
from .pipeline import MultiCameraReID
from .scene import SyntheticScene
from .visualize import draw, stack


def _synthetic(args) -> None:
    import cv2

    scene = SyntheticScene(n_people=args.people)
    reid = MultiCameraReID(num_cameras=scene.num_cameras,
                           max_identities=args.people if args.closed else 0)
    writer = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # ground-truth person id -> the set of global ids it was ever given
    gid_of_true: dict[int, Counter] = defaultdict(Counter)
    total, consistent = 0, 0

    for f in range(args.frames):
        t = f / 10.0
        frames, truth = [], []
        for cam in range(scene.num_cameras):
            frame, sightings = scene.render(cam, t)
            frames.append(frame)
            truth.append(sightings)
        detections = [[s.box for s in cam] for cam in truth]
        people = reid.step(frames, detections)

        # score: match each result box back to its ground-truth person
        for cam, res in [(p.camera, p) for p in people]:
            best_true, best_iou = None, 0.0
            for s in truth[cam]:
                v = iou(res.box, s.box)
                if v > best_iou:
                    best_true, best_iou = s.true_id, v
            if best_true is not None and best_iou > 0.3:
                gid_of_true[best_true][res.global_id] += 1

        views = [draw(frames[c], people, c) for c in range(scene.num_cameras)]
        canvas = stack(views)
        if args.out:
            if writer is None:
                h, w = canvas.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         10, (w, h))
            writer.write(canvas)
    if writer is not None:
        writer.release()

    # cross-camera consistency: the fraction of observations that carry the
    # majority (correct) global id for their true person.
    for true_id, counter in gid_of_true.items():
        n = sum(counter.values())
        total += n
        consistent += counter.most_common(1)[0][1]
    acc = 100.0 * consistent / total if total else 0.0
    minted = reid.gallery._next_id - 1
    print(f"people: {args.people}   frames: {args.frames}   "
          f"global ids minted: {minted}")
    print(f"cross-camera id consistency: {acc:.1f}%  "
          f"({consistent}/{total} observations on the right id)")
    if args.out:
        print(f"wrote {args.out}")


def _videos(args) -> None:
    import importlib.util

    import cv2

    from .detect import TorchPersonDetector
    from .embedding import TorchReIDEmbedder

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
        raise SystemExit(
            "Real-video mode needs torch and torchvision. Install them with:  "
            "pip install '.[torch]'   — or run the synthetic demo (no arguments), "
            "which needs nothing beyond numpy + OpenCV.")

    caps = [cv2.VideoCapture(v) for v in args.videos]
    for path, cap in zip(args.videos, caps):
        if not cap.isOpened():
            raise SystemExit(f"could not open video: {path}")
    fps = caps[0].get(cv2.CAP_PROP_FPS) or 25.0

    detector = TorchPersonDetector(device=args.device)
    embedder = (TorchReIDEmbedder(device=args.device) if args.deep_embedder
                else None)
    reid = MultiCameraReID(num_cameras=len(caps), embedder=embedder,
                           max_identities=args.people if args.closed else 0)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = None
    seen_per_cam: dict[int, set[int]] = defaultdict(set)
    n_frames = 0

    limit = args.frames or 0  # 0 = every frame
    while limit <= 0 or n_frames < limit:
        frames = []
        for cap in caps:
            ok, frame = cap.read()
            if not ok:
                frames = []
                break
            frames.append(frame)
        if not frames:
            break
        detections = [detector.detect(f) for f in frames]
        people = reid.step(frames, detections)
        for p in people:
            seen_per_cam[p.camera].add(p.global_id)

        views = [draw(frames[c], people, c, label=Path(args.videos[c]).name)
                 for c in range(len(frames))]
        canvas = stack(views)
        if args.out:
            if writer is None:
                h, w = canvas.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
            writer.write(canvas)
        n_frames += 1

    for cap in caps:
        cap.release()
    if writer is not None:
        writer.release()

    minted = reid.gallery._next_id - 1
    shared = set.intersection(*seen_per_cam.values()) if len(seen_per_cam) > 1 else set()
    print(f"cameras: {len(caps)}   frames: {n_frames}   global ids minted: {minted}")
    print(f"ids seen in every camera: {len(shared)}   "
          + "   ".join(f"cam{c + 1}: {len(ids)}" for c, ids in sorted(seen_per_cam.items())))
    if args.out:
        print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-camera person Re-ID demo")
    ap.add_argument("--frames", type=int, default=None,
                    help="frames to run (synthetic default 120; --videos default: all)")
    ap.add_argument("--people", type=int, default=4,
                    help="people in the synthetic scene, or the headcount for --closed")
    ap.add_argument("--closed", action="store_true",
                    help="treat the room as a known number of people (closed world)")
    ap.add_argument("--out", default="outputs/demo.mp4", help="combined video path ('' to skip)")
    ap.add_argument("--videos", nargs="+", metavar="VIDEO",
                    help="one video per camera, processed with a torchvision person "
                         "detector instead of the synthetic scene (needs '.[torch]')")
    ap.add_argument("--deep-embedder", action="store_true",
                    help="with --videos: use the ResNet50 embedder instead of colour histograms")
    ap.add_argument("--device", default=None,
                    help="torch device for --videos (default: cuda/mps if available, else cpu)")
    args = ap.parse_args()
    if not args.out:
        args.out = None
    if args.videos:
        _videos(args)
    else:
        if args.frames is None:
            args.frames = 120
        _synthetic(args)


if __name__ == "__main__":
    main()
