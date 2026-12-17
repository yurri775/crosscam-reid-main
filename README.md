# crosscam-reid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

A compact, from-scratch **cross-camera person re-identification** pipeline: detect
people in each camera, track them within a view, describe each person by
appearance, and fuse those observations so that **one person carries the same ID
in every camera that can see them**.

[![crosscam-reid demo video](https://img.youtube.com/vi/zfhiCYgUE08/maxresdefault.jpg)](https://youtu.be/zfhiCYgUE08)

▶ **[Watch the 4-minute demo](https://youtu.be/zfhiCYgUE08)**: real two-camera
footage, how the pipeline works, and the scored synthetic demo. The real-footage
clip is from the EPFL CVLab Multi-Camera Pedestrians dataset (Fleuret et al.,
TPAMI 2008).

It ships with a fully synthetic, self-scoring demo, so the whole thing runs
offline with nothing but NumPy and OpenCV — no dataset download, no model
weights, no network. The demo generates a two-camera scene with known ground
truth and reports how consistently the pipeline keeps each person's identity
across the two views.

> This is an original portfolio project written to illustrate the standard
> structure of a multi-camera Re-ID system. It uses only generic, well-known
> techniques and synthetic data.

## What it does

```
detections ─▶ per-camera tracker ─▶ appearance embedding ─▶ cross-camera gallery ─▶ global IDs
             (greedy IoU)          (colour histogram or       (cosine match to
                                    ResNet50 features)          EMA prototypes)
```

| Stage      | Module         | Approach                                                                                                               |
| ---------- | -------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Tracking   | `tracking.py`  | Tracking-by-detection: greedy IoU association, track confirmation (`min_hits`), aging (`max_age`)                      |
| Appearance | `embedding.py` | Upper/lower-body HSV colour histograms (default), or optional torchvision ResNet50 ImageNet features                   |
| Fusion     | `fusion.py`    | Cosine similarity to per-identity EMA prototypes, with a match threshold + runner-up margin; optional closed-world cap |
| Scene      | `scene.py`     | Synthetic two-camera arena with ground-truth IDs, for an offline scored demo                                           |
| Detection  | `detect.py`    | Optional torchvision Faster R-CNN person detector for real footage (any `frame -> boxes` callable works)               |
| Pipeline   | `pipeline.py`  | Wires the stages into `MultiCameraReID.step(frames, detections)`                                                       |

## Quick start

```bash

cd crosscam-reid
pip install -r requirements.txt        # numpy + opencv
python -m crosscam_reid.demo           # synthetic, offline, scored
```

Example output:

```
people: 4   frames: 120   global ids minted: 4
cross-camera id consistency: 100.0%  (952/952 observations on the right id)
wrote outputs/demo.mp4
```

The demo also writes a side-by-side video (`outputs/demo.mp4`) showing both
camera views with each person boxed and labelled by their global ID — the same
colour for the same person in both views.

Useful flags:

```bash
python -m crosscam_reid.demo --frames 200 --people 5
python -m crosscam_reid.demo --closed          # closed-world: a known headcount
python -m crosscam_reid.demo --out ''          # skip video, just score
```

## Using it on your own footage

Install the optional `torch` extra and point the demo at one video per camera.
It runs torchvision's COCO Faster R-CNN as the person detector and writes the
stacked, ID-labelled video; there is no ground truth for real footage, so it
reports how many identities were minted and how many were seen in every camera.

```bash
pip install '.[torch]'
python -m crosscam_reid.demo --videos cam1.mp4 cam2.mp4 --out outputs/real.mp4
python -m crosscam_reid.demo --videos cam1.mp4 cam2.mp4 --deep-embedder   # ResNet50 appearance
python -m crosscam_reid.demo --videos cam1.mp4 cam2.mp4 --closed --people 6
```

The first run downloads the detector weights (~170 MB) from torchvision. Videos
are assumed to be time-aligned (frame _i_ of each file is the same instant).

As a library, `MultiCameraReID` takes detections and frames, so the detector is
pluggable — the core package stays NumPy + OpenCV only. Feed it boxes from any
person detector:

```python
from crosscam_reid import MultiCameraReID

reid = MultiCameraReID(num_cameras=2)
for frames in synchronized_frames:                 # one frame per camera
    detections = [your_detector(f) for f in frames]  # list of [x1,y1,x2,y2] per camera
    people = reid.step(frames, detections)
    for p in people:
        print(p.camera, p.global_id, p.box)
```

For a stronger appearance model, pass the deep embedder (same `torch` extra):

```python
from crosscam_reid import MultiCameraReID
from crosscam_reid.embedding import TorchReIDEmbedder

reid = MultiCameraReID(num_cameras=2, embedder=TorchReIDEmbedder(device="cpu"))
```

## Design notes

- **Why colour histograms by default?** They need no training data or weights,
  run anywhere, and are a genuinely competitive baseline when clothing colours
  differ — which keeps the demo honest and dependency-free. The ResNet50 path is
  there to show the seam where a learned embedder drops in.
- **Cross-camera fusion is online.** Each identity keeps an exponential
  moving-average prototype; a new observation joins the best-matching identity
  only if it clears an absolute threshold _and_ beats the runner-up by a margin,
  otherwise it mints a new identity. A closed-world mode caps the identity count
  when the headcount is known.
- **Everything is scored against ground truth.** The synthetic scene knows which
  colour is which person, so the demo can measure cross-camera ID consistency
  rather than just looking plausible.

## Tests

```bash
pip install '.[dev]'
pytest
```

The suite covers geometry, tracking stability, gallery matching/minting,
closed-world behaviour, and an end-to-end synthetic accuracy assertion. CI runs
it on Python 3.9 and 3.12 with only the core dependencies, so the optional
torch path is never required for a green build.
