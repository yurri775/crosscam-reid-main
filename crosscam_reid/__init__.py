"""Cross-camera person re-identification — a compact, from-scratch demo.

Detection → per-camera tracking → appearance embedding → cross-camera identity
fusion. Runs offline on a synthetic scene, and scales to real video with a
pluggable detector and a deep embedder.
"""

from .fusion import CrossCameraGallery
from .pipeline import MultiCameraReID, PersonResult
from .tracking import IouTracker

__all__ = ["MultiCameraReID", "PersonResult", "IouTracker", "CrossCameraGallery"]
__version__ = "0.1.0"
