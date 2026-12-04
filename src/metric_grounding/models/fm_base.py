"""Common interface of the metric foundation-model wrappers used in E1 (decision D3).

Every wrapper is a callable ``model(img_rgb, intrinsics=None) -> FMPrediction``:

- ``img_rgb``: uint8 RGB image (H, W, 3), as decoded from the KITTI PNG;
- ``intrinsics``: ``None`` (RGB-only mode) or a dict with ``fx, fy, cx, cy`` from the KITTI
  calibration (``P_rect_02``). Calibration is not LiDAR, so it is allowed as an input.
  Each wrapper uses only what its official API accepts and records it in ``inputs_used``;
- output depth: float32 (H, W), metres along the camera Z axis, at the input resolution,
  exactly as returned by the official inference function (no clipping, no filling:
  invalid values stay invalid and are counted as failures by the evaluation, D4).

Official sources are vendored at pinned commits under ``third_party/`` (see each
``README_PIN.md``); weights are verified by SHA256 before loading.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

PathLike = Union[str, Path]
THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party"


def add_third_party(*parts: str) -> Path:
    """Put ``third_party/<parts>`` first on ``sys.path`` (idempotent) and return it."""
    path = THIRD_PARTY.joinpath(*parts)
    if not path.is_dir():
        raise FileNotFoundError(path)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


@dataclass
class FMPrediction:
    depth: np.ndarray                                 # float32 (H, W), camera Z, metres
    inputs_used: Dict[str, Any]                       # e.g. {"intrinsics": "K"} or {"f_px": 721.5}
    extra: Dict[str, Any] = field(default_factory=dict)  # e.g. predicted focal length


def check_image(img_rgb: np.ndarray) -> None:
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
        raise ValueError("expected an RGB uint8 image of shape (H, W, 3)")


def check_intrinsics(intrinsics: Optional[Mapping[str, float]]) -> None:
    if intrinsics is not None and set(intrinsics) != {"fx", "fy", "cx", "cy"}:
        raise ValueError("intrinsics must have exactly fx, fy, cx, cy")


def finish(depth: np.ndarray, shape) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape != tuple(shape[:2]):
        raise RuntimeError(f"output shape {depth.shape} != input {shape[:2]}")
    return depth


def intrinsics_matrix(intrinsics: Mapping[str, float]) -> np.ndarray:
    return np.array([[intrinsics["fx"], 0.0, intrinsics["cx"]],
                     [0.0, intrinsics["fy"], intrinsics["cy"]],
                     [0.0, 0.0, 1.0]], dtype=np.float32)
