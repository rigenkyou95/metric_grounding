"""Depth Anything V2 relative depth (Small / vits), as in the legacy pipeline.

Port of the legacy wrapper (highway_perception_v2/models/depth/depth_anything_v2_tiny.py,
SHA256 978d906f...6bc4; it calls the model "Tiny") and of the KITTI batch script
(scripts/kitti/run_depth_anything_kitti.py, SHA256 1f1b7b97...924b):
the official ``DepthAnythingV2.infer_image`` with ``input_size=518`` on the BGR uint8 image,
float32 output at the input resolution. The output is disparity-like (larger = nearer).

The official code is vendored at commit e5a2732 in ``third_party/Depth-Anything-V2``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Union

import numpy as np
import torch

PathLike = Union[str, Path]

_THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party" / "Depth-Anything-V2"

# Architecture of the vits checkpoint (legacy wrapper L36-42; official model_configs).
VITS_CONFIG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384],
               "use_bn": False, "use_clstoken": False}


def _import_dpt():
    if str(_THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(_THIRD_PARTY))
    from depth_anything_v2.dpt import DepthAnythingV2  # noqa: WPS433
    return DepthAnythingV2


class DepthAnythingV2Relative:
    """Callable ``(bgr uint8 image) -> float32 (H, W) disparity-like relative depth``."""

    def __init__(self, ckpt_path: PathLike, input_size: int = 518, device: str = "cuda"):
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(ckpt_path)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")  # legacy fell back to CPU
        self.device = torch.device(device)
        self.input_size = int(input_size)
        DepthAnythingV2 = _import_dpt()
        self.net = DepthAnythingV2(**VITS_CONFIG)
        state = torch.load(ckpt_path, map_location=self.device)
        if "model" in state:
            state = state["model"]
        self.net.load_state_dict(state, strict=True)
        self.net.to(self.device)
        self.net.eval()

    @torch.no_grad()
    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
            raise ValueError("expected a BGR uint8 image of shape (H, W, 3)")
        depth = self.net.infer_image(img_bgr, input_size=self.input_size).astype(np.float32)
        if depth.shape != img_bgr.shape[:2]:  # never expected: infer_image resizes back
            raise RuntimeError(f"unexpected output shape {depth.shape}")
        return depth
