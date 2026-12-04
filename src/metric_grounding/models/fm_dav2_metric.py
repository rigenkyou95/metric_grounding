"""Depth Anything V2 Metric, outdoor (Virtual KITTI 2 fine-tune), official ``infer_image``.

Official metric_depth/run.py settings: ``max_depth=80`` for the outdoor model,
``infer_image(bgr_uint8, input_size=518)``, output in metres. The model takes no camera
input, so it runs in RGB-only mode only. Which encoder produced the legacy cached
predictions is identified empirically (E1-3) by re-inference against the cache.
"""

from __future__ import annotations

import sys
from typing import Mapping, Optional

import cv2
import numpy as np
import torch

from metric_grounding.models.fm_base import (FMPrediction, PathLike, add_third_party,
                                             check_image, check_intrinsics, finish)

CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


class DAV2MetricModel:
    def __init__(self, ckpt_path: PathLike, encoder: str, max_depth: float = 80.0,
                 input_size: int = 518, device: str = "cuda"):
        if encoder not in CONFIGS:
            raise ValueError(f"unknown encoder {encoder!r}")
        add_third_party("Depth-Anything-V2", "metric_depth")
        # The metric package has the same name as the relative one; make sure it is this one.
        for mod in [m for m in list(sys.modules) if m.startswith("depth_anything_v2")]:
            del sys.modules[mod]
        from depth_anything_v2.dpt import DepthAnythingV2  # noqa: WPS433

        self.name = f"dav2_metric_vkitti_{encoder}"
        self.device = torch.device(device)
        self.input_size = int(input_size)
        self.net = DepthAnythingV2(**CONFIGS[encoder], max_depth=max_depth)
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net = self.net.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, img_rgb: np.ndarray,
                 intrinsics: Optional[Mapping[str, float]] = None) -> FMPrediction:
        check_image(img_rgb)
        check_intrinsics(intrinsics)
        if intrinsics is not None:
            raise ValueError("DA-V2 Metric takes no camera input (RGB-only mode only)")
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        depth = self.net.infer_image(bgr, self.input_size)
        return FMPrediction(depth=finish(depth, img_rgb.shape), inputs_used={"camera": None})
