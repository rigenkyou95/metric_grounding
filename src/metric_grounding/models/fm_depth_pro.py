"""Depth Pro (official ``create_model_and_transforms`` + ``DepthPro.infer``).

Official transform (ToTensor, Normalize(0.5, 0.5), cast to the model precision) on the
uint8 RGB image; ``infer`` resizes to 1536 x 1536 internally and back. With intrinsics it
receives ``f_px = fx``; RGB-only lets the model estimate the field of view. Output
``depth = 1 / clamp(inverse_depth, 1e-4, 1e4)``. Precision is float16 as in the official CLI
(``depth_pro/cli/run.py`` L41): in float32 the model does not fit in 12 GB and spills into
shared system memory (observed: > 8 min for one frame). It is recorded in ``inputs_used``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Optional

import numpy as np
import torch

from metric_grounding.models.fm_base import (FMPrediction, PathLike, add_third_party,
                                             check_image, check_intrinsics, finish)


class DepthProModel:
    name = "depth_pro"

    def __init__(self, ckpt_path: PathLike, device: str = "cuda",
                 precision: torch.dtype = torch.half):
        add_third_party("ml-depth-pro", "src")
        import depth_pro  # noqa: WPS433
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT  # noqa: WPS433

        self.device = torch.device(device)
        self.precision = precision
        config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(ckpt_path))
        self.net, self.transform = depth_pro.create_model_and_transforms(
            config=config, device=self.device, precision=precision)
        self.net.eval()

    @torch.inference_mode()
    def __call__(self, img_rgb: np.ndarray,
                 intrinsics: Optional[Mapping[str, float]] = None) -> FMPrediction:
        check_image(img_rgb)
        check_intrinsics(intrinsics)
        f_px = None if intrinsics is None else float(intrinsics["fx"])
        f_t = None if f_px is None else torch.tensor(f_px, dtype=torch.float32,
                                                     device=self.device)
        out = self.net.infer(self.transform(img_rgb), f_px=f_t)
        return FMPrediction(
            depth=finish(out["depth"].float().cpu().numpy(), img_rgb.shape),
            inputs_used={"f_px": f_px, "precision": str(self.precision)},
            extra={"pred_f_px": float(out["focallength_px"])})
