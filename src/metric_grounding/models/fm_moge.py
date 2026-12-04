"""MoGe-2 ViT-L (official ``MoGeModel.infer``, v2).

Official defaults: ``resolution_level=9``, ``force_projection=True``, ``apply_mask=True``
(pixels the model masks out, e.g. sky, are returned as ``inf`` and counted as failures by
the evaluation), ``use_fp16=True``. Input: float32 RGB in [0, 1], (3, H, W).
The API accepts only the horizontal field of view; with intrinsics it receives
``fov_x = 2 * atan(W / (2 * fx))`` in degrees. MoGe assumes the principal point at the
image centre; the KITTI principal point (cx = 609.6 for W = 1242) is not used.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional

import numpy as np
import torch

from metric_grounding.models.fm_base import (FMPrediction, PathLike, add_third_party,
                                             check_image, check_intrinsics, finish)


class MoGe2Model:
    name = "moge2_vitl"

    def __init__(self, ckpt_path: PathLike, device: str = "cuda"):
        add_third_party("MoGe")
        from moge.model.v2 import MoGeModel  # noqa: WPS433

        self.device = torch.device(device)
        self.net = MoGeModel.from_pretrained(str(ckpt_path)).eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, img_rgb: np.ndarray,
                 intrinsics: Optional[Mapping[str, float]] = None) -> FMPrediction:
        check_image(img_rgb)
        check_intrinsics(intrinsics)
        w = img_rgb.shape[1]
        image = torch.tensor(img_rgb / 255.0, dtype=torch.float32,
                             device=self.device).permute(2, 0, 1)
        fov_x = None
        if intrinsics is not None:
            fov_x = math.degrees(2.0 * math.atan(w / (2.0 * intrinsics["fx"])))
        out = self.net.infer(image, fov_x=fov_x)
        K = out["intrinsics"].float().cpu().numpy()  # normalised (fractions of W, H)
        h = img_rgb.shape[0]
        return FMPrediction(
            depth=finish(out["depth"].float().cpu().numpy(), img_rgb.shape),
            inputs_used={"fov_x_deg": fov_x},
            extra={"pred_fx": float(K[0, 0] * w), "pred_fy": float(K[1, 1] * h),
                   "masked_pixels": int((~out["mask"]).sum().item())})
