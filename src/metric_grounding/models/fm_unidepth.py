"""UniDepthV2 ViT-L/14 (official ``UniDepthV2.infer``).

As the legacy baseline (``unidepthv2_baseline_verified/source_snapshot/unidepth_infer.py``):
``from_pretrained`` on the local Hugging Face snapshot (config.json + model.safetensors),
eval mode, default resolution bounds and bilinear interpolation, RGB uint8 tensor (3, H, W),
``out["depth"]`` (equal to the point-map Z component) as float32. With intrinsics, the full
pinhole ``K`` is passed as ``camera``; RGB-only passes ``camera=None``.

E1-4c control (``pad_rows``): rows filled with the ImageNet mean colour are added above and
below the image before ``infer``, so that after UniDepth's own normalisation they are 0, as
its internal padding is (``unidepthv2.py`` L294, up to float32 rounding); ``cy`` is shifted
by the top padding and the padded rows are removed from the output. ``full_image_padding``
returns the padding UniDepth itself would add to an image of a given size.
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np
import torch

from metric_grounding.models.fm_base import (FMPrediction, PathLike, add_third_party,
                                             check_image, check_intrinsics, finish,
                                             intrinsics_matrix)


class UniDepthV2Model:
    name = "unidepth_v2_vitl"

    def __init__(self, snapshot_dir: PathLike, device: str = "cuda"):
        add_third_party("UniDepth")
        from unidepth.models import UniDepthV2  # noqa: WPS433
        from unidepth.models.unidepthv2.unidepthv2 import get_paddings  # noqa: WPS433
        from unidepth.utils.constants import IMAGENET_DATASET_MEAN  # noqa: WPS433

        self._get_paddings = get_paddings
        self._mean = IMAGENET_DATASET_MEAN

        self.device = torch.device(device)
        self.net = UniDepthV2.from_pretrained(str(snapshot_dir), local_files_only=True)
        self.net = self.net.eval().to(self.device)
        if self.net.interpolation_mode != "bilinear":
            raise RuntimeError("unexpected interpolation mode")

    def full_image_padding(self, h: int, w: int) -> Tuple[int, int]:
        """(top, bottom) rows UniDepth's ``infer`` pads an (h, w) image with."""
        (left, right, top, bottom), _ = self._get_paddings(
            (h, w), self.net.shape_constraints["ratio_bounds"])
        if left or right:
            raise ValueError("expected vertical padding only")
        return int(top), int(bottom)

    @torch.inference_mode()
    def __call__(self, img_rgb: np.ndarray,
                 intrinsics: Optional[Mapping[str, float]] = None,
                 pad_rows: Optional[Tuple[int, int]] = None) -> FMPrediction:
        check_image(img_rgb)
        check_intrinsics(intrinsics)
        rgb = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1)
        top, bottom = pad_rows or (0, 0)
        if top or bottom:
            h, w = img_rgb.shape[:2]
            mean = torch.tensor(self._mean, dtype=torch.float32).view(3, 1, 1) * 255.0
            padded = mean.expand(3, h + top + bottom, w).clone()
            padded[:, top:top + h] = rgb.float()
            rgb = padded
        camera = None
        if intrinsics is not None:
            K_in = dict(intrinsics)
            K_in["cy"] = float(K_in["cy"]) + top
            camera = torch.from_numpy(intrinsics_matrix(K_in))
        out = self.net.infer(rgb, camera=camera)
        depth, points = out["depth"], out["points"]
        if not torch.equal(depth, points[:, -1:]):
            raise RuntimeError("depth is not the point-map Z component")
        d = depth[0, 0].float().cpu().numpy()
        if top or bottom:
            d = d[top:top + img_rgb.shape[0]]
        K = out["intrinsics"][0].float().cpu().numpy()
        return FMPrediction(
            depth=finish(d, img_rgb.shape),
            inputs_used={"camera": "K" if camera is not None else None,
                         **({"pad_rows": [top, bottom]} if (top or bottom) else {})},
            extra={"pred_fx": float(K[0, 0]), "pred_fy": float(K[1, 1]),
                   "pred_cx": float(K[0, 2]), "pred_cy": float(K[1, 2] - top)})
