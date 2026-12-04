"""UniDepthV2 ViT-L/14 (official ``UniDepthV2.infer``).

As the legacy baseline (``unidepthv2_baseline_verified/source_snapshot/unidepth_infer.py``):
``from_pretrained`` on the local Hugging Face snapshot (config.json + model.safetensors),
eval mode, default resolution bounds and bilinear interpolation, RGB uint8 tensor (3, H, W),
``out["depth"]`` (equal to the point-map Z component) as float32. With intrinsics, the full
pinhole ``K`` is passed as ``camera``; RGB-only passes ``camera=None``.
"""

from __future__ import annotations

from typing import Mapping, Optional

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

        self.device = torch.device(device)
        self.net = UniDepthV2.from_pretrained(str(snapshot_dir), local_files_only=True)
        self.net = self.net.eval().to(self.device)
        if self.net.interpolation_mode != "bilinear":
            raise RuntimeError("unexpected interpolation mode")

    @torch.inference_mode()
    def __call__(self, img_rgb: np.ndarray,
                 intrinsics: Optional[Mapping[str, float]] = None) -> FMPrediction:
        check_image(img_rgb)
        check_intrinsics(intrinsics)
        rgb = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1)
        camera = None
        if intrinsics is not None:
            camera = torch.from_numpy(intrinsics_matrix(intrinsics))
        out = self.net.infer(rgb, camera=camera)
        depth, points = out["depth"], out["points"]
        if not torch.equal(depth, points[:, -1:]):
            raise RuntimeError("depth is not the point-map Z component")
        K = out["intrinsics"][0].float().cpu().numpy()
        return FMPrediction(
            depth=finish(depth[0, 0].float().cpu().numpy(), img_rgb.shape),
            inputs_used={"camera": "K" if camera is not None else None},
            extra={"pred_fx": float(K[0, 0]), "pred_fy": float(K[1, 1]),
                   "pred_cx": float(K[0, 2]), "pred_cy": float(K[1, 2])})
