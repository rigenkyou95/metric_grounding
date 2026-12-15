"""UniDepthV2 with its decoder ``depth_features`` and the input padding geometry (P1c, plan ``docs/p1/p1bc_plan.md`` 3.1).

Same model, loading and call as the E1 wrapper (:class:`~metric_grounding.models.fm_unidepth.UniDepthV2Model`, KITTI
runs 20261210-171550 / 172357) and the V0 / E3 wrapper (``fm_unidepth_unc``, DDAD runs) with the default resolution
bounds: RGB uint8 tensor (3, H, W), ``camera = K`` or ``None``, ``out["depth"]`` as float32 through ``finish``. Neither
wrapper is changed; the depth path here is the same code, and the P1c entry point checks it byte for byte (T0).

In addition it returns
- ``depth_features``: the decoder's ``proj_latents_16`` (``decoder.py`` L330-333, L449; ``unidepthv2.py`` L338), a
  (C, h, w) float32 map on the patch grid of the resized *padded* image; ``unidepthv2.py`` does not remove the padding
  from it (L297 pads with 0 after normalisation, L312-333 un-pad only the other outputs);
- the padding geometry of ``get_paddings`` (``unidepthv2.py`` L36-58): ``H``, ``W``, ``padded_H``, ``padded_W``,
  ``pad_top``, ``pad_left``.
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np
import torch

from metric_grounding.models.fm_base import (FMPrediction, PathLike, check_image, check_intrinsics, finish,
                                             intrinsics_matrix)
from metric_grounding.models.fm_unidepth import UniDepthV2Model


class UniDepthV2Features(UniDepthV2Model):
    name = "unidepth_v2_vitl"

    def __init__(self, snapshot_dir: PathLike, device: str = "cuda"):
        super().__init__(snapshot_dir, device=device)
        if hasattr(self.net, "resolution_level"):
            raise RuntimeError("the network already has a resolution_level; P1c uses the default bounds")

    def geometry(self, h: int, w: int) -> dict:
        (left, right, top, bottom), (ph, pw) = self._get_paddings((h, w), self.net.shape_constraints["ratio_bounds"])
        return {"H": int(h), "W": int(w), "padded_H": int(ph), "padded_W": int(pw), "pad_top": int(top),
                "pad_left": int(left), "pad_bottom": int(bottom), "pad_right": int(right)}

    @torch.inference_mode()
    def predict_features(self, img_rgb: np.ndarray, intrinsics: Optional[Mapping[str, float]] = None
                         ) -> Tuple[FMPrediction, np.ndarray, dict]:
        check_image(img_rgb)
        check_intrinsics(intrinsics)
        rgb = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1)
        camera = None
        if intrinsics is not None:
            camera = torch.from_numpy(intrinsics_matrix(dict(intrinsics)))
        out = self.net.infer(rgb, camera=camera)
        depth, points = out["depth"], out["points"]
        if not torch.equal(depth, points[:, -1:]):
            raise RuntimeError("depth is not the point-map Z component")
        d = depth[0, 0].float().cpu().numpy()
        feat = out["depth_features"]
        if feat.ndim != 4 or feat.shape[0] != 1:
            raise RuntimeError(f"unexpected depth_features shape {tuple(feat.shape)}")
        feat = feat[0].float().cpu().numpy()
        pred = FMPrediction(depth=finish(d, img_rgb.shape),
                            inputs_used={"camera": "K" if camera is not None else None, "resolution_level": None})
        return pred, feat, self.geometry(*img_rgb.shape[:2])
