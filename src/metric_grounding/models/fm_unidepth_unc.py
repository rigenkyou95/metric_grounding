"""UniDepthV2 with its uncertainty output and an optional ``resolution_level`` (V0, D-A20).

Same model, loading and call as :class:`~metric_grounding.models.fm_unidepth.UniDepthV2Model`
(the E1 / D-A16b wrapper, which is not changed): RGB uint8 tensor (3, H, W), ``camera = K`` or
``None``, ``out["depth"]`` as float32. In addition it returns

    sigma = log(out["confidence"])

UniDepthV2's ``confidence`` is ``exp(sigma)`` (decoder: ``exp(clip(logconfidence, -8, 8))``),
and sigma is trained to regress the absolute metric log-depth error ``|log Z - log Z*|``
(arXiv 2502.20110v2, Sec. III-E, Eq. 5). Larger sigma = larger expected error.

``resolution_level`` (0..9) sets the pixel bounds of UniDepth's internal resize; ``None`` keeps
the default bounds, as in E1 and D-A16b. DIMED / the MoGe-2 evaluation use 9 (E2-0).
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np
import torch

from metric_grounding.models.fm_base import (FMPrediction, PathLike, check_image,
                                             check_intrinsics, finish, intrinsics_matrix)
from metric_grounding.models.fm_unidepth import UniDepthV2Model


class UniDepthV2Uncertainty(UniDepthV2Model):
    name = "unidepth_v2_vitl"

    def __init__(self, snapshot_dir: PathLike, device: str = "cuda",
                 resolution_level: Optional[int] = None):
        super().__init__(snapshot_dir, device=device)
        self.resolution_level = resolution_level
        if resolution_level is not None:
            if not (isinstance(resolution_level, int) and 0 <= resolution_level < 10):
                raise ValueError("resolution_level must be an int in [0, 10)")
            self.net.resolution_level = resolution_level
        elif hasattr(self.net, "resolution_level"):
            raise RuntimeError("the network already has a resolution_level")

    @torch.inference_mode()
    def predict(self, img_rgb: np.ndarray,
                intrinsics: Optional[Mapping[str, float]] = None
                ) -> Tuple[FMPrediction, np.ndarray]:
        """(prediction exactly as the E1 wrapper without padding, sigma float32 (H, W))."""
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
        conf = out["confidence"][0, 0].float().cpu().numpy()
        if conf.shape != d.shape:
            raise RuntimeError("confidence and depth differ in shape")
        sigma = sigma_from_confidence(conf)
        K = out["intrinsics"][0].float().cpu().numpy()
        pred = FMPrediction(
            depth=finish(d, img_rgb.shape),
            inputs_used={"camera": "K" if camera is not None else None,
                         "resolution_level": self.resolution_level},
            extra={"pred_fx": float(K[0, 0]), "pred_fy": float(K[1, 1]),
                   "pred_cx": float(K[0, 2]), "pred_cy": float(K[1, 2])})
        return pred, sigma


def sigma_from_confidence(conf: np.ndarray) -> np.ndarray:
    """log of UniDepthV2's ``confidence`` (= exp(sigma)); non-positive values become NaN."""
    conf = np.asarray(conf, dtype=np.float32)
    out = np.full(conf.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(conf) & (conf > 0)
    out[ok] = np.log(conf[ok])
    return out
