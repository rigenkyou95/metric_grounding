"""Common field of view of the alpha' pre-check (plan ``docs/alpha/alpha_precheck_plan.md`` v2, Section 3).

A crop-resolution map is brought back to the original image grid by nearest-neighbour lookup: an original pixel
takes the value of the crop pixel whose square contains its centre (``CropGeometry.to_crop`` convention), NaN when
that centre falls outside the crop. The ROI is the set of original pixels whose centre falls inside the crop; the
method side (depth NaN outside the ROI) and the evaluation side (LiDAR pixels restricted to the ROI) use the same
rule.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .zp_crop import CropGeometry


def crop_index(u: np.ndarray, v: np.ndarray, g: CropGeometry) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop pixel (col, row) containing the centres of original pixels (u, v), and ``inside``.

    A crop pixel j covers crop coordinates [j - 0.5, j + 0.5); ``inside`` = the centre lies in
    [-0.5, out - 0.5) on both axes. Indices are -1 where not inside.
    """
    cu, cv = g.to_crop(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    iu = np.floor(cu + 0.5).astype(np.int64)
    iv = np.floor(cv + 0.5).astype(np.int64)
    inside = (iu >= 0) & (iu < g.out_w) & (iv >= 0) & (iv < g.out_h)
    return np.where(inside, iu, -1), np.where(inside, iv, -1), inside


def roi_mask(g: CropGeometry) -> np.ndarray:
    """Boolean (h, w) mask of original pixels whose centre lies inside the crop."""
    vv, uu = np.mgrid[0:g.h, 0:g.w]
    return crop_index(uu, vv, g)[2]


def canvas_nearest(small: np.ndarray, g: CropGeometry) -> np.ndarray:
    """Crop-resolution map (out_h, out_w) -> original (h, w) grid by nearest neighbour, NaN outside the ROI."""
    if small.shape != (g.out_h, g.out_w):
        raise ValueError(f"map {small.shape} != ({g.out_h}, {g.out_w})")
    vv, uu = np.mgrid[0:g.h, 0:g.w]
    iu, iv, inside = crop_index(uu, vv, g)
    out = np.full((g.h, g.w), np.nan, dtype=np.float32)
    out[inside] = small[iv[inside], iu[inside]].astype(np.float32)
    return out


def mask_outside_roi(depth: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Copy of an original-resolution depth map with NaN outside the ROI (for the comparison backbone)."""
    if depth.shape != roi.shape:
        raise ValueError(f"depth {depth.shape} != roi {roi.shape}")
    out = np.asarray(depth, dtype=np.float32).copy()
    out[~roi] = np.nan
    return out
