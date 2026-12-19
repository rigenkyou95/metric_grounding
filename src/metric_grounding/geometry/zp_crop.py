"""Resize + centre crop for the Zp pre-check (plan ``docs/z/zp_plan.md`` v2, Sections 2.1 and 2.3).

The model input is the original image resized by (sx, sy) and centre-cropped to (out_w, out_h). Pixel centres
follow the continuous convention ``u_resized = (u + 0.5) * sx - 0.5`` (OpenCV ``resize``), so a pixel u of the
original image lands at ``u' = (u + 0.5) * sx - 0.5 - ox`` in the crop, where ox is the left crop offset in
resized pixels. The same map gives the intrinsics of the crop and the back-projection of a crop-resolution map
onto the original image grid (``to_canvas``); pixels outside the crop are NaN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class CropGeometry:
    """Original size (w, h), resized size (rw, rh), crop offsets (ox, oy) in resized pixels, output size."""

    w: int
    h: int
    rw: int
    rh: int
    ox: int
    oy: int
    out_w: int
    out_h: int

    @property
    def sx(self) -> float:
        return self.rw / self.w

    @property
    def sy(self) -> float:
        return self.rh / self.h

    def to_crop(self, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Original pixel coordinates -> crop pixel coordinates."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        return (u + 0.5) * self.sx - 0.5 - self.ox, (v + 0.5) * self.sy - 0.5 - self.oy

    def box(self) -> Tuple[float, float, float, float]:
        """Crop window in original pixel-edge coordinates: (u_lo, v_lo, u_hi, v_hi)."""
        return (self.ox / self.sx, self.oy / self.sy, (self.ox + self.out_w) / self.sx,
                (self.oy + self.out_h) / self.sy)


def crop_geometry(w: int, h: int, out_w: int, out_h: int) -> CropGeometry:
    """Smallest uniform resize that covers (out_w, out_h), then a centre crop (offsets floor-halved)."""
    if min(w, h, out_w, out_h) <= 0:
        raise ValueError("sizes must be positive")
    s = max(out_w / w, out_h / h)
    rw, rh = max(out_w, int(round(w * s))), max(out_h, int(round(h * s)))
    return CropGeometry(w, h, rw, rh, (rw - out_w) // 2, (rh - out_h) // 2, out_w, out_h)


def crop_intrinsics(intr: Mapping[str, float], g: CropGeometry) -> Dict[str, float]:
    """Pinhole intrinsics of the crop (same pixel-centre convention as ``CropGeometry.to_crop``)."""
    cu, cv = g.to_crop(np.array(intr["cx"]), np.array(intr["cy"]))
    return {"fx": float(intr["fx"]) * g.sx, "fy": float(intr["fy"]) * g.sy, "cx": float(cu), "cy": float(cv)}


def crop_image(img: np.ndarray, g: CropGeometry) -> np.ndarray:
    """Resize (area interpolation when shrinking, linear otherwise) and centre-crop an (H, W, C) image."""
    import cv2

    if img.shape[:2] != (g.h, g.w):
        raise ValueError(f"image {img.shape[:2]} != ({g.h}, {g.w})")
    interp = cv2.INTER_AREA if g.rw < g.w else cv2.INTER_LINEAR
    r = cv2.resize(img, (g.rw, g.rh), interpolation=interp)
    return np.ascontiguousarray(r[g.oy:g.oy + g.out_h, g.ox:g.ox + g.out_w])


def bilinear_nan(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample at float positions; NaN outside [0, W-1] x [0, H-1] or where a corner is not finite."""
    H, W = img.shape
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    out = np.full(u.shape, np.nan)
    ok = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    if not ok.any():
        return out
    uu, vv = u[ok], v[ok]
    u0 = np.minimum(np.floor(uu).astype(np.int64), max(W - 2, 0))
    v0 = np.minimum(np.floor(vv).astype(np.int64), max(H - 2, 0))
    u1, v1 = np.minimum(u0 + 1, W - 1), np.minimum(v0 + 1, H - 1)
    a, b = uu - u0, vv - v0
    f = img.astype(np.float64)
    val = ((1 - a) * (1 - b) * f[v0, u0] + a * (1 - b) * f[v0, u1] + (1 - a) * b * f[v1, u0]
           + a * b * f[v1, u1])
    out[ok] = val
    return out


def to_canvas(small: np.ndarray, g: CropGeometry) -> np.ndarray:
    """A crop-resolution map (out_h, out_w) resampled onto the original (h, w) grid, NaN outside the crop
    (user 2026-12-19: canvas of the original size, NaN outside the crop box, original mask and intrinsics)."""
    if small.shape != (g.out_h, g.out_w):
        raise ValueError(f"map {small.shape} != ({g.out_h}, {g.out_w})")
    vv, uu = np.mgrid[0:g.h, 0:g.w]
    cu, cv = g.to_crop(uu, vv)
    return bilinear_nan(small, cu, cv).astype(np.float32)
