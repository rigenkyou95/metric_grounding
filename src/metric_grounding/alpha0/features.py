"""Method-side features of the alpha'-0 head (plan ``docs/alpha/alpha0_plan.md`` v2.1, Section 2.2).

Branch B (high-resolution corridor summary, original image grid) and the patch-level geometry of branch A (token
grid). Points come from the FM depth back-projected with the camera intrinsics; heights are above the frame's road
plane (``verify/x0_corridor`` conventions: X right, Y down, Z forward; h = c - n . X, positive above the road).
BtA-style aggregators of the FM confidence (arXiv 2603.29941, Section 3.1 and Appendix B) on U = 1 / conf:
- QFR: mean of U over the top q_FG fraction of corridor pixels, q_FG = share of corridor pixels at obstacle height
  (h in [h_min, h_max]), at least ``min_fraction``;
- EDS: spatial mass ratio sum(U * W) / sum(U) over the corridor pixels, W = share of pixels in the 3 x 3 window whose
  gradient magnitude of U (central differences; the paper names no operator) exceeds tau = 0.2.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

PROFILE_BANDS = ("main", "left", "right")
B_SCALARS = ("log_d_hat", "log_d_hat_road", "empty", "log_h_ratio", "f1_valid", "log1p_window_px",
             "window_conf_med", "window_conf_missing", "roi_conf_med", "qfr", "eds")
TOKGEO = ("x_mean", "h_mean", "log_z_mean", "conf_mean", "conf_min", "in_corridor", "road_in_lane", "valid")


def profile_edges(z_lo_m: float, z_hi_m: float, bin_m: float) -> np.ndarray:
    n = int(round((z_hi_m - z_lo_m) / bin_m))
    return z_lo_m + bin_m * np.arange(n + 1)


def band_profiles(X: np.ndarray, h: np.ndarray, half_width: float, buffer: Sequence[float], h_min: float,
                  h_max: float, edges: np.ndarray, a_min: float) -> Dict[str, np.ndarray]:
    """Per band, the number of FM points at obstacle height in each Z bin divided by a_min (X0 area floor).
    Bands: main |X| <= half_width; left -b1 <= X < -b0; right b0 < X <= b1 (b = buffer). Bins [e_i, e_i+1),
    the last one closed."""
    x, z = X[:, 0], X[:, 2]
    hm = (h >= h_min) & (h <= h_max)
    b0, b1 = float(buffer[0]), float(buffer[1])
    sel = {"main": np.abs(x) <= half_width, "left": (x >= -b1) & (x < -b0), "right": (x > b0) & (x <= b1)}
    out = {}
    for k, m in sel.items():
        zz = z[m & hm]
        idx = np.searchsorted(edges, zz, side="right") - 1
        idx[zz == edges[-1]] = len(edges) - 2
        ok = (idx >= 0) & (idx < len(edges) - 1)
        out[k] = np.bincount(idx[ok], minlength=len(edges) - 1).astype(np.float64) / float(a_min)
    return out


def corridor_pixels(X: np.ndarray, h: np.ndarray, half_width: float, z_min: float, z_max: float,
                    h_max: float) -> np.ndarray:
    """Corridor region of the image for confidence aggregation: |X| <= hw, Z in [z_min, z_max], h <= h_max
    (road surface included)."""
    return (np.abs(X[:, 0]) <= half_width) & (X[:, 2] >= z_min) & (X[:, 2] <= z_max) & (h <= h_max)


def qfr(u: np.ndarray, fg_fraction: float, min_fraction: float) -> float:
    u = np.asarray(u, dtype=np.float64)
    if u.size == 0:
        return float("nan")
    q = max(float(fg_fraction), float(min_fraction))
    k = max(1, int(math.ceil(q * u.size)))
    return float(np.mean(np.sort(u)[-k:]))


def eds_smr(U: np.ndarray, region: np.ndarray, tau: float, window: int = 3) -> float:
    """Spatial mass ratio of the edge-density measure over ``region`` (boolean map); NaN-safe (NaN -> 0 mass)."""
    U = np.where(np.isfinite(U), U, 0.0).astype(np.float64)
    gy, gx = np.gradient(U)
    E = (np.hypot(gx, gy) > tau).astype(np.float64)
    r = window // 2
    P = np.pad(E, r, mode="constant")
    W = np.zeros_like(E)
    for dy in range(window):
        for dx in range(window):
            W += P[dy:dy + E.shape[0], dx:dx + E.shape[1]]
    W /= window * window
    u = U[region]
    s = u.sum()
    return float((u * W[region]).sum() / s) if s > 0 else float("nan")


def backproject_grid(depth: np.ndarray, intr: Mapping[str, float]) -> np.ndarray:
    """(H, W, 3) camera points of a depth map (NaN where the depth is not finite positive)."""
    Hh, Ww = depth.shape
    v, u = np.mgrid[0:Hh, 0:Ww].astype(np.float64)
    z = np.where(np.isfinite(depth) & (depth > 0), depth.astype(np.float64), np.nan)
    return np.stack([(u - intr["cx"]) / intr["fx"] * z, (v - intr["cy"]) / intr["fy"] * z, z], axis=-1)


def token_geometry(depth: np.ndarray, conf: np.ndarray, intr: Mapping[str, float], plane: Tuple[np.ndarray, float],
                   patch: int, half_width: float, z_min: float, z_max: float, h_min: float, h_max: float) -> np.ndarray:
    """(h_t, w_t, 8) patch statistics on the crop grid (crop size = multiple of ``patch``), columns ``TOKGEO``."""
    Hh, Ww = depth.shape
    if Hh % patch or Ww % patch:
        raise ValueError("crop size must be a multiple of the patch size")
    P = backproject_grid(depth, intr)
    n, c = plane
    h = float(c) - P @ np.asarray(n, dtype=np.float64)
    valid = np.isfinite(P[..., 2])
    ht, wt = Hh // patch, Ww // patch

    def pool(a, fn, fill=0.0):
        b = a.reshape(ht, patch, wt, patch).transpose(0, 2, 1, 3).reshape(ht, wt, patch * patch)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = fn(b, axis=-1)
        return np.where(np.isfinite(r), r, fill)

    x, z = P[..., 0], P[..., 2]
    inc = valid & (np.abs(x) <= half_width) & (z >= z_min) & (z <= z_max)
    cor = inc & (h >= h_min) & (h <= h_max)
    road = inc & (h < h_min)
    cf = conf.astype(np.float64)
    out = np.stack([pool(x, np.nanmean), pool(h, np.nanmean), pool(np.log(z), np.nanmean),
                    pool(np.log(np.where(valid, cf, np.nan)), np.nanmean),
                    pool(np.log(np.where(valid, cf, np.nan)), np.nanmin),
                    pool(cor.astype(np.float64), np.mean), pool(road.astype(np.float64), np.mean),
                    pool(valid.astype(np.float64), np.mean)], axis=-1)
    return out.astype(np.float32)


def branch_b_vector(s: Mapping[str, float], profiles: Mapping[str, np.ndarray]) -> np.ndarray:
    """Fixed-order branch-B input: ``B_SCALARS`` then log1p of the three band profiles."""
    head = [float(s[k]) for k in B_SCALARS]
    return np.concatenate([np.asarray(head, dtype=np.float64)]
                          + [np.log1p(np.asarray(profiles[b], dtype=np.float64)) for b in PROFILE_BANDS]
                          ).astype(np.float32)
