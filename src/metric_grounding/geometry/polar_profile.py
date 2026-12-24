"""Polar decision grid of stage M (plan ``docs/m/m0_plan.md`` v2, Section 3.1): angle bins and the path geometry.

Camera frame of CLAUDE.md Section 5 (+X right, +Y down, +Z forward). ``theta = atan2(X, Z)`` in degrees, positive to
the right, so an angle bin is a vertical strip of image columns; ``r = hypot(X, Z)`` in metres. Shared by the label
side and the method side; no ground truth is used here.

Paths are circular arcs through the camera, tangent to +Z, with curvature ``kappa`` (1/m, positive = to the right).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Sector:
    half_deg: float = 22.0
    bin_deg: float = 1.0
    r_min_m: float = 3.0
    r_max_m: float = 40.0
    window_m: float = 1.0
    h_min_m: float = 0.5
    h_max_m: float = 2.0

    @property
    def n_bins(self) -> int:
        n = 2.0 * self.half_deg / self.bin_deg
        if abs(n - round(n)) > 1e-9:
            raise ValueError("the sector is not a whole number of bins")
        return int(round(n))

    @property
    def centres_deg(self) -> np.ndarray:
        return -self.half_deg + self.bin_deg * (np.arange(self.n_bins) + 0.5)


def polar(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(theta_deg, r)`` of camera-frame points (N, 3)."""
    X = np.asarray(X, dtype=np.float64)
    return np.degrees(np.arctan2(X[:, 0], X[:, 2])), np.hypot(X[:, 0], X[:, 2])


def bin_index(theta_deg: np.ndarray, sec: Sector) -> np.ndarray:
    """Angle bin of each angle (lower edge inclusive, upper edge exclusive), -1 outside the sector."""
    i = np.floor((np.asarray(theta_deg, dtype=np.float64) + sec.half_deg) / sec.bin_deg).astype(np.int64)
    return np.where((i >= 0) & (i < sec.n_bins), i, -1)


def path_coords(x: np.ndarray, z: np.ndarray, kappa: float) -> Tuple[np.ndarray, np.ndarray]:
    """Arc length ``s`` along the path and signed lateral offset ``d`` (positive = right of the path)."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    if abs(kappa) < 1e-9:
        return z.copy(), x.copy()
    R, sg = 1.0 / abs(kappa), math.copysign(1.0, kappa)
    u = R - sg * x                                   # distance towards the camera side from the turning centre
    return R * np.arctan2(z, u), sg * (R - np.hypot(u, z))


def sector_exit_m(kappa: float, sec: Sector) -> float:
    """Arc length at which the centre line leaves the sector (the chord angle at arc length s is kappa s / 2)."""
    return float("inf") if abs(kappa) < 1e-9 else 2.0 * math.radians(sec.half_deg) / abs(kappa)


def fit_curvature(xz: np.ndarray, min_disp_m: float = 2.0) -> Tuple[float, bool]:
    """Least-squares curvature of future positions (K, 2) = (x, z) in the current camera frame: a point on an arc
    tangent to +Z satisfies 2 x = kappa (x^2 + z^2). ``(0, True)`` = straight fallback, when the farthest point is
    closer than ``min_disp_m``."""
    p = np.asarray(xz, dtype=np.float64).reshape(-1, 2)
    q = (p ** 2).sum(axis=1)
    if len(p) == 0 or math.sqrt(q.max()) < min_disp_m:
        return 0.0, True
    return float(2.0 * (p[:, 0] * q).sum() / (q ** 2).sum()), False


# ------------------------------------------------------------------------------------------- method side

@dataclass(frozen=True)
class PixelSupport:
    """Pixels a window needs: max(n_floor, fraction * N_exp(r)), N_exp = pixels of ONE angle bin covered by a 0.3 m x
    0.5 m target at range r, on at least ``min_rows`` image rows. Pixels are counted per bin, and a 1 deg bin is
    narrower than 0.3 m for r < 17.2 m, so the target width is cut at the bin width r * rad(bin_deg)."""
    n_floor: int = 4
    min_rows: int = 2
    fraction: float = 0.1
    target_w_m: float = 0.3
    target_h_m: float = 0.5

    def needed(self, r: np.ndarray, fx: float, fy: float, bin_deg: float) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        width = np.minimum(self.target_w_m, r * math.radians(bin_deg))
        return np.maximum(self.n_floor, self.fraction * fx * width * fy * self.target_h_m / r ** 2)


def scaled_plane(n: np.ndarray, c: float, h_cal: float, valid: bool, n_cal: np.ndarray, c_cal: float):
    """``(h_ratio, n, c)`` of the scaled frame (plan 4): depth times h_ratio = H_cal / c_F1 goes with the plane
    (n_F1, c_F1 * h_ratio = H_cal). Without a valid F1 plane: h_ratio = 1 and the calibration plane."""
    if not valid:
        return 1.0, np.asarray(n_cal, dtype=np.float64), float(c_cal)
    k = float(h_cal) / float(c)
    return k, np.asarray(n, dtype=np.float64), float(c) * k


def profile_from_points(X: np.ndarray, rows: np.ndarray, h: np.ndarray, fx: float, fy: float, sec: Sector,
                        sup: PixelSupport) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(r_hat, n, member)``: per bin the median range of the nearest supported window (inf = none), its number of
    pixels, and the bin index of every input point used (-1 = unused). A window starts at a point and is
    ``window_m`` long."""
    theta, r = polar(X)
    b = bin_index(theta, sec)
    use = (b >= 0) & (h >= sec.h_min_m) & (h <= sec.h_max_m) & (r >= sec.r_min_m) & (r <= sec.r_max_m)
    out, cnt, member = np.full(sec.n_bins, np.inf), np.zeros(sec.n_bins, np.int64), np.full(len(r), -1, np.int64)
    idx = np.flatnonzero(use)
    idx = idx[np.lexsort((r[idx], b[idx]))]
    lo = np.searchsorted(b[idx], np.arange(sec.n_bins), side="left")
    hi = np.searchsorted(b[idx], np.arange(sec.n_bins), side="right")
    for k in range(sec.n_bins):
        q = idx[lo[k]:hi[k]]
        if not q.size:
            continue
        e = np.searchsorted(r[q], r[q] + sec.window_m, side="left")
        for i in np.flatnonzero(e - np.arange(q.size) >= sup.needed(r[q], fx, fy, sec.bin_deg)):
            w = q[i:e[i]]
            if np.unique(rows[w]).size >= sup.min_rows:
                out[k], cnt[k], member[w] = float(np.median(r[w])), w.size, k
                break
    return out, cnt, member


def dilate(r_hat: np.ndarray, sec: Sector, margin_m: float = 0.2) -> np.ndarray:
    """r_dil(theta) = min{ r(theta') : r(theta') sin|theta - theta'| <= margin } on bin centres (plan 3.1); bins
    without a detection (inf) cast no shadow."""
    r = np.asarray(r_hat, dtype=np.float64)
    d = np.sin(np.radians(np.abs(sec.centres_deg[:, None] - sec.centres_deg[None, :])))
    with np.errstate(invalid="ignore"):
        cost = np.where(np.isfinite(r)[None, :], r[None, :] * d, np.inf)
    np.fill_diagonal(cost, 0.0)
    return np.where(cost <= margin_m, r[None, :], np.inf).min(axis=1)


def safe_range(r_dil: np.ndarray, lam: float, sec: Sector, reject: Optional[np.ndarray] = None) -> np.ndarray:
    """min(r_max, r_dil) exp(-lambda); rejected bins are set to r_min afterwards and do not spread."""
    s = np.minimum(sec.r_max_m, np.asarray(r_dil, dtype=np.float64)) * math.exp(-lam)
    return s if reject is None else np.where(np.asarray(reject, dtype=bool), sec.r_min_m, s)


@lru_cache(maxsize=64)
def _path_cells(kappa: float, sec: Sector, half_m: float, step_m: float):
    """``(end, s, bin, range)`` of the footprint samples along one arc (cached: the fan arcs repeat in every frame)."""
    end = min(sec.r_max_m, sector_exit_m(kappa, sec))
    s = np.arange(sec.r_min_m, end + 1e-9, step_m)
    d = np.linspace(-half_m, half_m, int(round(2 * half_m / step_m)) + 1)
    S, D = np.meshgrid(s, d, indexing="ij")
    if abs(kappa) < 1e-9:
        x, z = D, S
    else:
        R = 1.0 / kappa
        x, z = R - (R - D) * np.cos(S * kappa), (R - D) * np.sin(S * kappa)
    return end, s, bin_index(np.degrees(np.arctan2(x, z)), sec), np.hypot(x, z)


def cleared_on_path(bound: np.ndarray, kappa: float, sec: Sector, half_m: float = 1.0, step_m: float = 0.1) -> float:
    """Arc length declared passable: the footprint |d| <= half_m is moved along the arc from r_min on until one of its
    points inside the sector lies beyond the declared free range ``bound`` of its bin (UNDILATED shrunk profile; a
    rejected bin has bound r_min). Cut at r_max and where the centre line leaves the sector."""
    end, s, b, r = _path_cells(float(kappa), sec, half_m, step_m)
    if s.size == 0:
        return end
    lim = np.where(b >= 0, np.asarray(bound, dtype=np.float64)[np.maximum(b, 0)], np.inf)
    lim = np.where(lim >= sec.r_max_m, np.inf, lim)
    bad = np.flatnonzero((r > lim).any(axis=1))
    return end if not bad.size else float(max(sec.r_min_m, s[bad[0]] - step_m))
