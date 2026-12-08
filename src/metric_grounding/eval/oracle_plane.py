"""O2 ``oracle_frame_plane``: per-frame road plane from LiDAR (Blueprint A; analysis only).

Evaluation-side code: it reads LiDAR and must never be used inside an estimation method.

Frame: the rectified image_02 camera frame (+X right, +Y down, +Z forward), the frame of the
image pixels, so ``u = fx X/Z + cx`` with the intrinsics of ``P_rect_02``. A Velodyne point
``x`` maps to ``X2 = R_rect_00 (R x + T) + t2`` with ``t2 = K^-1 P_rect_02[:, 3]`` (the
translation of image_02 relative to the rectified cam0 frame; ``t2_z`` is about 3 mm).
The legacy_v1 camera-Z used by E1-6b is the rectified **cam0** Z, i.e. ``Z2 - t2_z``.

Plane model (``geometry/plane.py``): ``n^T X = H``, ``n`` the unit normal pointing from the
camera to the road (``n_y > 0``), parametrized by pitch phi and roll psi:
``n = (sin psi cos phi, cos psi cos phi, sin phi)``.

Fit (all constants come from the protocol config; none is tuned on test data):
1. Region of interest: points in front of the camera that project inside the image, with
   ``z_min <= Z <= z_max`` and ``|X| <= x_half_width`` (a corridor around the ego path);
   optionally only points whose pixel (rounded as legacy_v1) lies in a given road mask.
2. RANSAC over 3-point hypotheses, drawn with a generator seeded per frame. A hypothesis is
   admissible if its normal is within ``max_tilt_deg`` of +Y and ``h_min <= H <= h_max``.
   Score = number of points with orthogonal residual ``< ransac_threshold``; ties go to the
   earlier hypothesis.
3. Refinement: ``refine_iterations`` rounds of an orthogonal least-squares (PCA) fit on the
   points with residual ``< refine_threshold`` from the current plane.
4. Formal covariance of (phi, psi, H): ``sigma^2 (J^T J)^-1`` with ``sigma`` the RMS residual
   of the final inliers. It ignores correlated LiDAR errors and is reported as "formal".
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from metric_grounding.data.kitti_calib import KittiCalib
from metric_grounding.geometry.plane import normal_jacobian, pitch_roll_from_normal


@dataclass(frozen=True)
class PlaneFitConfig:
    z_min: float = 8.0
    z_max: float = 40.0
    x_half_width: float = 4.0
    ransac_iterations: int = 500
    ransac_threshold: float = 0.05
    refine_threshold: float = 0.08
    refine_iterations: int = 5
    max_tilt_deg: float = 15.0
    h_min: float = 1.3
    h_max: float = 2.1
    min_inliers: int = 200
    seed: int = 0

    @classmethod
    def from_dict(cls, d: Dict) -> "PlaneFitConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown plane-fit keys: {sorted(unknown)}")
        return cls(**d)


def cam2_offset(calib: KittiCalib) -> np.ndarray:
    """``t2 = K^-1 P_rect_02[:, 3]`` (metres)."""
    P = calib.P_rect_02
    return np.linalg.solve(P[:, :3], P[:, 3])


def velodyne_to_cam2(points: np.ndarray, calib: KittiCalib) -> np.ndarray:
    """(N, 3) float64 coordinates in the rectified image_02 frame."""
    x = np.asarray(points, dtype=np.float64)[:, :3]
    cam0 = (calib.R_rect_00 @ (calib.R_velo_to_cam @ x.T + calib.T_velo_to_cam[:, None])).T
    return cam0 + cam2_offset(calib)[None, :]


def select_roi(X: np.ndarray, calib: KittiCalib, im_shape: Tuple[int, int],
               cfg: PlaneFitConfig, road_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Boolean selector of the region-of-interest points (see module docstring, step 1)."""
    K = calib.P_rect_02[:, :3]
    h, w = int(im_shape[0]), int(im_shape[1])
    Z = X[:, 2]
    ok = np.isfinite(X).all(axis=1) & (Z > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * X[:, 0] / Z + K[0, 2]
        v = K[1, 1] * X[:, 1] / Z + K[1, 2]
    ur, vr = np.round(u), np.round(v)
    ok &= (ur >= 0) & (ur < w) & (vr >= 0) & (vr < h)
    ok &= (Z >= cfg.z_min) & (Z <= cfg.z_max) & (np.abs(X[:, 0]) <= cfg.x_half_width)
    if road_mask is not None:
        if road_mask.shape != (h, w):
            raise ValueError(f"road mask shape {road_mask.shape} != image shape {(h, w)}")
        idx = np.flatnonzero(ok)
        keep = road_mask[vr[idx].astype(np.int64), ur[idx].astype(np.int64)] > 0
        ok[idx[~keep]] = False
    return ok


def frame_seed(seed: int, frame_id: str) -> np.random.Generator:
    """Generator that depends only on (seed, frame id), not on processing order."""
    return np.random.default_rng([int(seed), zlib.crc32(frame_id.encode("utf-8"))])


def _orient(n: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Flip normals (rows) so that n_y > 0; d follows."""
    s = np.where(n[:, 1] < 0, -1.0, 1.0)
    return n * s[:, None], d * s


def _pca_plane(P: np.ndarray) -> Tuple[np.ndarray, float]:
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    if n[1] < 0:
        n = -n
    return n, float(n @ c)


def fit_road_plane(X: np.ndarray, cfg: PlaneFitConfig,
                   rng: np.random.Generator) -> Dict[str, object]:
    """Fit ``n^T X = H`` to ROI points X (N, 3). Returns a dict with ``status``."""
    X = np.asarray(X, dtype=np.float64)
    n_pts = X.shape[0]
    out: Dict[str, object] = {"n_roi": int(n_pts)}
    if n_pts < max(3, cfg.min_inliers):
        out["status"] = "too_few_roi_points"
        return out

    idx = np.stack([rng.choice(n_pts, size=3, replace=False)
                    for _ in range(cfg.ransac_iterations)])
    p0, p1, p2 = X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    length = np.linalg.norm(nrm, axis=1)
    good = length > 1e-9
    nrm = np.where(good[:, None], nrm / np.where(good, length, 1.0)[:, None], 0.0)
    d = np.einsum("ij,ij->i", nrm, p0)
    nrm, d = _orient(nrm, d)
    cos_tilt = math.cos(math.radians(cfg.max_tilt_deg))
    good &= (nrm[:, 1] >= cos_tilt) & (d >= cfg.h_min) & (d <= cfg.h_max)
    if not good.any():
        out["status"] = "no_admissible_hypothesis"
        return out
    resid = np.abs(nrm[good] @ X.T - d[good][:, None])
    counts = (resid < cfg.ransac_threshold).sum(axis=1)
    best = int(np.argmax(counts))  # first maximum
    n_best, h_best = nrm[good][best], float(d[good][best])
    out["ransac_inliers"] = int(counts[best])

    n, H = n_best, h_best
    for _ in range(cfg.refine_iterations):
        sel = np.abs(X @ n - H) < cfg.refine_threshold
        if sel.sum() < max(3, cfg.min_inliers):
            out["status"] = "too_few_inliers"
            out["n_inliers"] = int(sel.sum())
            return out
        n, H = _pca_plane(X[sel])
    sel = np.abs(X @ n - H) < cfg.refine_threshold
    n_in = int(sel.sum())
    out["n_inliers"] = n_in
    if n_in < cfg.min_inliers:
        out["status"] = "too_few_inliers"
        return out
    pitch, roll = pitch_roll_from_normal(n)
    if not (n[1] >= cos_tilt and cfg.h_min <= H <= cfg.h_max):
        out["status"] = "refined_plane_out_of_range"
        out.update(H=H, pitch_deg=math.degrees(pitch), roll_deg=math.degrees(roll))
        return out

    r = X[sel] @ n - H
    sigma = float(np.sqrt(np.mean(r ** 2)))
    J = np.column_stack([X[sel] @ normal_jacobian(pitch, roll), -np.ones(n_in)])
    cov = sigma ** 2 * np.linalg.inv(J.T @ J)
    out.update(status="ok", H=float(H), pitch_deg=math.degrees(pitch),
               roll_deg=math.degrees(roll), nx=float(n[0]), ny=float(n[1]), nz=float(n[2]),
               rms_m=sigma, inlier_frac=n_in / n_pts,
               std_pitch_deg=math.degrees(math.sqrt(cov[0, 0])),
               std_roll_deg=math.degrees(math.sqrt(cov[1, 1])),
               std_H_m=math.sqrt(cov[2, 2]),
               z_inlier_median=float(np.median(X[sel, 2])))
    return out


def oracle_frame_plane(points_velo: np.ndarray, calib: KittiCalib, im_shape: Tuple[int, int],
                       cfg: PlaneFitConfig, frame_id: str,
                       road_mask: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Velodyne scan -> plane fit dict for one frame (deterministic per frame id)."""
    X = velodyne_to_cam2(points_velo, calib)
    roi = select_roi(X, calib, im_shape, cfg, road_mask)
    return fit_road_plane(X[roi], cfg, frame_seed(cfg.seed, frame_id))
