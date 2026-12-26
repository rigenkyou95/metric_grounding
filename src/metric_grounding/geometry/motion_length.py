"""motion1 (D-A39), estimation side: the travelled distance from the images and the calibrated camera height.

Two sources that read no ground truth:

- S1, near depth: every near track, with the road-scaled single-image depth of the reference frame, gives the length of
  the translation whose direction and rotation are already known from the images.
- S2, road plane: for one 0.5 s segment, road tracks are triangulated with a unit translation and a plane is fitted. Its
  distance is ``height / length``, so ``length = height / distance``. No depth model is used.

Conventions as ``geometry/motion_rotation.py``: ``R`` maps past-camera to reference-camera coordinates, ``c`` is the past
camera centre in the reference frame; here ``c`` is a unit vector.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .motion_rotation import bearings, sampson_px
from .plane import normal_from_pitch_roll
from .plane_estimates import frame_seed, lmeds_plane


def causal_median(ranks: Sequence[int], values: Sequence[float], rank: int, span: int, min_share: float) -> float:
    """Median of the finite positive values of the frames ``rank - span .. rank``; NaN if fewer than ``min_share`` of
    those span + 1 frames have one. Later frames are never used."""
    r, v = np.asarray(ranks), np.asarray(values, dtype=np.float64)
    v = v[(r <= rank) & (r >= rank - span)]
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if v.size >= max(1, math.ceil(min_share * (span + 1))) else float("nan")


def track_lengths(z_ref: np.ndarray, f_ref: np.ndarray, f_past: np.ndarray, R: np.ndarray, c: np.ndarray, focal: float,
                  match_sigma_px: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per track: the length L with ``z f_ref - L c`` on the past ray (least squares), and its relative error for an
    image error of ``match_sigma_px``."""
    X, a = z_ref[:, None] * f_ref, f_past @ R.T
    p, q = np.cross(a, X), np.cross(a, np.broadcast_to(c, a.shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        L = (p * q).sum(1) / (q * q).sum(1)
        P, d = (X - L[:, None] * c) @ R, -(np.asarray(c) @ R)                 # point and its change with L, past frame
        du, dv = (d[0] * P[:, 2] - P[:, 0] * d[2]) / P[:, 2] ** 2, (d[1] * P[:, 2] - P[:, 1] * d[2]) / P[:, 2] ** 2
        rel = match_sigma_px / (focal * np.hypot(du, dv) * np.abs(L))
    return L, rel


def near_length(p_ref: np.ndarray, p_past: np.ndarray, z_ref: np.ndarray, intr: Mapping[str, float], R: np.ndarray, c: np.ndarray,
                z_range: Sequence[float], inlier_px: float, match_sigma_px: float, max_rel: float, min_tracks: int) -> Tuple[float, int]:
    """S1 for one past image: (median length over the near inlier tracks, number of tracks); NaN with too few."""
    fr, fp, focal = bearings(p_ref, intr), bearings(p_past, intr), 0.5 * (intr["fx"] + intr["fy"])
    z = np.asarray(z_ref, dtype=np.float64)
    ok = np.isfinite(z) & (z >= z_range[0]) & (z <= z_range[1])
    ok &= np.abs(sampson_px(R, c, fr, fp, focal)) <= inlier_px
    if not ok.any():
        return float("nan"), 0
    L, rel = track_lengths(z[ok], fr[ok], fp[ok], R, c, focal, match_sigma_px)
    L = L[np.isfinite(L) & (rel <= max_rel)] # negative lengths stay in: dropping them would bias the median
    return (float(np.median(L)) if L.size >= min_tracks else float("nan")), int(L.size)


def triangulate_unit(f_ref: np.ndarray, f_past: np.ndarray, R: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Points in the reference frame in units of the translation length (least squares on the past ray)."""
    a = f_past @ R.T
    p, q = np.cross(a, np.broadcast_to(c, a.shape)), np.cross(a, f_ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((p * q).sum(1) / (q * q).sum(1))[:, None] * f_ref


def plane_depth(p: np.ndarray, intr: Mapping[str, float], pitch: float, roll: float, height: float) -> np.ndarray:
    """Depth at which the rays of pixels ``p`` meet the calibrated road plane; inf at or above the horizon."""
    d = bearings(p, intr) @ normal_from_pitch_roll(pitch, roll)
    return np.where(d > 1e-6, height / np.maximum(d, 1e-6), np.inf)


def segment_road_ratio(p_ref: np.ndarray, p_past: np.ndarray, intr: Mapping[str, float], R: np.ndarray, c: np.ndarray, n_cal: np.ndarray,
                       inlier_px: float, min_points: int, samples: int, max_normal_diff_deg: float, seed: int, frame_id: str) -> Dict[str, object]:
    """S2 for one segment: ``ratio`` = length / camera height from tracked road points, or a ``reason``."""
    out: Dict[str, object] = {"ratio": float("nan"), "points": 0, "inliers": 0, "normal_diff_deg": float("nan"), "reason": ""}
    fr, fp = bearings(p_ref, intr), bearings(p_past, intr)
    if len(fr):
        X = triangulate_unit(fr, fp, R, c)
        ok = (np.abs(sampson_px(R, c, fr, fp, 0.5 * (intr["fx"] + intr["fy"]))) <= inlier_px) & np.isfinite(X).all(1) & (X[:, 2] > 0)
        X = X[ok]
        out["points"] = len(X)
    if out["points"] < min_points:
        return out | {"reason": "too_few_points"}
    res = lmeds_plane(X, frame_seed(seed, frame_id), samples)
    if not res["valid"]:
        return out | {"reason": str(res["reason"])}
    out |= {"inliers": int(res["inliers"]), "normal_diff_deg": float(np.degrees(np.arccos(np.clip(res["n"] @ n_cal, -1, 1))))}
    if out["inliers"] < min_points:
        return out | {"reason": "too_few_inliers"}
    if out["normal_diff_deg"] > max_normal_diff_deg:
        return out | {"reason": "normal"}
    return out | {"ratio": float(1.0 / res["c"]), "reason": "ok"}


def chain_segments(segs: Sequence[Mapping], max_filled: int) -> Optional[List[float]]:
    """Distances (in camera heights) from the reference camera to the end of every segment, newest segment first.

    Every segment has ``R``, ``c`` (unit; None if not estimated) and ``ratio``. At most ``max_filled`` failed segments
    take ratio, rotation and direction of the nearest good one (mean ratio of two equally near ones); otherwise None."""
    good = [i for i, s in enumerate(segs) if s["R"] is not None and np.isfinite(s["ratio"])]
    if not good or len(segs) - len(good) > max_filled:
        return None
    Rw, x, out = np.eye(3), np.zeros(3), []
    for i, s in enumerate(segs):
        d = min(abs(g - i) for g in good)
        near = [segs[g] for g in good if abs(g - i) == d]
        m = s if s["R"] is not None else near[0]
        x = x + Rw @ np.asarray(m["c"]) * float(np.mean([g["ratio"] for g in near]))
        Rw = Rw @ m["R"]
        out.append(float(np.linalg.norm(x)))
    return out


def fit_lengths(offsets: Sequence[int], L: Sequence[float], min_offsets: int) -> Optional[np.ndarray]:
    """Lengths of all ``offsets`` from a robust quadratic through the origin (constant acceleration), relative
    residuals, least absolute deviations by reweighting. None with too few valid lengths or a fit that is not growing."""
    t, y = np.asarray(offsets, dtype=np.float64), np.asarray(L, dtype=np.float64)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < min_offsets:
        return None
    A, w = np.stack([t, t * t / 10.0], 1), np.ones(int(ok.sum()))
    B = A[ok] / y[ok, None]
    for _ in range(50):
        s = np.sqrt(w)
        q = np.linalg.lstsq(B * s[:, None], s, rcond=None)[0]
        w = 1.0 / np.maximum(np.abs(B @ q - 1.0), 1e-3)
    f = A @ q
    return f if f[0] > 0 and (np.diff(f) > 0).all() else None


def combine(s1: Optional[np.ndarray], s2: Optional[np.ndarray], source: str) -> Optional[np.ndarray]:
    """Lengths of one tuning setting: ``S1``, ``S2`` or ``GM`` (geometric mean; the one that exists if only one does)."""
    if source == "S1":
        return s1
    if source == "S2":
        return s2
    if source != "GM":
        raise ValueError(source)
    return np.sqrt(s1 * s2) if s1 is not None and s2 is not None else (s1 if s2 is None else s2)


def check_value(s1: Optional[np.ndarray], s2: Optional[np.ndarray]) -> float:
    """|ln(S1 / S2)| at the farthest image; NaN (no output) if one of them failed."""
    return float("nan") if s1 is None or s2 is None else float(abs(np.log(s1[-1] / s2[-1])))
