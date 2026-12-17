"""X0 evaluation-side helpers (plan ``docs/x0/x0_precheck_plan.md`` v3, Sections 2.3, 3.1, 3.4, 4-6). Uses GT.

The corridor / near-distance functions are shared with the method side (``verify/x0_corridor.py``).
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..geometry.plane_estimates import frame_seed, lmeds_plane
from ..verify.x0_corridor import Corridor, Support, heights_above_plane, in_corridor, robust_near

SPLIT_CLASSES = ("in_corridor_far", "lateral_out", "vertical_out", "other")


def kitti_velo_to_cam2(velo: np.ndarray, calib) -> np.ndarray:
    """Velodyne points (N, >= 3) in the camera frame of ``image_02``: X0 = R_rect (R X_v + T) is the rectified
    cam0 frame; ``P_rect_02 = K [I | K^-1 p4]``, so the image_02 centre frame is X2 = X0 + K^-1 p4."""
    P = np.asarray(calib.P_rect_02, dtype=np.float64)
    K = P[:, :3]
    X = np.asarray(velo, dtype=np.float64)[:, :3]
    X0 = (X @ np.asarray(calib.R_velo_to_cam, dtype=np.float64).T + np.asarray(calib.T_velo_to_cam).ravel())
    X0 = X0 @ np.asarray(calib.R_rect_00, dtype=np.float64).T
    return X0 + np.linalg.solve(K, P[:, 3])


def ddad_lidar_to_cam(points: np.ndarray, T_world_lidar: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
    """DDAD LiDAR points in the camera frame, X_C = T_CW T_WL X_L (as ``data/ddad.project_lidar_dgp``)."""
    X = np.asarray(points, dtype=np.float64)[:, :3]
    Xw = X @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
    T_cw = np.linalg.inv(T_world_cam)
    return Xw @ T_cw[:3, :3].T + T_cw[:3, 3]


def lidar_near(X: np.ndarray, intr: Mapping[str, float], shape: Tuple[int, int], plane: Tuple[np.ndarray, float],
               cor: Corridor, sup: Support) -> Dict[str, object]:
    """d* (plan 3.1): LiDAR points in the field of view, corridor with the evaluation plane, robust near
    distance; P* = the (row, col) of the window points. NaN = corridor empty."""
    rows, cols, inside = lidar_to_image(X, intr, shape)
    Xi, rows, cols = np.asarray(X, dtype=np.float64)[inside], rows[inside], cols[inside]
    m = in_corridor(Xi, heights_above_plane(Xi, *plane), cor)
    d, mem = robust_near(Xi[m, 2], rows[m], cols[m], cor, sup, "lidar")
    return {"d_star": d, "rows": rows[m][mem], "cols": cols[m][mem], "n_window": int(mem.sum()),
            "n_corridor": int(m.sum()), "n_fov": int(inside.sum())}


def lidar_road_plane(X: np.ndarray, calib_plane: Tuple[np.ndarray, float], seed: int, frame_id: str,
                     samples: int = 1000, z_range: Tuple[float, float] = (3.0, 40.0), half_width: float = 5.0,
                     band_m: float = 0.5, min_points: int = 50) -> Dict[str, object]:
    """Evaluation-side road plane (plan 2.3): LMedS on LiDAR points (camera frame) with Z in ``z_range``,
    |X| <= ``half_width`` and within ``band_m`` of the calibration plane; falls back to the calibration plane.
    Returns ``n``, ``c``, ``source`` ("lidar" / "calib_fallback") and ``reason``."""
    X = np.asarray(X, dtype=np.float64)
    h = heights_above_plane(X, *calib_plane)
    sel = ((X[:, 2] >= z_range[0]) & (X[:, 2] <= z_range[1]) & (np.abs(X[:, 0]) <= half_width)
           & (np.abs(h) <= band_m))
    n_c, c_c = calib_plane
    if sel.sum() >= min_points:
        res = lmeds_plane(X[sel], frame_seed(seed, frame_id), samples)
        if res["valid"]:
            return {"n": np.asarray(res["n"], dtype=np.float64), "c": float(res["c"]), "source": "lidar",
                    "reason": "ok", "n_points": int(sel.sum())}
        reason = str(res.get("reason", "lmeds_failed"))
    else:
        reason = "too_few_points"
    return {"n": np.asarray(n_c, dtype=np.float64), "c": float(c_c), "source": "calib_fallback",
            "reason": reason, "n_points": int(sel.sum())}


def lidar_to_image(X: np.ndarray, intr: Mapping[str, float], shape: Tuple[int, int]) -> Tuple[np.ndarray, ...]:
    """Pixel (row, col) of camera-frame points by rounding the projection; ``inside`` = Z > 0 and the pixel
    inside the image (plan 2.1, field of view)."""
    X = np.asarray(X, dtype=np.float64)
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intr["fx"] * X[:, 0] / z + intr.get("skew", 0.0) * X[:, 1] / z + intr["cx"]
        v = intr["fy"] * X[:, 1] / z + intr["cy"]
    col = np.round(u)
    row = np.round(v)
    inside = (z > 0) & np.isfinite(u) & np.isfinite(v) & (col >= 0) & (row >= 0) & (col < shape[1]) & (row < shape[0])
    return np.where(inside, row, -1).astype(np.int64), np.where(inside, col, -1).astype(np.int64), inside


def fm_points_at(depth: np.ndarray, rows: np.ndarray, cols: np.ndarray, intr: Mapping[str, float],
                 window: int = 2) -> np.ndarray:
    """FM 3-D points at the given pixels (plan 3.4): the FM depth of the pixel or, if invalid, the valid value
    nearest in pixel distance within a (2 window + 1)^2 window; NaN rows when none."""
    H, W = depth.shape
    out = np.full((len(rows), 3), np.nan)
    offs = sorted(((dr, dc) for dr in range(-window, window + 1) for dc in range(-window, window + 1)),
                  key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
    for i, (r, c) in enumerate(zip(rows, cols)):
        for dr, dc in offs:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W:
                z = float(depth[rr, cc])
                if math.isfinite(z) and z > 0:
                    out[i] = [(c - intr["cx"]) / intr["fx"] * z, (r - intr["cy"]) / intr["fy"] * z, z]
                    break
    return out


def classify_overestimate(X_fm: np.ndarray, fm_plane: Tuple[np.ndarray, float], cor: Corridor,
                          min_points: int = 5) -> Dict[str, object]:
    """Split of a dangerous overestimate (plan 3.4): FM points at the GT window pixels; ``f_in`` = fraction
    still inside the corridor; class ``in_corridor_far`` (f_in >= 0.5), ``lateral_out`` / ``vertical_out``
    (f_in < 0.5, majority of the outside points out by |X| > half width / by height or Z range), ``other``
    (fewer than ``min_points`` valid FM points)."""
    X = np.asarray(X_fm, dtype=np.float64)
    X = X[np.all(np.isfinite(X), axis=1)]
    if len(X) < min_points:
        return {"class": "other", "f_in": float("nan"), "n": int(len(X))}
    h = heights_above_plane(X, *fm_plane)
    lat = np.abs(X[:, 0]) > cor.half_width_m
    rng = (X[:, 2] < cor.z_min_m) | (X[:, 2] > cor.z_max_m) | (h < cor.h_min_m) | (h > cor.h_max_m)
    inside = ~lat & ~rng
    f_in = float(inside.mean())
    if f_in >= 0.5:
        cls = "in_corridor_far"
    else:
        out_lat = int((lat & ~inside).sum())
        out_other = int((~lat & rng).sum())
        cls = "lateral_out" if out_lat > out_other else "vertical_out"
    return {"class": cls, "f_in": f_in, "n": int(len(X))}


def conformal_q(scores: Sequence[float], alpha: float) -> float:
    """Split-conformal threshold: the ceil((n + 1)(1 - alpha))-th smallest score (scores may be +inf for missed
    obstacles); +inf when that rank exceeds n or n = 0 (plan 6)."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(s[k - 1])


def conformal_eval(score_cal: Sequence[float], score_test: Sequence[float], alpha: float) -> Dict[str, float]:
    """Lower bound d_safe = d_hat exp(-q) with q from the calibration scores log(d_hat / d*) (missed = +inf).
    Test violation: score > q (missed frames always violate). Conservativeness: median of
    log(d* / d_safe) = q - score over the test frames that are not missed (NaN if q is inf)."""
    q = conformal_q(score_cal, alpha)
    t = np.asarray(score_test, dtype=np.float64)
    if t.size == 0:
        return {"q": q, "violation": float("nan"), "conservativeness": float("nan"), "n_test": 0}
    viol = float(np.mean(t > q)) if math.isfinite(q) else float(np.mean(np.isinf(t)))
    fin = t[np.isfinite(t)]
    cons = float(np.median(q - fin)) if (math.isfinite(q) and fin.size) else float("nan")
    return {"q": q, "violation": viol, "conservativeness": cons, "n_test": int(t.size)}


def cluster_bootstrap_rate(values: Sequence[float], groups: Sequence[str], resamples: int, seed: int
                           ) -> Tuple[float, float, float]:
    """Mean of 0/1 values with a 95 % percentile CI from a bootstrap over groups (scenes / drives)."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups, dtype=object)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    keys = np.unique(g)
    sums = np.array([v[g == k].sum() for k in keys])
    cnts = np.array([(g == k).sum() for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(resamples, len(keys)))
    num, den = sums[idx].sum(1), cnts[idx].sum(1)
    est = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    lo, hi = np.nanpercentile(est, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def a_verdict(rates: Mapping[str, float], go: float = 0.10, no: float = 0.05) -> str:
    """X0-a (plan 4) on the main variant: 'pass' if any dataset rate >= go, 'fail' if all < no, else 'partial'."""
    r = [x for x in rates.values() if math.isfinite(x)]
    if len(r) != len(rates):
        return "undetermined"
    if any(x >= go for x in r):
        return "pass"
    if all(x < no for x in r):
        return "fail"
    return "partial"


def b_verdict(per_dataset: Mapping[str, Mapping[str, float]], auroc_min: float = 0.65, margin: float = 0.05,
              min_pos: int = 30, min_groups: int = 3) -> str:
    """X0-b (plan 5). ``per_dataset[d]`` holds ``auroc`` (S_c), ``auroc_s1`` (B_S1), ``positives`` and
    ``groups``. Undetermined if a dataset has < min_pos positives or < min_groups groups with pairs;
    'fail' if any S_c AUROC < auroc_min; 'pass' if every S_c AUROC >= auroc_min and >= B_S1 + margin;
    otherwise 'partial'."""
    det = {k: d for k, d in per_dataset.items()
           if d["positives"] >= min_pos and d["groups"] >= min_groups and math.isfinite(d["auroc"])}
    if any(d["auroc"] < auroc_min for d in det.values()):
        return "fail"
    if len(det) != len(per_dataset):
        return "undetermined"
    if all(math.isfinite(d["auroc_s1"]) and d["auroc"] - d["auroc_s1"] >= margin for d in per_dataset.values()):
        return "pass"
    return "partial"


def frame_labels(d_hat: float, d_star: float, d_max: float = 40.0, log_primary: float = 0.10,
                 log_secondary: float = 0.15, diff_m: float = 2.0) -> Dict[str, object]:
    """Labels of one frame (plan 3.4). ``status``: "eval" (d* <= d_max, both present), "missed" (d* <= d_max,
    FM corridor empty), "gt_empty" (d* empty or > d_max). Missed frames are dangerous under every label.
    ``phantom``: GT empty and the FM reports an obstacle within d_max. ``score`` = log(d_hat / d*), +inf if missed."""
    gt_ok = math.isfinite(d_star) and d_star <= d_max
    fm_ok = math.isfinite(d_hat)
    out: Dict[str, object] = {"status": "gt_empty", "danger": False, "danger_015": False, "danger_2m": False,
                              "phantom": False, "score": float("nan")}
    if not gt_ok:
        out["phantom"] = bool(fm_ok and d_hat <= d_max)
        return out
    if not fm_ok:
        out.update(status="missed", danger=True, danger_015=True, danger_2m=True, score=float("inf"))
        return out
    sc = math.log(d_hat / d_star)
    out.update(status="eval", score=sc, danger=sc > log_primary, danger_015=sc > log_secondary,
               danger_2m=(d_hat - d_star) > diff_m)
    return out


def needs_split(status: str, danger) -> bool:
    """The corridor split (plan 3.4) is computed for every dangerous frame with a GT obstacle, missed ones
    included: an obstacle that flies out of the FM corridor often leaves it empty (user review 2026-12-17)."""
    return status in ("eval", "missed") and bool(int(danger))


def foe_group(u: float, v: float, eu: float, ev: float, width: int, height: int, bins: Sequence[float],
              far_widths: float = 1.0) -> str:
    """FoE-distance group of a window centre (plan 7): "foe_undefined" if the epipole is missing or more than
    ``far_widths`` image widths outside the image; else the bin label "[a,b)" of the pixel distance."""
    if not (math.isfinite(eu) and math.isfinite(ev)):
        return "foe_undefined"
    lim = far_widths * width
    if eu < -lim or eu > width - 1 + lim or ev < -lim or ev > height - 1 + lim:
        return "foe_undefined"
    d = math.hypot(u - eu, v - ev)
    edges = list(bins) + [float("inf")]
    for a, b in zip(edges[:-1], edges[1:]):
        if a <= d < b:
            return f"[{a:g},{b:g})"
    return "foe_undefined"
