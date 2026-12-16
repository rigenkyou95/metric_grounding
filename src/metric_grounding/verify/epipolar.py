"""A0-2 method-side signals: flow -> essential matrix -> triangulation -> structure residual.

Plan ``docs/a0/a0_precheck_plan.md`` Section 4.1 (D-A28). No ground truth is read here.

For the pair (s, t) with s = t - gap, the stored grid correspondences (``flow/correspondences.py``)
live on frame t: grid pixel p of frame t matches ``q = p + flow`` in frame s. Steps:

0. abstention (GT-free; any one condition): median |flow| over all grid points below
   ``flow_median_px``; fewer than ``min_consistent`` consistent points; fewer than ``min_inliers``
   RANSAC inliers (0 if no essential matrix is found); fewer than ``min_well_conditioned``
   well-conditioned points;
1. consistency mask: finite cycle residual ``< cycle_max_px`` and |flow| ``>= min_flow_px``;
2. relative pose: ``cv2.findEssentialMat`` (points of frame t first, so that ``X_s = R X_t + t``)
   with RANSAC and a fixed OpenCV seed, then ``cv2.recoverPose``; RANSAC inliers = static points;
   the pose depends only on the flow, so it is the same for every depth variant;
3. triangulation with the Blueprint A function (``geometry/triangulation.triangulate``, frozen,
   imported read-only): depth ``Z_tri`` in frame t up to one global scale (|t| = 1) and parallax;
   well-conditioned = RANSAC inlier, both depths positive, parallax ``>= min_parallax_deg``;
4. structure residual at well-conditioned points: ``D[rows, cols]`` (exact grid pixels, no
   interpolation), ``r = log D - log Z_tri - median(log D - log Z_tri)``;
5. frame score ``A2 = median |r|`` (p75 descriptive).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional

import cv2
import numpy as np

from metric_grounding.geometry.flow_plane import GridFlow, normalize
from metric_grounding.geometry.triangulation import parallax_angle, triangulate

ABSTAIN_REASONS = ("no_pair", "weak_motion", "few_consistent", "few_inliers", "few_well_conditioned")


@dataclass(frozen=True)
class EpipolarConfig:
    cycle_max_px: float = 1.0
    min_flow_px: float = 0.5
    ransac_px: float = 1.0
    ransac_conf: float = 0.999
    min_parallax_deg: float = 1.0
    seed: int = 20261208
    abstain_flow_median_px: float = 1.0
    min_consistent: int = 100
    min_inliers: int = 50
    min_well_conditioned: int = 50

    @classmethod
    def from_config(cls, method: Mapping, seed: int) -> "EpipolarConfig":
        a = method["abstain"]
        return cls(cycle_max_px=float(method["cycle_max_px"]), min_flow_px=float(method["min_flow_px"]),
                   ransac_px=float(method["ransac_px"]), ransac_conf=float(method["ransac_conf"]),
                   min_parallax_deg=float(method["min_parallax_deg"]), seed=int(seed),
                   abstain_flow_median_px=float(a["flow_median_px"]),
                   min_consistent=int(a["min_consistent"]), min_inliers=int(a["min_inliers"]),
                   min_well_conditioned=int(a["min_well_conditioned"]))


def camera_matrix(intr: Mapping[str, float]) -> np.ndarray:
    return np.array([[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]])


def flow_magnitude(gf: GridFlow) -> np.ndarray:
    return np.hypot(gf.u1 - gf.u0, gf.v1 - gf.v0)


def consistency_mask(gf: GridFlow, cfg: EpipolarConfig) -> np.ndarray:
    mag = flow_magnitude(gf)
    with np.errstate(invalid="ignore"):
        return (np.isfinite(gf.cycle) & (gf.cycle < cfg.cycle_max_px) & np.isfinite(mag)
                & (mag >= cfg.min_flow_px))


def relative_pose(pts_t: np.ndarray, pts_s: np.ndarray, K: np.ndarray, cfg: EpipolarConfig):
    """(R, t, inlier mask) with ``X_s = R X_t + t`` and |t| = 1, or ``None`` if no essential matrix.

    Pixel coordinates (N, 2). When OpenCV returns several stacked solutions, the first is used.
    """
    p0 = np.ascontiguousarray(pts_t, dtype=np.float64)
    p1 = np.ascontiguousarray(pts_s, dtype=np.float64)
    if p0.shape[0] < 5:
        return None
    cv2.setRNGSeed(int(cfg.seed))
    E, mask = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, prob=cfg.ransac_conf,
                                   threshold=cfg.ransac_px)
    if E is None or E.shape[0] < 3 or mask is None:
        return None
    E = E[:3]
    inl = mask.ravel().astype(bool)
    if not inl.any():
        return None
    _, R, t, _ = cv2.recoverPose(E, p0, p1, K, mask=mask.copy())
    return R.astype(np.float64), t.ravel().astype(np.float64), inl


def epipole_px(R: np.ndarray, t: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Epipole in frame t (image of the camera centre of frame s); (inf, inf) for lateral motion."""
    c = -np.asarray(R).T @ np.asarray(t)          # centre of camera s in frame-t coordinates
    if abs(c[2]) < 1e-12:
        return np.array([np.inf, np.inf])
    e = K @ (c / c[2])
    return e[:2]


def frame_geometry(gf: Optional[GridFlow], K: np.ndarray, cfg: EpipolarConfig) -> Dict[str, object]:
    """Pose, triangulation and abstention of one pair (no depth involved).

    Per-point arrays have the grid length N (row-major grid order): ``consistent``, ``inlier``,
    ``well_conditioned`` (bool), ``z_tri`` and ``parallax_deg`` (NaN where not triangulated).
    """
    out: Dict[str, object] = {"abstain_reason": "", "flow_median_px": float("nan"), "n_grid": 0,
                              "n_consistent": 0, "n_inlier": 0, "n_well_conditioned": 0,
                              "epipole_u": float("nan"), "epipole_v": float("nan")}
    if gf is None:
        out["abstain_reason"] = "no_pair"
        return out
    n = gf.u0.size
    out["n_grid"] = int(n)
    out["flow_median_px"] = float(np.median(flow_magnitude(gf)))
    cons = consistency_mask(gf, cfg)
    inlier = np.zeros(n, dtype=bool)
    wc = np.zeros(n, dtype=bool)
    z = np.full(n, np.nan)
    par = np.full(n, np.nan)
    out.update(consistent=cons, inlier=inlier, well_conditioned=wc, z_tri=z, parallax_deg=par)
    out["n_consistent"] = int(cons.sum())
    idx = np.flatnonzero(cons)
    pose = None
    if idx.size >= 5:
        pose = relative_pose(np.stack([gf.u0[idx], gf.v0[idx]], 1), np.stack([gf.u1[idx], gf.v1[idx]], 1), K, cfg)
    if pose is not None:
        R, t, inl = pose
        ii = idx[inl]
        inlier[ii] = True
        intr = {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}
        x0 = normalize(gf.u0[ii], gf.v0[ii], intr)
        x1 = normalize(gf.u1[ii], gf.v1[ii], intr)
        tri = triangulate(x0, x1, R, t)
        ang = np.degrees(parallax_angle(x0, x1, R))
        ok = tri["valid"]
        z[ii[ok]] = tri["z0"][ok]
        par[ii[ok]] = ang[ok]
        wc[ii[ok & (ang >= cfg.min_parallax_deg)]] = True
        e = epipole_px(R, t, K)
        out["epipole_u"], out["epipole_v"] = float(e[0]), float(e[1])
        out["R"], out["t"] = R, t
    out["n_inlier"] = int(inlier.sum())
    out["n_well_conditioned"] = int(wc.sum())
    out["abstain_reason"] = abstain_reason(out["flow_median_px"], out["n_consistent"], out["n_inlier"],
                                           out["n_well_conditioned"], cfg)
    return out


def abstain_reason(flow_median_px: float, n_consistent: int, n_inlier: int, n_wc: int,
                   cfg: EpipolarConfig) -> str:
    """First abstention condition that holds, in the plan's order ('' = not abstained)."""
    if not np.isfinite(flow_median_px) or flow_median_px < cfg.abstain_flow_median_px:
        return "weak_motion"
    if n_consistent < cfg.min_consistent:
        return "few_consistent"
    if n_inlier < cfg.min_inliers:
        return "few_inliers"
    if n_wc < cfg.min_well_conditioned:
        return "few_well_conditioned"
    return ""


def depth_at_grid(depth: np.ndarray, gf: GridFlow, image_shape) -> np.ndarray:
    """``depth[rows, cols]`` in row-major grid order (exact integer pixels, no interpolation)."""
    depth = np.asarray(depth)
    if tuple(depth.shape) != tuple(int(s) for s in image_shape):
        raise ValueError(f"depth shape {depth.shape} != flow image shape {tuple(image_shape)}")
    return depth[np.ix_(gf.rows, gf.cols)].astype(np.float64).ravel()


def centered_log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``log a - log b - median(log a - log b)`` (removes one global scale)."""
    x = np.log(np.asarray(a, dtype=np.float64)) - np.log(np.asarray(b, dtype=np.float64))
    return x - np.median(x)


def structure_scores(d_grid: np.ndarray, geom: Mapping[str, object]) -> Dict[str, float]:
    """A2 (median |r|), its p75 and the number of points used (well-conditioned, finite D > 0)."""
    wc = np.asarray(geom["well_conditioned"])
    with np.errstate(invalid="ignore"):
        sel = wc & np.isfinite(d_grid) & (d_grid > 0)
    n = int(sel.sum())
    if n == 0:
        return {"A2": float("nan"), "A2_p75": float("nan"), "n_scored": 0}
    r = np.abs(centered_log_ratio(d_grid[sel], np.asarray(geom["z_tri"])[sel]))
    return {"A2": float(np.median(r)), "A2_p75": float(np.percentile(r, 75)), "n_scored": n}


GEOM_FIELDS = ["drive", "frame", "gap", "frame_s", "abstain", "abstain_reason", "flow_median_px", "n_grid",
               "n_consistent", "n_inlier", "n_well_conditioned", "wc_fraction", "epipole_u", "epipole_v"]


def process_frame(frame: str, pair: Optional[Mapping], load_flow: Callable, depths: Mapping[str, np.ndarray],
                  K: np.ndarray, cfg: EpipolarConfig):
    """Rows (one per variant) and geometry of frame t for one gap.

    ``pair`` = {frame_s, gap, height, width} of (t - gap, t) or None; ``load_flow()`` returns the
    :class:`GridFlow` of that pair; ``depths`` maps variant -> depth map of frame t. Nothing of a
    frame other than t and s = t - gap is read, so the output depends on frames <= t only.
    """
    gf = load_flow() if pair is not None else None
    geom = frame_geometry(gf, K, cfg)
    base = {"frame": frame, "gap": int(pair["gap"]) if pair else "", "frame_s": pair["frame_s"] if pair else "",
            "abstain": int(geom["abstain_reason"] != ""), "abstain_reason": geom["abstain_reason"],
            "flow_median_px": geom["flow_median_px"], "n_grid": geom["n_grid"],
            "n_consistent": geom["n_consistent"], "n_inlier": geom["n_inlier"],
            "n_well_conditioned": geom["n_well_conditioned"],
            "wc_fraction": geom["n_well_conditioned"] / geom["n_grid"] if geom["n_grid"] else 0.0,
            "epipole_u": geom["epipole_u"], "epipole_v": geom["epipole_v"]}
    rows = []
    for v, d in depths.items():
        row = {**base, "variant": v, "A2": float("nan"), "A2_p75": float("nan"), "n_scored": 0}
        if gf is not None and not base["abstain"]:
            row.update(structure_scores(depth_at_grid(d, gf, (pair["height"], pair["width"])), geom))
        rows.append(row)
    return rows, geom


def geometry_arrays(geom: Mapping[str, object]) -> Dict[str, np.ndarray]:
    """Compact per-point arrays for the evaluation: consistent points only (grid indices)."""
    cons = np.asarray(geom["consistent"])
    idx = np.flatnonzero(cons).astype(np.int32)
    return {"idx_consistent": idx,
            "inlier": np.asarray(geom["inlier"])[idx],
            "well_conditioned": np.asarray(geom["well_conditioned"])[idx],
            "z_tri": np.asarray(geom["z_tri"])[idx].astype(np.float32),
            "parallax_deg": np.asarray(geom["parallax_deg"])[idx].astype(np.float32),
            "n_grid": np.array(int(geom["n_grid"]), dtype=np.int64),
            "epipole": np.array([geom["epipole_u"], geom["epipole_v"]], dtype=np.float64)}


def expand_geometry(arrs: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Inverse of :func:`geometry_arrays`: full-length grid arrays (NaN / False outside)."""
    n = int(arrs["n_grid"])
    idx = np.asarray(arrs["idx_consistent"]).astype(np.int64)
    out = {"consistent": np.zeros(n, dtype=bool), "inlier": np.zeros(n, dtype=bool),
           "well_conditioned": np.zeros(n, dtype=bool), "z_tri": np.full(n, np.nan),
           "parallax_deg": np.full(n, np.nan)}
    out["consistent"][idx] = True
    out["inlier"][idx] = np.asarray(arrs["inlier"], dtype=bool)
    out["well_conditioned"][idx] = np.asarray(arrs["well_conditioned"], dtype=bool)
    out["z_tri"][idx] = np.asarray(arrs["z_tri"], dtype=np.float64)
    out["parallax_deg"][idx] = np.asarray(arrs["parallax_deg"], dtype=np.float64)
    return out


def process_drive(frames: Iterable[str], pairs: Mapping[int, Mapping[str, Mapping]], load_flow: Callable,
                  load_depths: Callable, K: np.ndarray, cfg: EpipolarConfig, gaps: Iterable[int],
                  on_geometry: Optional[Callable] = None) -> List[dict]:
    """Rows of one drive in time order. ``pairs[gap][frame_t]`` describes (t - gap, t);
    ``load_flow(gap, frame_t)`` and ``load_depths(frame_t)`` read only those inputs."""
    rows: List[dict] = []
    for fr in frames:
        depths = load_depths(fr)
        for g in gaps:
            p = pairs.get(int(g), {}).get(fr)
            if p is not None:
                p = {**p, "gap": int(g)}
            rws, geom = process_frame(fr, p, (lambda g=g, fr=fr: load_flow(g, fr)), depths, K, cfg)
            if p is None:
                for r in rws:
                    r["gap"] = int(g)
            rows += rws
            if on_geometry is not None:
                on_geometry(int(g), fr, geom)
    return rows
