"""Flow-plane estimator M4 and its depth alignment (Blueprint A plan Sections 2.3 and 3; T8).

Inputs per frame pair ``(s, t) = (t - gap, t)`` (``data.sequences.causal_pairs``):
- the stored sparse SEA-RAFT correspondences on the stride-4 grid of the later frame t
  (``flow/correspondences.py``): grid pixel ``p = (u, v)`` of frame t, its match
  ``q = p + flow`` in frame s, the cycle residual and the raw uncertainty head;
- the TwinLiteNet++ road masks of frames t and s, and the raw DA V2 output of frame t
  (T6 sequence inputs).

**M4 (flow plane, P4).** Road correspondences, normalized with the image_02 intrinsics
(``x = (u - c_x) / f_x``, ``y = (v - c_y) / f_y``, integer pixel index = pixel centre, as
``geometry/plane.rays_from_pixels``), go to ``geometry/homography.estimate_plane_motion``
with ``x0`` = frame t and ``x1`` = frame s. The homography therefore maps frame t to frame s,
``X_s = R X_t + T`` for static points, and the decomposed normal is the road normal **of
frame t**: the pitch and roll at frame t use frames t and t - gap only (causal).
``t = T / H`` (camera height units); with the camera-height prior ``H`` the metric
translation is ``T = t H`` (P2: an error in H is a global scale error).

**Depth alignment (E-A3).** With the M4 plane ``g = n / H`` the road pixels of frame t get a
geometric depth ``Z = 1 / (g^T r)``; static non-road correspondences get a triangulated depth
(``geometry/triangulation.py``, P7). The raw DA V2 output is fitted to ``1 / Z`` with the E1
Huber procedure (``geometry/robust_fit.huber_fit``), scale-only ``raw = a / Z`` or affine
``raw = a / Z + b``.

Selection of correspondences (the constants are chosen on development drives only, T8):
- ``road_select``: ``mask_t`` (grid pixel in the road mask of t), ``mask_ts`` (and its match,
  rounded to the nearest pixel, in the road mask of s), ``eroded_ts`` (both masks eroded by
  ``erosion_px`` with a square structuring element first);
- ``cycle_max_px``: keep ``|cycle| <= cycle_max_px`` (non-finite cycle fails); None = no gate;
- ``log_b_max``: keep points whose SEA-RAFT uncertainty ``expected_log_b(info)``
  (``flow/sea_raft.py``, the upstream heat map) is ``<= log_b_max``; None = no gate.

No ground truth is used in this module.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np
from scipy.ndimage import binary_erosion

from metric_grounding.geometry.homography import estimate_plane_motion, so3_log
from metric_grounding.geometry.plane import normal_from_pitch_roll
from metric_grounding.geometry.robust_fit import huber_fit
from metric_grounding.geometry.triangulation import parallax_angle, triangulate

ROAD_SELECT = ("mask_t", "mask_ts", "eroded_ts")


# --------------------------------------------------------------------------- inputs
def expected_log_b(info: np.ndarray, var_min: float = 0.0, var_max: float = 10.0) -> np.ndarray:
    """Upstream SEA-RAFT uncertainty heat map from the raw head (..., 4).

    Same formula as ``flow/sea_raft.expected_log_b`` (which imports torch-side code); kept
    here so that the CPU stage does not import the flow wrapper. A test checks both agree.
    """
    info = np.asarray(info, dtype=np.float64)
    if info.shape[-1] != 4:
        raise ValueError("info must have 4 channels in the last axis")
    w = info[..., :2]
    w = np.exp(w - w.max(axis=-1, keepdims=True))
    w = w / w.sum(axis=-1, keepdims=True)
    lb0 = np.clip(info[..., 2], 0.0, var_max)
    lb1 = np.clip(info[..., 3], var_min, 0.0)
    return w[..., 0] * lb0 + w[..., 1] * lb1


@dataclass
class GridFlow:
    """Grid correspondences of one pair, flattened in row-major grid order."""
    u0: np.ndarray        # (N,) column of the grid pixel in frame t (float64)
    v0: np.ndarray        # (N,) row of the grid pixel in frame t
    u1: np.ndarray        # (N,) matched column in frame s
    v1: np.ndarray        # (N,) matched row in frame s
    cycle: np.ndarray     # (N,) |cycle residual| in px (NaN if the match leaves frame s)
    log_b: np.ndarray     # (N,) SEA-RAFT expected log b
    rows: np.ndarray      # (R,) grid rows (int)
    cols: np.ndarray      # (C,) grid columns (int)


def grid_flow_from_arrays(arrays: Mapping[str, np.ndarray]) -> GridFlow:
    """Build a :class:`GridFlow` from the arrays of a ``sparse_g<gap>/<frame>.npz`` file."""
    rows = np.asarray(arrays["rows"]).astype(np.int64)
    cols = np.asarray(arrays["cols"]).astype(np.int64)
    flow = np.asarray(arrays["flow"], dtype=np.float64)
    if flow.shape != (rows.size, cols.size, 2):
        raise ValueError(f"flow shape {flow.shape} does not match the grid")
    vv, uu = np.meshgrid(rows.astype(np.float64), cols.astype(np.float64), indexing="ij")
    cyc = np.linalg.norm(np.asarray(arrays["cycle"], dtype=np.float64), axis=-1)
    lb = expected_log_b(arrays["info"])
    return GridFlow(u0=uu.ravel(), v0=vv.ravel(), u1=(uu + flow[..., 0]).ravel(),
                    v1=(vv + flow[..., 1]).ravel(), cycle=cyc.ravel(), log_b=lb.ravel(),
                    rows=rows, cols=cols)


def load_grid_flow(path) -> GridFlow:
    with np.load(path, allow_pickle=False) as z:
        return grid_flow_from_arrays({k: z[k] for k in ("rows", "cols", "flow", "cycle",
                                                         "info")})


def normalize(u: np.ndarray, v: np.ndarray, intr: Mapping[str, float]) -> np.ndarray:
    """Normalized image coordinates (N, 2) of pixel coordinates (column u, row v)."""
    return np.stack([(np.asarray(u, dtype=np.float64) - intr["cx"]) / intr["fx"],
                     (np.asarray(v, dtype=np.float64) - intr["cy"]) / intr["fy"]], axis=1)


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary erosion with a (2 px + 1)^2 square; pixels outside the image count as False."""
    m = np.asarray(mask) > 0
    if px <= 0:
        return m
    return binary_erosion(m, structure=np.ones((2 * px + 1, 2 * px + 1), dtype=bool),
                          border_value=0)


def mask_at(mask: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``mask`` at the nearest pixel of (u, v) (``np.rint``); False outside or non-finite."""
    m = np.asarray(mask) > 0
    h, w = m.shape
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros(u.shape, dtype=bool)
    ok = np.isfinite(u) & np.isfinite(v)
    ui = np.full(u.shape, -1, dtype=np.int64)
    vi = np.full(v.shape, -1, dtype=np.int64)
    ui[ok] = np.rint(u[ok]).astype(np.int64)
    vi[ok] = np.rint(v[ok]).astype(np.int64)
    ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out[ok] = m[vi[ok], ui[ok]]
    return out


# --------------------------------------------------------------------------- selection
@dataclass(frozen=True)
class M4Config:
    """Constants of one M4 variant (see module docstring)."""
    road_select: str = "mask_t"
    erosion_px: int = 0
    cycle_max_px: Optional[float] = None
    log_b_max: Optional[float] = None
    ransac_threshold_px: float = 1.0
    ransac_iters: int = 500
    seed: int = 0
    min_correspondences: int = 100
    min_inliers: int = 100
    min_translation: float = 0.02

    def __post_init__(self):
        if self.road_select not in ROAD_SELECT:
            raise ValueError(f"road_select must be one of {ROAD_SELECT}")
        if self.road_select == "eroded_ts" and self.erosion_px <= 0:
            raise ValueError("eroded_ts needs erosion_px > 0")

    @classmethod
    def from_dict(cls, d: Mapping) -> "M4Config":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown M4 config keys: {sorted(unknown)}")
        return cls(**dict(d))


def flow_gates(gf: GridFlow, cycle_max_px: Optional[float],
               log_b_max: Optional[float]) -> np.ndarray:
    """Cycle and uncertainty gates (boolean, N). Matches outside frame s always fail."""
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(gf.cycle) & np.isfinite(gf.u1) & np.isfinite(gf.v1)
        if cycle_max_px is not None:
            keep &= gf.cycle <= float(cycle_max_px)
        if log_b_max is not None:
            keep &= gf.log_b <= float(log_b_max)
    return keep


def road_selection(gf: GridFlow, road_t: np.ndarray, road_s: np.ndarray, road_select: str,
                   erosion_px: int = 0) -> np.ndarray:
    """Road part of the selection (boolean, N), before the flow gates."""
    if road_select == "mask_t":
        return mask_at(road_t, gf.u0, gf.v0)
    if road_select == "mask_ts":
        return mask_at(road_t, gf.u0, gf.v0) & mask_at(road_s, gf.u1, gf.v1)
    if road_select == "eroded_ts":
        return (mask_at(erode(road_t, erosion_px), gf.u0, gf.v0)
                & mask_at(erode(road_s, erosion_px), gf.u1, gf.v1))
    raise ValueError(road_select)


def pair_seed(seed: int, frame_id: str, gap: int) -> int:
    """Per-pair RANSAC seed: ``seed * 2^32 + crc32("<drive>/<frame_t>/g<gap>")``."""
    return int(seed) * 2 ** 32 + zlib.crc32(f"{frame_id}/g{int(gap)}".encode("utf-8"))


# --------------------------------------------------------------------------- M4
def estimate_m4(gf: GridFlow, selected: np.ndarray, intr: Mapping[str, float],
                cfg: M4Config, seed: int) -> Dict[str, object]:
    """Flow-plane estimate of one pair from the selected grid correspondences.

    Returns a flat dict (``valid``, ``reason``, counts, pitch / roll in degrees with
    first-order standard deviations, ``t`` = T / H, the rotation vector of R in degrees,
    the transfer RMS in pixels) and, under the key ``_motion``, the
    :class:`~metric_grounding.geometry.homography.PlaneMotion` (or None).
    """
    sel = np.asarray(selected, dtype=bool)
    out: Dict[str, object] = {"n_selected": int(sel.sum()), "valid": 0, "_motion": None}
    if out["n_selected"] < cfg.min_correspondences:
        out["reason"] = "too_few_correspondences"
        return out
    x0 = normalize(gf.u0[sel], gf.v0[sel], intr)
    x1 = normalize(gf.u1[sel], gf.v1[sel], intr)
    f = 0.5 * (intr["fx"] + intr["fy"])
    try:
        pm = estimate_plane_motion(x0, x1, ransac_threshold=cfg.ransac_threshold_px / f,
                                   ransac_iters=cfg.ransac_iters, seed=seed,
                                   min_translation=cfg.min_translation)
    except (np.linalg.LinAlgError, ValueError) as exc:
        out["reason"] = f"estimation_error:{type(exc).__name__}"
        return out
    if pm is None:
        out["reason"] = "no_solution"
        return out
    n_inl = int(round(pm.extra["inlier_frac"] * out["n_selected"]))
    cov = pm.extra["cov"]
    rv = so3_log(pm.R)
    out.update({
        "n_inliers": n_inl, "inlier_frac": float(pm.extra["inlier_frac"]),
        "pitch_deg": math.degrees(pm.pitch_rad), "roll_deg": math.degrees(pm.roll_rad),
        "std_pitch_deg": math.degrees(math.sqrt(max(cov[6, 6], 0.0))),
        "std_roll_deg": math.degrees(math.sqrt(max(cov[7, 7], 0.0))),
        "tx": float(pm.t[0]), "ty": float(pm.t[1]), "tz": float(pm.t[2]),
        "t_norm": float(np.linalg.norm(pm.t)),
        "std_t_norm": float(math.sqrt(max(float(pm.t @ cov[3:6, 3:6] @ pm.t), 0.0))
                            / max(float(np.linalg.norm(pm.t)), 1e-300)),
        "rot_x_deg": math.degrees(rv[0]), "rot_y_deg": math.degrees(rv[1]),
        "rot_z_deg": math.degrees(rv[2]),
        "rms_px": float(pm.extra["rms"]) * f, "sigma_px": float(pm.extra["sigma"]) * f,
        "gn_iterations": int(pm.extra["iterations"]),
        "gn_converged": int(bool(pm.extra["converged"])),
        "n_candidates": int(pm.extra.get("n_candidates", 0)),
        "runner_up_ny": pm.extra.get("runner_up_ny"),
        "flags": ";".join(pm.flags),
    })
    out["_motion"] = pm
    if "small_translation" in pm.flags:
        out["reason"] = "small_translation"
        return out
    if n_inl < cfg.min_inliers:
        out["reason"] = "too_few_inliers"
        return out
    if not np.all(np.isfinite(cov)):
        out["reason"] = "non_finite_covariance"
        return out
    out["valid"] = 1
    out["reason"] = "ok"
    return out


# --------------------------------------------------------------------------- E-A3 points
def plane_depth(u: np.ndarray, v: np.ndarray, intr: Mapping[str, float], pitch_rad: float,
                roll_rad: float, height: float) -> np.ndarray:
    """Camera-Z depth of the road plane ``n(phi, psi)^T X = H`` at pixels; NaN off the road."""
    x = normalize(u, v, intr)
    n = normal_from_pitch_roll(pitch_rad, roll_rad)
    inv = (n[0] * x[:, 0] + n[1] * x[:, 1] + n[2]) / float(height)
    out = np.full(inv.shape, np.nan)
    ok = inv > 0
    out[ok] = 1.0 / inv[ok]
    return out


def epipolar_distance_px(x0: np.ndarray, x1: np.ndarray, R: np.ndarray, t: np.ndarray,
                         f: float) -> np.ndarray:
    """Distance (px) of ``x1`` (frame s) to the epipolar line of ``x0`` (frame t).

    ``X_s = R X_t + T`` with ``T`` parallel to ``t``; line ``l = [t]x R r0`` in normalized
    coordinates of frame s; the normalized distance is scaled by the focal length ``f``.
    """
    r0 = np.concatenate([np.asarray(x0, dtype=np.float64)[:, :2],
                         np.ones((len(x0), 1))], axis=1)
    r1 = np.concatenate([np.asarray(x1, dtype=np.float64)[:, :2],
                         np.ones((len(x1), 1))], axis=1)
    tt = np.asarray(t, dtype=np.float64)
    tx = np.array([[0.0, -tt[2], tt[1]], [tt[2], 0.0, -tt[0]], [-tt[1], tt[0], 0.0]])
    lines = r0 @ (tx @ np.asarray(R, dtype=np.float64)).T
    num = np.abs(np.sum(lines * r1, axis=1))
    den = np.hypot(lines[:, 0], lines[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return f * num / den


@dataclass(frozen=True)
class StaticConfig:
    """Gates of the static (non-road) triangulated points of E-A3 (fixed before any run)."""
    cycle_max_px: float = 1.0
    epipolar_max_px: float = 1.0
    parallax_min_deg: float = 1.0
    depth_range_m: tuple = (1.0, 80.0)

    @classmethod
    def from_dict(cls, d: Mapping) -> "StaticConfig":
        d = dict(d)
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown static config keys: {sorted(unknown)}")
        if "depth_range_m" in d:
            d["depth_range_m"] = tuple(float(x) for x in d["depth_range_m"])
        return cls(**d)


def static_points(gf: GridFlow, road_t: np.ndarray, intr: Mapping[str, float], R: np.ndarray,
                  t: np.ndarray, height: float, cfg: StaticConfig) -> Dict[str, np.ndarray]:
    """Triangulated static non-road grid points of frame t (P7).

    Candidates: grid pixels outside the road mask of t whose match stays in frame s.
    Gates: ``|cycle| <= cycle_max_px``; epipolar distance ``<= epipolar_max_px``; parallax
    angle ``>= parallax_min_deg``; triangulated depth in frame t inside ``depth_range_m``
    (positive depth in both frames). ``T = t * height`` (camera-height prior).
    Returns ``index`` (indices into the grid arrays), ``z`` (camera-Z depth in frame t) and
    the counts after each gate.
    """
    off_road = ~mask_at(road_t, gf.u0, gf.v0)
    with np.errstate(invalid="ignore"):
        cand = off_road & np.isfinite(gf.cycle) & (gf.cycle <= cfg.cycle_max_px)
    idx = np.nonzero(cand)[0]
    counts = {"n_offroad": int(off_road.sum()), "n_cycle": int(idx.size)}
    if idx.size == 0:
        return {"index": idx, "z": np.zeros(0), **counts, "n_epipolar": 0, "n_parallax": 0,
                "n_static": 0}
    x0 = normalize(gf.u0[idx], gf.v0[idx], intr)
    x1 = normalize(gf.u1[idx], gf.v1[idx], intr)
    f = 0.5 * (intr["fx"] + intr["fy"])
    epi = epipolar_distance_px(x0, x1, R, t, f)
    ok = np.isfinite(epi) & (epi <= cfg.epipolar_max_px)
    counts["n_epipolar"] = int(ok.sum())
    par = np.degrees(parallax_angle(x0, x1, R))
    ok &= par >= cfg.parallax_min_deg
    counts["n_parallax"] = int(ok.sum())
    tri = triangulate(x0, x1, R, np.asarray(t, dtype=np.float64) * float(height))
    lo, hi = cfg.depth_range_m
    with np.errstate(invalid="ignore"):
        ok &= tri["valid"] & (tri["z0"] >= lo) & (tri["z0"] <= hi)
    counts["n_static"] = int(ok.sum())
    return {"index": idx[ok], "z": tri["z0"][ok], **counts}


def huber_fit_capped(x: np.ndarray, y: np.ndarray, affine: bool, init_max_points: int,
                     min_points: int = 8):
    """``robust_fit.huber_fit`` whose high-breakdown start sees at most ``init_max_points``.

    The Siegel repeated median of the affine start costs O(n^2) memory, so for more points
    the start uses the deterministic subsample ``every k-th point`` (k = ceil(n / cap), in
    the given order); the residual scale and the IRLS then use all points, exactly as
    ``huber_fit``. With ``n <= init_max_points`` the result equals ``huber_fit``.
    """
    from metric_grounding.geometry import robust_fit as rf
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if x.size <= init_max_points:
        return huber_fit(x, y, affine=affine, min_points=min_points)
    k = int(math.ceil(x.size / init_max_points))
    start = huber_fit(x[::k], y[::k], affine=affine, min_points=min_points)
    if start is None:
        return None
    a, b = start.a, start.b
    # identical steps 2-4 of huber_fit, started from the subsample estimate
    r0 = y - (a * x + b)
    sigma = float(rf.MAD_TO_SIGMA * np.median(np.abs(r0 - np.median(r0))))
    degenerate = not sigma > 0
    delta = rf.HUBER_C * sigma
    it, converged = 0, False
    for it in range(1, 201):
        if degenerate:
            w = np.ones_like(x)
        else:
            r = np.abs(y - (a * x + b))
            w = np.minimum(1.0, delta / np.maximum(r, 1e-300))
        a_new, b_new = rf._weighted_ls(x, y, w, affine)
        change = max(abs(a_new - a) / max(abs(a), 1e-12),
                     abs(b_new - b) / max(abs(a_new) * float(np.median(x)), 1e-12))
        a, b = float(a_new), float(b_new)
        if degenerate or change < 1e-10:
            converged = True
            break
    r = np.abs(y - (a * x + b))
    down = 0.0 if degenerate else float(np.mean(r > delta))
    return rf.HuberFit(a=a, b=b, affine=affine, n=int(x.size), sigma=sigma, delta=delta,
                       iterations=it, converged=converged, degenerate_scale=degenerate,
                       downweighted_frac=down)
