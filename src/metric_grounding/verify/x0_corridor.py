"""X0 method-side geometry: ego corridor, robust near distance, road-contact signal, optical expansion.

Plan ``docs/x0/x0_precheck_plan.md`` v3 (D-A29), Sections 2, 3.2, 3.3 and 7. No ground truth is used here;
the same corridor and near-distance functions are also called by the evaluation side on LiDAR points.

Conventions (CLAUDE.md Section 5, ``geometry/plane.py``): camera +Z forward, +Y down, +X right. A road plane is
``n . X = c`` with the unit normal ``n`` pointing from the camera to the road (``n_y > 0``) and ``c > 0`` the
camera height above it; the height of a point above the road is ``h = c - n . X``. Distances are camera Z.
Pixel (u, v) = (column, row); pixel row v covers [v - 0.5, v + 0.5].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..geometry.depth_plane_fit import road_samples
from ..geometry.plane import normal_from_pitch_roll, rays_from_pixels
from ..geometry.plane_estimates import frame_seed, lmeds_plane

CONTACT_REASONS = ("contact", "occluded", "road_run_short", "scan_limit", "image_bottom", "invalid_depth")


@dataclass(frozen=True)
class Corridor:
    """Ego corridor (plan 2.1) and near-distance binning (plan 2.2)."""

    half_width_m: float = 1.5
    z_min_m: float = 3.0
    z_max_m: float = 60.0
    h_min_m: float = 0.5
    h_max_m: float = 2.0
    bin_m: float = 0.5
    bins_per_window: int = 2


@dataclass(frozen=True)
class Support:
    """Support rules of a near-distance window (plan 2.2)."""

    n_min_lidar: int = 5
    n_min_px_lidar: int = 5
    a_min_fraction: float = 2e-4
    block_px: int = 4
    block_min_px: int = 4
    min_blocks: int = 3


# ------------------------------------------------------------------------------------------- planes

def plane_from_pitch_roll(pitch_rad: float, roll_rad: float, height_m: float) -> Tuple[np.ndarray, float]:
    """``(n, c)`` of the road plane below a camera at ``height_m`` with the given pitch / roll."""
    if not height_m > 0:
        raise ValueError("height must be positive")
    return normal_from_pitch_roll(pitch_rad, roll_rad), float(height_m)


def heights_above_plane(X: np.ndarray, n: np.ndarray, c: float) -> np.ndarray:
    """Signed height ``c - n . X`` of points X (N, 3) above the plane (positive = above the road)."""
    return float(c) - np.asarray(X, dtype=np.float64) @ np.asarray(n, dtype=np.float64)


def fm_road_plane(depth: np.ndarray, road: np.ndarray, intr: Mapping[str, float], min_road_pixels: int,
                  samples: int, seed: int, frame_id: str, stride: int) -> Dict[str, object]:
    """F1 plane of the FM (``geometry/fm_road_scale.estimate_fm_plane_scale``, same rule and seed) with the
    normal kept: ``{"valid", "n", "c", "reason", "sigma"}``. ``f1_s = H / c`` is computed by the caller."""
    rays, z, _ = road_samples(depth, road, intr["fx"], intr["fy"], intr["cx"], intr["cy"], stride=stride)
    out: Dict[str, object] = {"valid": 0, "n_pixels": int(len(z))}
    ok = np.isfinite(z) & (z > 0)
    rays, z = rays[ok], z[ok]
    if len(z) < min_road_pixels:
        out["reason"] = "too_few_road_pixels"
        return out
    res = lmeds_plane(rays * z[:, None], frame_seed(seed, frame_id), samples)
    out["reason"] = res.get("reason", "")
    if "sigma" in res:
        out["sigma"] = float(res["sigma"])
    if res["valid"]:
        out.update({"valid": 1, "n": np.asarray(res["n"], dtype=np.float64), "c": float(res["c"])})
    return out


def ray_plane_depth(u: np.ndarray, v: np.ndarray, intr: Mapping[str, float], n: np.ndarray, c: float,
                    min_angle_deg: float = 0.5, z_lo: float = 0.5, z_hi: float = 200.0) -> np.ndarray:
    """Camera Z of the intersection of pixel rays with the plane ``n . X = c``; NaN when the ray's angle below
    the plane's horizon is <= ``min_angle_deg`` or the depth is outside (z_lo, z_hi] (CLAUDE.md Section 5)."""
    r = rays_from_pixels(u, v, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    nr = r @ np.asarray(n, dtype=np.float64)
    norm = np.linalg.norm(r, axis=-1)
    theta = np.degrees(np.arcsin(np.clip(nr / norm, -1.0, 1.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = float(c) / nr
    ok = (theta > min_angle_deg) & np.isfinite(z) & (z > z_lo) & (z <= z_hi)
    return np.where(ok, z, np.nan)


# ------------------------------------------------------------------------------------------- corridor

def backproject(depth: np.ndarray, intr: Mapping[str, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All finite positive pixels of a depth map: (X (N, 3), rows, cols)."""
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[rows, cols].astype(np.float64)
    x = (cols - intr["cx"]) / intr["fx"] * z
    y = (rows - intr["cy"]) / intr["fy"] * z
    return np.stack([x, y, z], axis=1), rows, cols


def in_corridor(X: np.ndarray, h: np.ndarray, cor: Corridor) -> np.ndarray:
    """Corridor membership (plan 2.1); all bounds inclusive."""
    X = np.asarray(X, dtype=np.float64)
    return ((np.abs(X[:, 0]) <= cor.half_width_m) & (X[:, 2] >= cor.z_min_m) & (X[:, 2] <= cor.z_max_m)
            & (h >= cor.h_min_m) & (h <= cor.h_max_m))


def block_support(rows: np.ndarray, cols: np.ndarray, sup: Support) -> int:
    """Size of the largest 8-connected component of occupied blocks (plan 2.2): the image is cut into
    non-overlapping ``block_px`` x ``block_px`` blocks from (0, 0); a block is occupied when at least
    ``block_min_px`` distinct pixels of the set fall in it."""
    if len(rows) == 0:
        return 0
    pix = np.unique(np.stack([np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)], 1), axis=0)
    blk, cnt = np.unique(pix // sup.block_px, axis=0, return_counts=True)
    occ = {tuple(b) for b in blk[cnt >= sup.block_min_px]}
    best, seen = 0, set()
    for b in occ:
        if b in seen:
            continue
        stack, size = [b], 0
        seen.add(b)
        while stack:
            r, c = stack.pop()
            size += 1
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, c + dc)
                    if nb in occ and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        best = max(best, size)
    return best


def window_starts(cor: Corridor) -> np.ndarray:
    """Lower edges of the near-distance windows: z_min, z_min + bin, ... below z_max."""
    n = int(round((cor.z_max_m - cor.z_min_m) / cor.bin_m))
    return cor.z_min_m + cor.bin_m * np.arange(n)


def robust_near(z: np.ndarray, rows: np.ndarray, cols: np.ndarray, cor: Corridor, sup: Support,
                kind: str, image_area: Optional[int] = None) -> Tuple[float, np.ndarray]:
    """Robust nearest distance of corridor points (plan 2.2): the first window (``bins_per_window`` adjacent
    bins, lower edge inclusive, upper edge exclusive except at ``z_max``) from near to far with enough support;
    returns (median Z of the window, boolean membership of the inputs) or (NaN, all False) = corridor empty.

    ``kind`` = "lidar": >= n_min_lidar points and >= n_min_px_lidar distinct pixels;
    ``kind`` = "fm": >= a_min_fraction * image_area pixels and the block rule (:func:`block_support`).
    """
    z = np.asarray(z, dtype=np.float64)
    none = (float("nan"), np.zeros(z.shape, dtype=bool))
    if z.size == 0:
        return none
    if kind == "fm":
        if image_area is None:
            raise ValueError("image_area is required for kind='fm'")
        a_min = sup.a_min_fraction * float(image_area)
    elif kind != "lidar":
        raise ValueError(kind)
    width = cor.bin_m * cor.bins_per_window
    order = np.argsort(z, kind="stable")
    zs = z[order]
    for lo in window_starts(cor):
        hi = lo + width
        i0 = int(np.searchsorted(zs, lo, side="left"))
        if hi >= cor.z_max_m:
            i1 = int(np.searchsorted(zs, cor.z_max_m, side="right"))
        else:
            i1 = int(np.searchsorted(zs, hi, side="left"))
        if i1 <= i0:
            continue
        idx = order[i0:i1]
        if kind == "lidar":
            if idx.size < sup.n_min_lidar:
                continue
            npx = np.unique(np.stack([rows[idx], cols[idx]], 1), axis=0).shape[0]
            if npx < sup.n_min_px_lidar:
                continue
        else:
            if idx.size < a_min or block_support(rows[idx], cols[idx], sup) < sup.min_blocks:
                continue
        mem = np.zeros(z.shape, dtype=bool)
        mem[idx] = True
        return float(np.median(z[idx])), mem
    return none


def near_from_points(X: np.ndarray, rows: np.ndarray, cols: np.ndarray, h: np.ndarray, cor: Corridor,
                     sup: Support, image_area: int) -> Dict[str, object]:
    """d-hat from back-projected FM points and their heights above the corridor plane (plan 3.2).
    Returns ``d_hat`` (NaN = corridor empty), the window pixels ``rows`` / ``cols`` and the corridor size."""
    m = in_corridor(X, h, cor)
    d, mem = robust_near(X[m, 2], rows[m], cols[m], cor, sup, "fm", image_area)
    return {"d_hat": d, "rows": rows[m][mem], "cols": cols[m][mem], "n_corridor": int(m.sum())}


def fm_near(depth: np.ndarray, intr: Mapping[str, float], plane: Tuple[np.ndarray, float], cor: Corridor,
            sup: Support) -> Dict[str, object]:
    """d-hat of one FM depth map with the given road plane (back-projection + :func:`near_from_points`)."""
    X, rows, cols = backproject(depth, intr)
    return near_from_points(X, rows, cols, heights_above_plane(X, *plane), cor, sup,
                            depth.shape[0] * depth.shape[1])


# ------------------------------------------------------------------------------------------- contact

def contact_scan(rows: np.ndarray, cols: np.ndarray, depth: np.ndarray, road: np.ndarray, d_hat: float,
                 fy: float, k: int, h_skip_m: float = 1.5, extra_px: int = 3, rule: str = "v4") -> Dict[str, object]:
    """Road-contact rows of the near window (plan 3.3).

    For every column u of the window pixels: v_b(u) = lowest window row; scan v = v_b + 1 ... down to
    v_b + ceil(fy * h_skip / d_hat) + extra_px (or the image bottom):
    - road pixel: if rows v .. v + k - 1 are all road (inside the image) -> contact at v - 0.5, else
      ``road_run_short`` (no depth condition on road pixels);
    - non-road pixel, rule "v4" (primary, user decision 2026-12-17 after the smoke run): skipped, whatever its FM
      depth (the road mask leaves a margin below vehicles in which the FM depth ramps down to the road);
    - non-road pixel, rule "v3" (control): FM depth > tau_occ = d_hat - max(1.0, 0.05 d_hat) -> continue;
      FM depth <= tau_occ -> ``occluded``; non-finite FM depth -> ``invalid_depth``;
    - scan limit / image bottom reached without contact -> ``scan_limit`` / ``image_bottom``.
    Returns per-column arrays ``u``, ``v_c`` (NaN unless contact), ``gap`` (v_first_road - v_b, NaN unless
    contact), ``reason``, the counts per reason, ``tau_occ`` and ``dv_max``.
    """
    if rule not in ("v4", "v3"):
        raise ValueError(rule)
    H = depth.shape[0]
    tau = d_hat - max(1.0, 0.05 * d_hat)
    dv_max = int(math.ceil(fy * h_skip_m / d_hat)) + int(extra_px)
    cols = np.asarray(cols, dtype=np.int64)
    us, inv = np.unique(cols, return_inverse=True)
    vbs = np.full(us.shape, -1, dtype=np.int64)
    np.maximum.at(vbs, inv, np.asarray(rows, dtype=np.int64))      # lowest window row of every column
    v_c = np.full(us.shape, np.nan)
    gap = np.full(us.shape, np.nan)
    reasons = []
    for j, u in enumerate(us):
        vb = int(vbs[j])
        last = min(vb + dv_max, H - 1)
        reason = "scan_limit" if vb + dv_max <= H - 1 else "image_bottom"
        for v in range(vb + 1, last + 1):
            if road[v, u]:
                if v + k <= H and bool(np.all(road[v:v + k, u])):
                    v_c[j] = v - 0.5
                    gap[j] = v - vb
                    reason = "contact"
                else:
                    reason = "road_run_short"
                break
            if rule == "v4":
                continue
            d = depth[v, u]
            if not np.isfinite(d) or d <= 0:
                reason = "invalid_depth"
                break
            if d <= tau:
                reason = "occluded"
                break
        reasons.append(reason)
    reasons = np.array(reasons, dtype=object)
    counts = {r: int(np.sum(reasons == r)) for r in CONTACT_REASONS}
    return {"u": us, "v_c": v_c, "gap": gap, "reason": reasons, "counts": counts, "tau_occ": tau, "dv_max": dv_max}


def contact_signal(scan: Mapping[str, object], d_hat: float, intr: Mapping[str, float],
                   indep_plane: Tuple[np.ndarray, float], fm_plane: Optional[Tuple[np.ndarray, float]],
                   min_columns: int = 5) -> Dict[str, float]:
    """S_c = log(d_hat / d_contact), S_int = log(d_hat / d_fm_road), S_plane = log(d_fm_road / d_contact)
    (plan 3.3); NaN where undefined. ``d_contact`` / ``d_fm_road`` = Z of the ray through
    (u_contact, v_contact) on the independent / FM plane."""
    nan = float("nan")
    out = {"n_contact_columns": 0, "u_contact": nan, "v_contact": nan, "d_contact": nan, "d_fm_road": nan,
           "S_c": nan, "S_int": nan, "S_plane": nan}
    ok = scan["reason"] == "contact"
    out["n_contact_columns"] = int(ok.sum())
    if ok.sum() < min_columns or not np.isfinite(d_hat):
        return out
    u = float(np.median(scan["u"][ok]))
    v = float(np.median(scan["v_c"][ok]))
    out.update(u_contact=u, v_contact=v)
    dc = float(ray_plane_depth(np.array([u]), np.array([v]), intr, *indep_plane)[0])
    out["d_contact"] = dc
    if np.isfinite(dc):
        out["S_c"] = math.log(d_hat / dc)
    if fm_plane is not None:
        df = float(ray_plane_depth(np.array([u]), np.array([v]), intr, *fm_plane)[0])
        out["d_fm_road"] = df
        if np.isfinite(df):
            out["S_int"] = math.log(d_hat / df)
            if np.isfinite(dc):
                out["S_plane"] = math.log(df / dc)
    return out


# ------------------------------------------------------------------------------------------- expansion

def bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample of a (H, W) or (H, W, C) array at float pixel positions; NaN outside [0, W-1] x [0, H-1]."""
    H, W = img.shape[:2]
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    inside = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    uc, vc = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    u0 = np.minimum(np.floor(uc).astype(np.int64), W - 2) if W > 1 else np.zeros_like(uc, dtype=np.int64)
    v0 = np.minimum(np.floor(vc).astype(np.int64), H - 2) if H > 1 else np.zeros_like(vc, dtype=np.int64)
    a, b = uc - u0, vc - v0
    if img.ndim == 3:
        a, b = a[:, None], b[:, None]
    f = img.astype(np.float64)
    out = ((1 - a) * (1 - b) * f[v0, u0] + a * (1 - b) * f[v0, u0 + 1] + (1 - a) * b * f[v0 + 1, u0]
           + a * b * f[v0 + 1, u0 + 1])
    bad = ~inside
    out = np.array(out, dtype=np.float64)
    out[bad] = np.nan
    return out


def fit_affine_irls(p: np.ndarray, q: np.ndarray, delta_px: float = 1.0, iterations: int = 50,
                    tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """Huber-IRLS fit of q = A p + b (p, q: (N, 2)); the weight of a point is 1 for residual norm <= delta,
    delta / r otherwise. Returns (A (2, 2), b (2,))."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    M = np.hstack([p, np.ones((len(p), 1))])
    w = np.ones(len(p))
    prev = None
    for _ in range(iterations):
        sw = np.sqrt(w)[:, None]
        P, *_ = np.linalg.lstsq(M * sw, q * sw, rcond=None)
        r = np.linalg.norm(M @ P - q, axis=1)
        w = np.where(r <= delta_px, 1.0, delta_px / np.maximum(r, 1e-300))
        if prev is not None and np.max(np.abs(P - prev)) < tol:
            break
        prev = P
    return P[:2].T, P[2]


def expansion_signal(rows: np.ndarray, cols: np.ndarray, flow_ts: np.ndarray, flow_st: np.ndarray,
                     depth_t: np.ndarray, depth_s: np.ndarray, cycle_max_px: float = 1.0, min_points: int = 20,
                     min_span_px: float = 10.0, delta_px: float = 1.0) -> Dict[str, float]:
    """X0-d (plan 7): ``e_hat = 1 / sqrt(|det A|)`` of the affine map t -> t-1 of the window pixels,
    ``r_FM = median depth_{t-1}(q) / depth_t(p)``, ``S_exp = log e_hat - log r_FM``.

    flow_ts: (H, W, 2) flow from frame t to frame s = t - 1 on the grid of t; flow_st: from s to t on the
    grid of s (cycle check at q = p + flow_ts(p))."""
    nan = float("nan")
    out = {"n_exp": 0, "log_e_hat": nan, "log_r_fm": nan, "S_exp": nan}
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size == 0:
        return out
    f = flow_ts[rows, cols].astype(np.float64)
    pu, pv = cols.astype(np.float64), rows.astype(np.float64)
    qu, qv = pu + f[:, 0], pv + f[:, 1]
    back = bilinear(flow_st, qu, qv)
    cyc = np.linalg.norm(f + back, axis=1)
    ok = np.isfinite(cyc) & (cyc <= cycle_max_px)
    ds = bilinear(depth_s, qu, qv)
    dt = depth_t[rows, cols].astype(np.float64)
    ok &= np.isfinite(ds) & (ds > 0) & np.isfinite(dt) & (dt > 0)
    out["n_exp"] = int(ok.sum())
    if ok.sum() < min_points or np.ptp(pv[ok]) < min_span_px or np.ptp(pu[ok]) < min_span_px:
        return out
    A, _ = fit_affine_irls(np.stack([pu[ok], pv[ok]], 1), np.stack([qu[ok], qv[ok]], 1), delta_px)
    det = float(np.linalg.det(A))
    if not det > 0:
        return out
    le = -0.5 * math.log(det)
    lr = float(np.log(np.median(ds[ok] / dt[ok])))
    out.update(log_e_hat=le, log_r_fm=lr, S_exp=le - lr)
    return out


# ------------------------------------------------------------------------------------------- statistics

def within_group_auroc(score: Sequence[float], label: Sequence[bool], group: Sequence[str]) -> Dict[str, float]:
    """Within-group AUROC (plan 5): concordance over (positive, negative) pairs of the same group, pooled over
    groups (ties count 1/2); non-finite scores are dropped. Returns auroc, pairs, groups with pairs, positives."""
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(label, dtype=bool)
    g = np.asarray(group, dtype=object)
    ok = np.isfinite(s)
    s, y, g = s[ok], y[ok], g[ok]
    num, pairs, used = 0.0, 0, 0
    for k in np.unique(g):
        m = g == k
        pos, neg = s[m & y], s[m & ~y]
        if pos.size == 0 or neg.size == 0:
            continue
        used += 1
        neg_sorted = np.sort(neg)
        lt = np.searchsorted(neg_sorted, pos, side="left")
        le = np.searchsorted(neg_sorted, pos, side="right")
        num += float(np.sum(lt) + 0.5 * np.sum(le - lt))
        pairs += pos.size * neg.size
    return {"auroc": num / pairs if pairs else float("nan"), "pairs": int(pairs), "groups": int(used),
            "positives": int(y.sum())}
