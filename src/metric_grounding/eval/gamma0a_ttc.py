"""gamma-0a geometry and kinematics: time-to-contact events in the ego corridor from AV2 labels.

Plan ``docs/gamma/gamma0a_plan.md`` v2 (D-A31.3). Evaluation-side statistics on AV2 Sensor TRAIN labels only (no
model, no images, no LiDAR). Frames:

- E: AV2 egovehicle frame (axes checked by V1, plan 1.2); W: AV2 city frame (``city_SE3_egovehicle``: W <- E);
- C: front-centre camera frame, +Z forward along the optical axis, +Y down (CLAUDE.md Section 5);
  ``egovehicle_SE3_sensor``: E <- C, i.e. p_E = R_EC p_C + t_EC.

Corridor (plan 2, X0 primary geometry): |X_C| <= half_width, z_min <= Z_C <= z_max, height above ground
h = z_E - z_g in [h_min, h_max]. Distance d = camera Z. Time to contact TTC = d / v_c with the closing speed v_c from
a local linear regression of the camera-relative object-centre position in W (plan 3.3).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------------- rotations / SE3


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz quaternions (normalised here) -> (..., 3, 3) rotation matrices."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.empty(q.shape[:-1] + (3, 3))
    r[..., 0, 0] = 1 - 2 * (y * y + z * z)
    r[..., 0, 1] = 2 * (x * y - w * z)
    r[..., 0, 2] = 2 * (x * z + w * y)
    r[..., 1, 0] = 2 * (x * y + w * z)
    r[..., 1, 1] = 1 - 2 * (x * x + z * z)
    r[..., 1, 2] = 2 * (y * z - w * x)
    r[..., 2, 0] = 2 * (x * z - w * y)
    r[..., 2, 1] = 2 * (y * z + w * x)
    r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def slerp(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Spherical linear interpolation of wxyz quaternions, (N, 4), (N, 4), (N,) -> (N, 4); shortest path."""
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    dot = np.sum(q0 * q1, axis=-1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)
    dot = np.abs(dot)
    u = np.asarray(u, np.float64)
    out = np.empty_like(q0)
    lin = dot > 0.9995
    if np.any(lin):
        v = q0[lin] + u[lin, None] * (q1[lin] - q0[lin])
        out[lin] = v / np.linalg.norm(v, axis=-1, keepdims=True)
    s = ~lin
    if np.any(s):
        th0 = np.arccos(np.clip(dot[s], -1.0, 1.0))
        th = th0 * u[s]
        a = np.sin(th0 - th) / np.sin(th0)
        b = np.sin(th) / np.sin(th0)
        out[s] = a[:, None] * q0[s] + b[:, None] * q1[s]
    return out


def interpolate_poses(pose_ts: np.ndarray, pose_q: np.ndarray, pose_t: np.ndarray,
                      query_ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate W <- E poses at ``query_ts`` (ns): translation linear, rotation SLERP.

    Returns (R (Q, 3, 3), t (Q, 3), valid (Q,)). Queries outside [pose_ts[0], pose_ts[-1]] are invalid (no
    extrapolation); their R / t are NaN.
    """
    pose_ts = np.asarray(pose_ts, np.int64)
    query_ts = np.asarray(query_ts, np.int64)
    if pose_ts.size == 0 or np.any(np.diff(pose_ts) <= 0):
        raise ValueError("pose timestamps must be non-empty and strictly increasing")
    valid = (query_ts >= pose_ts[0]) & (query_ts <= pose_ts[-1])
    nq = query_ts.size
    R = np.full((nq, 3, 3), np.nan)
    t = np.full((nq, 3), np.nan)
    if np.any(valid):
        qv = query_ts[valid]
        hi = np.searchsorted(pose_ts, qv, side="left")
        hi = np.clip(hi, 0, pose_ts.size - 1)
        exact = pose_ts[hi] == qv
        lo = np.where(exact, hi, hi - 1)
        lo = np.clip(lo, 0, pose_ts.size - 1)
        span = (pose_ts[hi] - pose_ts[lo]).astype(np.float64)
        u = np.where(span > 0, (qv - pose_ts[lo]).astype(np.float64) / np.where(span > 0, span, 1.0), 0.0)
        qi = slerp(pose_q[lo], pose_q[hi], u)
        R[valid] = quat_to_rot(qi)
        t[valid] = pose_t[lo] + u[:, None] * (pose_t[hi] - pose_t[lo])
    return R, t, valid


def cuboid_corners(t_obj: np.ndarray, q_obj: np.ndarray, lwh: np.ndarray) -> np.ndarray:
    """(N, 3), (N, 4) wxyz, (N, 3) -> (N, 8, 3) corners in the parent frame (av2 convention: centre +- lwh / 2)."""
    signs = np.array([[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], np.float64)
    local = signs[None, :, :] * (np.asarray(lwh, np.float64)[:, None, :] / 2.0)
    R = quat_to_rot(q_obj)
    return np.einsum("nij,nkj->nki", R, local) + np.asarray(t_obj, np.float64)[:, None, :]


# --------------------------------------------------------------------------------------------- camera geometry


def ego_to_cam(p_e: np.ndarray, R_ec: np.ndarray, t_ec: np.ndarray) -> np.ndarray:
    """Points in E -> C, given E <- C (p_E = R_ec p_C + t_ec). Works on (..., 3)."""
    return (np.asarray(p_e, np.float64) - t_ec) @ R_ec


def cam_point_at_height(x_c: float, z_c: float, z_e: float, R_ec: np.ndarray, t_ec: np.ndarray) -> np.ndarray:
    """Camera-frame point with given X_C, Z_C whose egovehicle height is ``z_e`` (solves the z row for Y_C)."""
    r = R_ec[2]
    if abs(r[1]) < 0.5:
        raise ValueError("camera Y axis is not close to vertical; V1 should have stopped the run")
    y_c = (z_e - r[0] * x_c - r[2] * z_c - t_ec[2]) / r[1]
    return np.array([x_c, y_c, z_c], np.float64)


def in_image(p_c: np.ndarray, fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> np.ndarray:
    """Pinhole visibility of camera-frame points (..., 3): Z > 0 and pixel inside [0, W) x [0, H)."""
    p = np.asarray(p_c, np.float64)
    z = p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * p[..., 0] / z + cx
        v = fy * p[..., 1] / z + cy
    return (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)


# --------------------------------------------------------------------------------------------- 2-D polygons


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull of 2-D points (monotone chain); collinear points removed."""
    pts = sorted(set(map(tuple, np.asarray(points, np.float64).tolist())))
    if len(pts) <= 2:
        return np.array(pts, np.float64).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], np.float64)


def clip_polygon_rect(poly: np.ndarray, xmin: float, xmax: float, zmin: float, zmax: float) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex polygon (K, 2) in (X, Z) to a closed axis-aligned rectangle."""
    out = [tuple(p) for p in np.asarray(poly, np.float64)]
    for axis, bound, keep_ge in ((0, xmin, True), (0, xmax, False), (1, zmin, True), (1, zmax, False)):
        if not out:
            break
        inp, out = out, []

        def inside(p):
            return p[axis] >= bound if keep_ge else p[axis] <= bound

        for i in range(len(inp)):
            cur, prev = inp[i], inp[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(_intersect(prev, cur, axis, bound))
                out.append(cur)
            elif inside(prev):
                out.append(_intersect(prev, cur, axis, bound))
    return np.array(out, np.float64).reshape(-1, 2)


def _intersect(a, b, axis, bound):
    s = (bound - a[axis]) / (b[axis] - a[axis])
    p = [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])]
    p[axis] = bound
    return tuple(p)


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """Area centroid of a polygon (K, 2); vertex mean when the area is (near) zero."""
    p = np.asarray(poly, np.float64)
    if len(p) < 3:
        return p.mean(axis=0)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    c = x * yn - xn * y
    a = c.sum() / 2.0
    if abs(a) < 1e-12:
        return p.mean(axis=0)
    return np.array([((x + xn) * c).sum() / (6 * a), ((y + yn) * c).sum() / (6 * a)])


def corridor_footprint(corners_c: np.ndarray, half_width: float, z_min: float,
                       z_max: float) -> Optional[np.ndarray]:
    """Intersection of the cuboid's (X_C, Z_C) footprint hull with the corridor rectangle, or None if empty."""
    hull = convex_hull(corners_c[:, [0, 2]])
    if len(hull) < 3:
        return None
    clipped = clip_polygon_rect(hull, -half_width, half_width, z_min, z_max)
    if len(clipped) == 0:
        return None
    return clipped


def object_in_corridor(corners_e: np.ndarray, corners_c: np.ndarray, cor: Dict, z_g: float,
                       R_ec: np.ndarray, t_ec: np.ndarray, intr: Tuple[float, float, float, float, int, int]):
    """Corridor membership, nearest-face distance and height-aware visibility of one cuboid (plan 2).

    Returns None when the cuboid is outside the corridor, else a dict with ``d`` (min Z_C of the clipped footprint),
    ``visible`` (any of 6 points at heights h_lo, mid, h_hi above the nearest vertex and the centroid of the clipped
    footprint projects into the image), ``nearest_c`` (camera point at mid height above the nearest vertex),
    ``h_lo``, ``h_hi``.
    """
    h = corners_e[:, 2] - z_g
    h_lo = max(float(h.min()), cor["h_min_m"])
    h_hi = min(float(h.max()), cor["h_max_m"])
    if h_lo > h_hi:
        return None
    poly = corridor_footprint(corners_c, cor["half_width_m"], cor["z_min_m"], cor["z_max_m"])
    if poly is None:
        return None
    k = int(np.argmin(poly[:, 1]))
    nearest, centroid = poly[k], polygon_centroid(poly)
    pts = [cam_point_at_height(xz[0], xz[1], hh + z_g, R_ec, t_ec)
           for xz in (nearest, centroid) for hh in (h_lo, 0.5 * (h_lo + h_hi), h_hi)]
    vis = bool(np.any(in_image(np.array(pts), *intr)))
    return {"d": float(poly[k, 1]), "visible": vis, "nearest_c": pts[1], "h_lo": h_lo, "h_hi": h_hi}


# --------------------------------------------------------------------------------------------- kinematics


def segment_ids(ts_ns: np.ndarray, gap_lo_s: float, gap_hi_s: float) -> np.ndarray:
    """Segment index per sorted timestamp: neighbours with gap in [gap_lo, gap_hi] s stay in one segment."""
    ts = np.asarray(ts_ns, np.int64)
    if ts.size == 0:
        return np.zeros(0, np.int64)
    gaps = np.diff(ts).astype(np.float64) * 1e-9
    brk = (gaps < gap_lo_s - 1e-9) | (gaps > gap_hi_s + 1e-9)
    return np.concatenate([[0], np.cumsum(brk)]).astype(np.int64)


def local_linear_slope(ts_ns: np.ndarray, y: np.ndarray, seg: np.ndarray, window: int) -> np.ndarray:
    """First-order Savitzky-Golay slope (least-squares line over ``window`` frames) per sample, within segments.

    The window is centred and shifted inward at segment ends; it never crosses a segment boundary. Segments
    shorter than ``window`` give NaN. ``y`` is (N,) or (N, D); returns the same shape (units of y per second).
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    t = np.asarray(ts_ns, np.int64)
    yy = np.asarray(y, np.float64)
    one_d = yy.ndim == 1
    if one_d:
        yy = yy[:, None]
    out = np.full(yy.shape, np.nan)
    n = t.size
    start = 0
    while start < n:
        end = start
        while end + 1 < n and seg[end + 1] == seg[start]:
            end += 1
        L = end - start + 1
        if L >= window:
            for i in range(start, end + 1):
                a = min(max(i - window // 2, start), end - window + 1)
                tw = (t[a:a + window] - t[i]).astype(np.float64) * 1e-9
                tc = tw - tw.mean()
                yw = yy[a:a + window]
                out[i] = (tc[:, None] * (yw - yw.mean(axis=0))).sum(axis=0) / (tc * tc).sum()
        start = end + 1
    return out[:, 0] if one_d else out


def extract_events(ts_ns: np.ndarray, qualifies: np.ndarray, join_max_gap_s: float,
                   min_duration_s: float) -> List[Tuple[int, int]]:
    """Runs of qualifying frames of one track (sorted by time), joined when neighbouring qualifying frames are at
    most ``join_max_gap_s`` apart; a run is an event when last - first >= ``min_duration_s``. Returns index pairs
    (first, last) into the input arrays."""
    idx = np.flatnonzero(np.asarray(qualifies, bool))
    events: List[Tuple[int, int]] = []
    if idx.size == 0:
        return events
    ts = np.asarray(ts_ns, np.int64)
    run_start = prev = idx[0]
    for i in idx[1:]:
        if (ts[i] - ts[prev]) * 1e-9 <= join_max_gap_s + 1e-9:
            prev = i
            continue
        if (ts[prev] - ts[run_start]) * 1e-9 >= min_duration_s - 1e-9:
            events.append((int(run_start), int(prev)))
        run_start = prev = i
    if (ts[prev] - ts[run_start]) * 1e-9 >= min_duration_s - 1e-9:
        events.append((int(run_start), int(prev)))
    return events


def closing_speed(v_rel: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """v_c = -v_rel . u for unit direction u (rows); positive when approaching."""
    u = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    return -np.sum(v_rel * u, axis=-1)


def ttc(d: np.ndarray, v_c: np.ndarray) -> np.ndarray:
    """TTC = d / v_c for v_c > 0, +inf otherwise. NaN when d or v_c is NaN, or when d <= 0 (object reference point
    at or behind the camera plane, e.g. the centre of a long vehicle in the ``dist_center`` row)."""
    d, v = np.broadcast_arrays(np.asarray(d, np.float64), np.asarray(v_c, np.float64))
    out = np.full(d.shape, np.inf)
    pos = v > 0
    out[pos] = d[pos] / v[pos]
    out[np.isnan(v) | np.isnan(d) | (d <= 0)] = np.nan
    return out


def yaw_of(R: np.ndarray) -> np.ndarray:
    """Heading of the E x-axis in W (rad), from (N, 3, 3)."""
    return np.arctan2(R[:, 1, 0], R[:, 0, 0])


def abs_yaw_deg(q: np.ndarray) -> np.ndarray:
    """|yaw| in [0, 180] deg of the x axis of rotations given as (N, 4) wxyz quaternions (heading of a cuboid
    relative to the parent frame's +x; used by the post-hoc oncoming diagnostic)."""
    return np.abs(np.degrees(yaw_of(quat_to_rot(np.asarray(q, np.float64).reshape(-1, 4)))))


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def bin_label(x: float, edges: Sequence[float], unit: str = "") -> str:
    """Label of the left-closed bin of ``x`` given inner edges e1 < e2 < ...: <e1, e1-e2, ..., >=ek."""
    e = list(edges)
    if x < e[0]:
        return f"<{e[0]:g}{unit}"
    for lo, hi in zip(e[:-1], e[1:]):
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}{unit}"
    return f">={e[-1]:g}{unit}"
