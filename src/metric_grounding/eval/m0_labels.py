"""Clean polar free-space labels of M0 (plan ``docs/m/m0_plan.md`` v2, Sections 2, 3.2 and 3.3). Evaluation side only.

Input: LiDAR points in the camera frame of the current frame. No model output is read by this module.

Per angle bin the candidates are taken from near to far. A candidate is the set of obstacle-band points (height
0.5-2.0 m, inside the image ROI) within ``window_m`` of the nearest remaining point; its distance is the median range.
A candidate is rejected only when F3 fails AND nothing touches the ground below it (``foot == 0``; rule revision after
the first blind review, plan 2.2): the filter removes floating returns that no neighbour sweep confirms, and nothing
else. Persistent rain or spray stays in. F1 and F2 are still recorded per bin, as diagnostics only:
- F1: at least max(n_floor, expected_fraction * N_exp) points, where N_exp is the number of returns a 0.3 m x 0.5 m
  target would give at that sensor range; points of the neighbour bins within 0.15 m lateral distance count too;
- F2: fails when nothing touches the ground below it (no return at 0.2-0.5 m) AND at least ``pen_min`` of the beams
  through it end farther away; skipped where the sensor cannot see that height;
- F3: fails when none of the existing neighbour sweeps (0.04-0.16 s away, in the current camera frame) has at least
  ``f3_n`` points of :func:`neighbour_pool` within 3 m and 3 degrees; not applicable without a neighbour sweep.
  The pool is not cut by the image ROI and reaches beyond the sector, so that an object at its edge keeps its match.
The label of the bin is that of the FIRST candidate: clean -> obstacle at r*, rejected -> "suspect" (not scored).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..geometry.polar_profile import Sector, bin_index, path_coords, polar, sector_exit_m

NONE, CLEAN, SUSPECT = 0, 1, 2
NAN = float("nan")


@dataclass(frozen=True)
class LidarSpec:
    density_per_deg2: float          # returns per square degree of the road-facing part of the sensor's field of view
    el_min_deg: float                # lowest elevation with returns


@dataclass(frozen=True)
class Rule:
    n_floor: int = 3
    expected_fraction: float = 0.1
    target_w_m: float = 0.3
    target_h_m: float = 0.5
    foot_lo_m: float = 0.2
    foot_hi_m: float = 0.5
    foot_side_m: float = 0.2
    foot_front_m: float = 0.5
    foot_back_m: float = 1.5
    pen_min: float = 0.25
    pen_margin_m: float = 1.0
    f3_dr_m: float = 3.0
    f3_dtheta_deg: float = 3.0
    f3_n: int = 1
    f3_dh_m: float = 0.15            # height margin of the neighbour pool
    f3_r_floor_m: float = 1.0        # nearest range of the neighbour pool


@dataclass
class Frame:
    """Points of one sweep with everything the filter needs (see :func:`prepare`)."""
    X: np.ndarray
    h: np.ndarray
    theta: np.ndarray
    r: np.ndarray
    bin: np.ndarray
    roi: np.ndarray                  # bool: inside the image ROI
    az: np.ndarray                   # sensor-centred azimuth / elevation (deg) and range (m)
    el: np.ndarray
    rng: np.ndarray


def prepare(X: np.ndarray, h: np.ndarray, roi: np.ndarray, origin: np.ndarray, sec: Sector) -> Frame:
    X = np.asarray(X, dtype=np.float64)
    theta, r = polar(X)
    V = X - np.asarray(origin, dtype=np.float64)
    rng = np.linalg.norm(V, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        el = np.degrees(np.arcsin(np.clip(-V[:, 1] / rng, -1.0, 1.0)))
    return Frame(X, np.asarray(h, dtype=np.float64), theta, r, bin_index(theta, sec), np.asarray(roi, dtype=bool),
                 np.degrees(np.arctan2(V[:, 0], V[:, 2])), el, rng)


def lowest_beam(f: Frame, percentile: float = 0.5, half_az_deg: float = 20.0) -> float:
    """Lowest elevation (deg) with returns ahead of the sensor in this sweep (a low percentile, against outliers)."""
    a = (np.abs(f.az) <= half_az_deg) & (f.rng > 1.0)
    return float(np.percentile(f.el[a], percentile)) if a.any() else 0.0


def band(f: Frame, sec: Sector) -> np.ndarray:
    """Obstacle-band points of the sector: ROI, height band, range limits (all inclusive)."""
    return (f.roi & (f.bin >= 0) & (f.h >= sec.h_min_m) & (f.h <= sec.h_max_m) & (f.r >= sec.r_min_m)
            & (f.r <= sec.r_max_m))


def neighbour_pool(X: np.ndarray, h: np.ndarray, sec: Sector, rule: Rule) -> Tuple[np.ndarray, np.ndarray]:
    """(theta, r) of the points of a neighbour sweep that may confirm a candidate (F3): the obstacle band of the sector
    widened by the match window in angle and range and by ``f3_dh_m`` in height, without the image ROI."""
    theta, r = polar(X)
    m = ((np.abs(theta) <= sec.half_deg + rule.f3_dtheta_deg)
         & (r >= max(rule.f3_r_floor_m, sec.r_min_m - rule.f3_dr_m)) & (r <= sec.r_max_m + rule.f3_dr_m)
         & (h >= sec.h_min_m - rule.f3_dh_m) & (h <= sec.h_max_m + rule.f3_dh_m))
    return theta[m], r[m]


def expected_returns(range_m: float, spec: LidarSpec, rule: Rule) -> float:
    a = math.degrees(rule.target_w_m / range_m) * math.degrees(rule.target_h_m / range_m)
    return spec.density_per_deg2 * a


def penetration(f: Frame, mem: np.ndarray, rule: Rule) -> float:
    """Share of the beams inside the angular box of the cluster (5-95 % of azimuth and elevation, seen from the
    sensor) that return from behind it."""
    a0, a1 = np.percentile(f.az[mem], [5, 95])
    e0, e1 = np.percentile(f.el[mem], [5, 95])
    box = (f.az >= a0) & (f.az <= a1) & (f.el >= e0) & (f.el <= e1) & (f.X[:, 2] > 0)
    behind = box & (f.rng > f.rng[mem].max() + rule.pen_margin_m)
    return float(behind.sum() / box.sum()) if box.any() else 0.0


def foot_count(f: Frame, mem: np.ndarray, r0: float, rule: Rule) -> int:
    """Returns at 0.2-0.5 m height below / around the cluster (whole sweep, not only the ROI)."""
    side = math.degrees(rule.foot_side_m / r0)
    return int(((f.theta >= f.theta[mem].min() - side) & (f.theta <= f.theta[mem].max() + side)
                & (f.r >= r0 - rule.foot_front_m) & (f.r <= r0 + rule.foot_back_m)
                & (f.h > rule.foot_lo_m) & (f.h < rule.foot_hi_m)).sum())


def foot_visible(f: Frame, mem: np.ndarray, rule: Rule, spec: LidarSpec) -> bool:
    """Whether the sensor's lowest beams reach the top of the foot zone at the cluster's distance: the elevation of a
    point ``foot_hi_m`` above the road directly below the cluster is above ``el_min_deg``."""
    k = int(np.flatnonzero(mem)[np.argmin(f.rng[mem])])
    horiz = f.rng[k] * math.cos(math.radians(f.el[k]))
    dz = f.rng[k] * math.sin(math.radians(f.el[k])) - (f.h[k] - rule.foot_hi_m)
    return math.degrees(math.atan2(dz, horiz)) > spec.el_min_deg


def bin_profile(f: Frame, sec: Sector, rule: Rule, spec: LidarSpec,
                neighbours: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Per-bin label arrays. ``neighbours``: :func:`neighbour_pool` of each existing neighbour sweep in the current
    camera frame. ``r_first`` / ``status`` describe the first candidate, ``r_next`` is the first clean
    one, ``member`` marks the points of the first clean candidate used as r*, ``rejected`` those of all rejected
    candidates in front of the first clean one."""
    B, ob = sec.n_bins, band(f, sec)
    o = {k: np.full(B, NAN) for k in ("r_first", "r_next", "r_obs", "n", "n_exp", "pen", "foot", "h_med")}
    o |= {k: np.full(B, -1, dtype=np.int8) for k in ("f1", "f2", "f3")}         # 1 pass, 0 reject, -1 not applicable
    o["status"] = np.zeros(B, dtype=np.int8)
    member, rejected = np.zeros(len(f.r), bool), np.zeros(len(f.r), bool)
    seen = f.roi & (f.bin >= 0)
    np.fmax.at(o["r_obs"], f.bin[seen], f.r[seen])
    oi = np.flatnonzero(ob)
    for b in np.unique(f.bin[oi]):
        idx = oi[f.bin[oi] == b]
        idx = idx[np.argsort(f.r[idx], kind="stable")]
        k, first = 0, True
        while k < idx.size:
            r0 = f.r[idx[k]]
            k1 = int(np.searchsorted(f.r[idx], r0 + sec.window_m, side="left"))
            w = idx[k:k1]
            mem = np.zeros(len(f.r), bool)
            mem[w] = True
            tc = float(np.median(f.theta[w]))
            sup = ob & (f.r >= r0) & (f.r < r0 + sec.window_m) & (
                (np.abs(f.theta - tc) <= math.degrees(rule.target_w_m / 2.0 / r0)) | (f.bin == b))
            n, ne = int(sup.sum()), expected_returns(float(np.median(f.rng[w])), spec, rule)
            f1 = n >= max(rule.n_floor, rule.expected_fraction * ne)
            pen, foot = penetration(f, mem, rule), foot_count(f, mem, r0, rule)
            f2 = (not (foot == 0 and pen >= rule.pen_min)) if foot_visible(f, mem, rule, spec) else None
            f3 = (any(int(((np.abs(t - tc) <= rule.f3_dtheta_deg) & (np.abs(r - r0) <= rule.f3_dr_m)).sum())
                      >= rule.f3_n for t, r in neighbours) if len(neighbours) else None)
            ok = not (f3 is False and foot == 0)                     # f1 and f2 are diagnostics
            rm = float(np.median(f.r[w]))
            if first:
                first = False
                for key, v in (("r_first", rm), ("n", n), ("n_exp", ne), ("pen", pen), ("foot", foot),
                               ("h_med", float(np.median(f.h[w])))):
                    o[key][b] = v
                for key, v in (("f1", f1), ("f2", f2), ("f3", f3)):
                    o[key][b] = -1 if v is None else int(v)
                o["status"][b] = CLEAN if ok else SUSPECT
            if ok:
                o["r_next"][b] = rm
                member[w] = True
                break
            rejected[w] = True
            k = k1
    o["member"], o["rejected"] = member, rejected
    return o


def r_star(p: Dict[str, np.ndarray]) -> np.ndarray:
    """r* of the primary label: the first candidate where it is clean, NaN otherwise."""
    return np.where(p["status"] == CLEAN, p["r_first"], NAN)


def truth_intervals(status: int, r: float, r_obs: float, sec: Sector) -> Optional[Dict[str, Tuple[float, float]]]:
    """Radial truth of one bin (plan 3.2), or None when the bin is not scored (suspect, or no return at all).
    With an obstacle everything behind r* + window is occluded up to r_max and r_obs plays no role; without one the
    range beyond r_obs is not scored."""
    if status == SUSPECT or (status == NONE and not math.isfinite(r_obs)):
        return None
    if status == CLEAN:
        e = min(r + sec.window_m, sec.r_max_m)
        return {"free": (sec.r_min_m, r), "occupied": (r, e), "occluded": (e, sec.r_max_m)}
    return {"free": (sec.r_min_m, min(max(r_obs, sec.r_min_m), sec.r_max_m))}


def front_share(f: Frame, uv: np.ndarray, mem: np.ndarray, gap_m: float = 1.0, pad_px: float = 2.0) -> float:
    """Share of the ROI returns inside the image box of a cluster (5-95 % of its pixels, padded) that are more than
    ``gap_m`` nearer than the cluster: the camera may not see the cluster (plan 5.2, class 1)."""
    lo, hi = np.percentile(uv[mem], [5, 95], axis=0)
    box = f.roi & ((uv >= lo - pad_px) & (uv <= hi + pad_px)).all(axis=1)
    return float((box & (f.r < f.r[mem].min() - gap_m)).sum() / box.sum())


def overtop_cells(f: Frame, r: np.ndarray, sec: Sector, cell_m: float = 0.5, road_m: float = 0.2) -> Tuple[int, int]:
    """(cells behind r* + window with a road return in the ROI, all such cells) over the bins with an obstacle."""
    hit = tot = 0
    road = f.roi & (np.abs(f.h) <= road_m)
    for b in np.flatnonzero(np.isfinite(r)):
        lo = r[b] + sec.window_m
        n = int(math.floor((sec.r_max_m - lo) / cell_m))
        if n <= 0:
            continue
        q = f.r[road & (f.bin == b) & (f.r > lo)]
        i = np.floor((q - lo) / cell_m).astype(int)
        hit += np.unique(i[i < n]).size
        tot += n
    return hit, tot


def first_on_path(f: Frame, use: np.ndarray, kappa: float, half_m: float, sec: Sector, min_points: int = 3) -> float:
    """Arc length of the first obstacle inside |d| <= half_m: the first 1 m window (starting at a point) with at least
    ``min_points`` of the points ``use``; NaN when there is none before the path leaves the sector or r_max."""
    s, d = path_coords(f.X[use, 0], f.X[use, 2], kappa)
    s = np.sort(s[(np.abs(d) <= half_m) & (s >= sec.r_min_m) & (s <= min(sec.r_max_m, sector_exit_m(kappa, sec)))])
    n = np.searchsorted(s, s + sec.window_m, side="left") - np.arange(s.size)
    k = np.flatnonzero(n >= min_points)
    return float(s[k[0]]) if k.size else NAN


def pick_frames(n: int, cap: int) -> List[int]:
    """At most ``cap`` evenly spaced indices of 0..n-1, first and last included."""
    return list(range(n)) if n <= cap else np.unique(np.round(np.linspace(0, n - 1, cap)).astype(int)).tolist()


def neighbour_indices(times: np.ndarray, i: int, lo: float = 0.04, hi: float = 0.16) -> List[int]:
    """Existing neighbours of sweep i in the ORIGINAL sequence: i - 1 and i + 1 when their time distance is in
    [lo, hi] seconds."""
    return [j for j in (i - 1, i + 1) if 0 <= j < len(times) and lo <= abs(float(times[j] - times[i])) <= hi]
