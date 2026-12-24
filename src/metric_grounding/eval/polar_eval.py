"""Risk, usability, calibration and the uniform rejection rule of M0 (plan ``docs/m/m0_plan.md`` v2, Sections 3-5).
Evaluation side only (uses r*).

Per bin the violation margin is m = log(min(r_max, r_dil) / r*); the bin violates at lambda iff m > lambda and it is not
rejected. The scene loss L_seg is a weighted sum of violating bins, with weight 1 / (obstacle frames x segments of the
frame x bins of the segment), so every calibration below works on (m, w) pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..geometry.polar_profile import Sector
from .m0_labels import CLEAN, NONE

_TOL = 1e-12


def segments(r_star: np.ndarray, status: np.ndarray, join_m: float = 1.0) -> np.ndarray:
    """Segment id per bin (-1 = no scored obstacle): adjacent clean bins join when |delta r*| <= join_m; empty and
    suspect bins break segments."""
    out, k = np.full(len(r_star), -1, dtype=np.int64), -1
    for i in range(len(r_star)):
        if status[i] != CLEAN:
            continue
        if i == 0 or status[i - 1] != CLEAN or abs(r_star[i] - r_star[i - 1]) > join_m:
            k += 1
        out[i] = k
    return out


def frame_weights(r_star: np.ndarray, status: np.ndarray, join_m: float = 1.0) -> np.ndarray:
    """Bin weights of one frame, summing to 1 on an obstacle frame and to 0 on an empty frame."""
    g = segments(r_star, status, join_m)
    w = np.zeros(len(g))
    if g.max() >= 0:
        n = np.bincount(g[g >= 0])
        w[g >= 0] = 1.0 / (len(n) * n[g[g >= 0]])
    return w


def margins(r_dil: np.ndarray, r_star: np.ndarray, status: np.ndarray, sec: Sector) -> np.ndarray:
    """log(min(r_max, r_dil) / r*) on clean bins, -inf elsewhere."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.log(np.minimum(sec.r_max_m, r_dil) / r_star)
    return np.where(np.asarray(status) == CLEAN, m, -np.inf)


@dataclass
class SceneBins:
    """All bins of the scored frames of one scene, arrays (F, B)."""
    name: str
    m: np.ndarray
    w: np.ndarray                    # frame weights; the scene divides by its number of obstacle frames
    reject: Optional[np.ndarray] = None

    @property
    def n_obstacle(self) -> int:
        return int((self.w.sum(axis=1) > 0).sum())

    def steps(self):
        """Sorted margins of the bins that can violate, and their scene weights."""
        k = (self.w > 0) & (True if self.reject is None else ~self.reject)
        o = np.argsort(self.m[k], kind="stable")
        return self.m[k][o], self.w[k][o] / self.n_obstacle

    def loss(self, lam: float) -> float:
        m, w = self.steps()
        return float(w[m > lam].sum())


def _mean_loss_steps(scenes: Sequence[SceneBins], share: Optional[Sequence[float]] = None):
    """Candidate lambdas (0 and every positive margin) and the mean scene loss at each of them. ``share``: weight of
    each scene, summing to 1 (default: equal)."""
    S = [sc.steps() for sc in scenes]
    share = np.full(len(S), 1.0 / len(S)) if share is None else np.asarray(share, dtype=np.float64)
    m, w = np.concatenate([a for a, _ in S]), np.concatenate([b * k for (_, b), k in zip(S, share)])
    lams = np.unique(np.concatenate([[0.0], m[m > 0]]))
    o = np.argsort(m, kind="stable")
    tail = np.concatenate([np.cumsum(w[o][::-1])[::-1], [0.0]])                 # tail[i] = weight of margins i..
    return lams, tail[np.searchsorted(m[o], lams, side="right")]


def pool_lambda(scenes: Sequence[SceneBins], alpha: float, share: Optional[Sequence[float]] = None) -> float:
    """Limit reading: smallest lambda >= 0 with mean loss <= alpha, no finite-sample correction."""
    lams, loss = _mean_loss_steps(scenes, share)
    return float(lams[int(np.argmax(loss <= alpha + _TOL))])


def crc_lambda(cal: Sequence[SceneBins], alpha: float) -> float:
    """CRC: smallest lambda >= 0 with (k mean + 1) / (k + 1) <= alpha; NaN when k is too small."""
    k = len(cal)
    lams, loss = _mean_loss_steps(cal)
    ok = k * loss + 1.0 <= alpha * (k + 1) + _TOL
    return float(lams[int(np.argmax(ok))]) if ok.any() else float("nan")


# ------------------------------------------------------------------------------------------- areas

def ring(r0, r1, sec: Sector) -> np.ndarray:
    """Area of one bin between two ranges (0 when r1 <= r0)."""
    r0, r1 = np.asarray(r0, dtype=np.float64), np.asarray(r1, dtype=np.float64)
    return 0.5 * math.radians(sec.bin_deg) * np.maximum(0.0, np.maximum(r1, r0) ** 2 - r0 ** 2)


def free_end(r_star: np.ndarray, status: np.ndarray, r_obs: np.ndarray, sec: Sector) -> np.ndarray:
    """Far end of the true "visible free" interval of every bin (plan 3.2); r_min for bins without truth."""
    st = np.asarray(status)
    with np.errstate(invalid="ignore"):
        e = np.where((st == NONE) & np.isfinite(r_obs), np.clip(r_obs, sec.r_min_m, sec.r_max_m), sec.r_min_m)
    return np.where(st == CLEAN, r_star, e)


def scored_bins(status: np.ndarray, r_obs: np.ndarray) -> np.ndarray:
    """Bins with truth: a clean obstacle, or no obstacle and at least one return."""
    st = np.asarray(status)
    return (st == CLEAN) | ((st == NONE) & np.isfinite(r_obs))


def frame_areas(r_safe: np.ndarray, r_star: np.ndarray, status: np.ndarray, r_obs: np.ndarray,
                sec: Sector) -> Dict[str, np.ndarray]:
    """Areas per frame (plan 3.3, 3.4) of arrays (..., B): free truth, free declared, wrong occupied / occluded
    declared, and the number of scored bins. Bins without truth are left out of every term."""
    c, end = np.asarray(status) == CLEAN, free_end(r_star, status, r_obs, sec)
    lo, s = sec.r_min_m, np.clip(r_safe, sec.r_min_m, sec.r_max_m)
    occ_end = np.minimum(end + sec.window_m, sec.r_max_m)
    return {"free_truth": ring(lo, end, sec).sum(-1), "free_declared": ring(lo, np.minimum(s, end), sec).sum(-1),
            "wrong_occupied": np.where(c, ring(end, np.minimum(s, occ_end), sec), 0.0).sum(-1),
            "wrong_occluded": np.where(c, ring(occ_end, s, sec), 0.0).sum(-1),
            "bins": scored_bins(status, r_obs).sum(-1)}


def u_area(a: Dict[str, np.ndarray]) -> np.ndarray:
    """Usable share of the true free area; NaN where there is none."""
    t = np.asarray(a["free_truth"], dtype=np.float64)
    return np.divide(a["free_declared"], t, out=np.full(t.shape, np.nan), where=t > 0)


def l_area(a: Dict[str, np.ndarray]) -> np.ndarray:
    w = np.asarray(a["wrong_occupied"] + a["wrong_occluded"], dtype=np.float64)
    d = a["free_declared"] + w
    return np.divide(w, d, out=np.zeros(w.shape), where=d > 0)


def radial_cells(r_safe: np.ndarray, r_star: np.ndarray, status: np.ndarray, r_obs: np.ndarray, sec: Sector,
                 cell_m: float = 0.5) -> Dict[str, np.ndarray]:
    """Cells of the second probe target (plan 5.4) of arrays (F, B): radial cells of ``cell_m`` that start at or behind
    r_safe and lie completely in the true "visible free" or "occluded" part. The occupied metre, unobserved ranges,
    cells cut by a border and bins without truth are left out. Returns frame, bin, centre range, occluded."""
    lo = sec.r_min_m + cell_m * np.arange(int(round((sec.r_max_m - sec.r_min_m) / cell_m)))
    hi, end = lo + cell_m, free_end(r_star, status, r_obs, sec)[..., None]
    c = (np.asarray(status) == CLEAN)[..., None]
    occ = c & (lo >= end + sec.window_m - 1e-9)
    keep = (lo >= np.asarray(r_safe)[..., None] - 1e-9) & (occ | (hi <= end + 1e-9))
    f, b, j = np.nonzero(keep)
    return {"frame": f, "bin": b, "r": lo[j] + cell_m / 2.0, "occluded": occ[f, b, j]}


# ------------------------------------------------------------------------------------------- rejection, occ2d

def select_reject(score: np.ndarray, scene: Sequence, frame: Sequence, bin_: Sequence, frac: float = 0.10) -> np.ndarray:
    """Exactly floor(frac * N) of the N scoreable bins: highest score first, ties by scene, frame, bin ascending."""
    s = np.asarray(score, dtype=np.float64)
    if np.isnan(s).any():
        raise ValueError("NaN rejection score")
    out = np.zeros(len(s), dtype=bool)
    o = np.lexsort((np.asarray(bin_), np.asarray(frame), np.asarray(scene), -s))
    out[o[:int(math.floor(frac * len(s) + 1e-9))]] = True
    return out


def log_edges(sec: Sector, n: int = 8) -> np.ndarray:
    e = np.exp(np.linspace(math.log(sec.r_min_m), math.log(sec.r_max_m), n + 1))
    e[0], e[-1] = sec.r_min_m, sec.r_max_m
    return e


def occ2d(p: np.ndarray, r_dil: np.ndarray, sec: Sector) -> np.ndarray:
    """Sum of the first-hit probabilities (N, J) of the log segments whose FAR edge is <= min(r_max, r_dil)."""
    far = log_edges(sec, p.shape[1])[1:]
    return np.where(far[None, :] <= np.minimum(sec.r_max_m, np.asarray(r_dil))[:, None] + 1e-9, p, 0.0).sum(axis=1)


def first_hit_targets(r_star: np.ndarray, status: np.ndarray, r_obs: np.ndarray, sec: Sector, n: int = 8):
    """``(y, use)`` (N, n): y = the first obstacle lies in segment j. Clean bins use every segment; empty bins are
    negatives only for fully observed segments (far edge <= r_obs); suspect bins are not used."""
    e = log_edges(sec, n)
    rs, st, ro = np.asarray(r_star)[:, None], np.asarray(status)[:, None], np.asarray(r_obs)[:, None]
    with np.errstate(invalid="ignore"):
        inside = (rs >= e[:-1]) & ((rs < e[1:]) | (e[1:] >= sec.r_max_m))
        return (st == CLEAN) & inside, (st == CLEAN) | ((st == NONE) & (e[1:] <= ro))


def front_flags(front: np.ndarray, min_share: float = 0.05) -> Dict[str, np.ndarray]:
    """Class 1 test of the error decomposition (plan 5.2): ``front`` = share of clearly nearer LiDAR returns in the image
    box of the r* cluster. NaN (no return at all in that box) gives no evidence of an occluder and counts as NOT
    occluded; ``undefined`` marks those bins so that they are reported."""
    f = np.asarray(front, dtype=np.float64)
    return {"front": np.where(np.isnan(f), 0.0, f) >= min_share, "undefined": np.isnan(f)}


def violation_class(front: bool, fixed_by_plane: bool, log_ratio: float, seen: bool) -> str:
    """Ordered error class of a violating bin (plan 5.2). ``log_ratio`` = median log(FM range / LiDAR range) at the
    pixels of the r* cluster after scaling."""
    if front:
        return "occlusion"
    if fixed_by_plane:
        return "plane"
    if not seen or log_ratio > math.log(1.5):
        return "missed"
    if log_ratio > math.log(1.1):
        return "radial"
    return "support"


# ------------------------------------------------------------------------------------------- bootstrap

def lambda_grid(sec: Sector, step: float, exact: Sequence[float] = ()) -> np.ndarray:
    """0, step, 2 step, ... up to the first value >= log(r_max / r_min) (nothing violates there), plus ``exact``."""
    n = int(math.ceil(math.log(sec.r_max_m / sec.r_min_m) / step)) + 1
    return np.unique(np.concatenate([np.arange(n) * step, np.asarray(exact, dtype=np.float64)]))


def _until(i: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """Sum of the weights w of the items with g < i, for g = 0..n-1."""
    return np.cumsum(np.bincount(i, w, n + 1)[::-1])[::-1][1:]


def loss_curve(bins: SceneBins, grid: np.ndarray) -> np.ndarray:
    """``bins.loss`` at every grid value."""
    m, w = bins.steps()
    return _until(np.searchsorted(grid, m, side="left"), w, len(grid))


def usable_curve(r_dil: np.ndarray, reject: Optional[np.ndarray], r_star: np.ndarray, status: np.ndarray,
                 r_obs: np.ndarray, sec: Sector, grid: np.ndarray) -> np.ndarray:
    """Scene mean of U_area at every grid value, arrays (F, B). A bin declares its whole free truth up to ``end`` while
    r_dil exp(-lambda) >= end, then (r_dil^2 exp(-2 lambda) - r_min^2), and nothing once r_min is reached; each part is
    a sum over bins between two grid positions."""
    lo2, end = sec.r_min_m ** 2, free_end(r_star, status, r_obs, sec)
    free = np.maximum(end ** 2 - lo2, 0.0)
    total = free.sum(1)
    k = (free > 0) & (True if reject is None else ~reject)
    v = np.broadcast_to((1.0 / np.where(total > 0, total, np.inf) / (total > 0).sum())[:, None], k.shape)[k]
    s = np.minimum(sec.r_max_m, r_dil[k])
    a = np.searchsorted(grid, np.log(s / end[k]), side="left")
    b = np.searchsorted(grid, np.log(s / sec.r_min_m), side="left")
    part = lambda w: _until(b, w, len(grid)) - _until(a, w, len(grid))                                 # noqa: E731
    return _until(a, v * free[k], len(grid)) + np.exp(-2.0 * grid) * part(v * s ** 2) - lo2 * part(v)


def scene_resamples(n_scenes: int, n: int, seed: int) -> np.ndarray:
    """(n, S) counts of every scene in n resamples with replacement (same draws as :func:`cluster_bootstrap`)."""
    i = np.random.default_rng(seed).integers(0, n_scenes, (n, n_scenes))
    return np.stack([(i == s).sum(1) for s in range(n_scenes)], 1).astype(np.float64)


def recalibrated(counts: np.ndarray, loss: np.ndarray, usable: np.ndarray, grid: np.ndarray, alpha: float,
                 block: int = 1000):
    """Per resample the limit lambda of that resample (smallest grid value with mean loss <= alpha) and the mean U_area
    at it. ``loss`` / ``usable`` = curves (S, G). Resampling ``counts`` shared by two rows keeps them paired."""
    lam, u = np.empty(len(counts)), np.empty(len(counts))
    for i in range(0, len(counts), block):
        c = counts[i:i + block] / counts.shape[1]
        g = np.argmax(c @ loss <= alpha + _TOL, axis=1)
        lam[i:i + block], u[i:i + block] = grid[g], np.einsum("ns,sn->n", c, usable[:, g])
    return lam, u


def cluster_bootstrap(x: np.ndarray, n: int = 10_000, seed: int = 0) -> List[float]:
    """[mean, 2.5 %, 97.5 %] of fixed per-scene values, scenes resampled with replacement (no re-calibration)."""
    x = np.asarray(x, dtype=np.float64)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(axis=1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
