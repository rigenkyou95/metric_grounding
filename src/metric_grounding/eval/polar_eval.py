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


def _mean_loss_steps(scenes: Sequence[SceneBins]):
    """Candidate lambdas (0 and every positive margin) and the mean scene loss at each of them."""
    S = [sc.steps() for sc in scenes]
    m, w = np.concatenate([a for a, _ in S]), np.concatenate([b for _, b in S]) / len(S)
    lams = np.unique(np.concatenate([[0.0], m[m > 0]]))
    o = np.argsort(m, kind="stable")
    tail = np.concatenate([np.cumsum(w[o][::-1])[::-1], [0.0]])                 # tail[i] = weight of margins i..
    return lams, tail[np.searchsorted(m[o], lams, side="right")]


def pool_lambda(scenes: Sequence[SceneBins], alpha: float) -> float:
    """Limit reading: smallest lambda >= 0 with mean loss <= alpha, no finite-sample correction."""
    lams, loss = _mean_loss_steps(scenes)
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


def frame_areas(r_safe: np.ndarray, r_star: np.ndarray, status: np.ndarray, r_obs: np.ndarray,
                sec: Sector) -> Dict[str, float]:
    """Areas of one frame (plan 3.3, 3.4): free truth, free declared, wrong occupied / occluded declared, and the
    number of scored bins. Bins without truth are left out of every term."""
    st = np.asarray(status)
    c, e = st == CLEAN, (st == NONE) & np.isfinite(r_obs)
    free_end = np.where(c, r_star, np.where(e, np.clip(r_obs, sec.r_min_m, sec.r_max_m), sec.r_min_m))
    lo, s = sec.r_min_m, np.clip(r_safe, sec.r_min_m, sec.r_max_m)
    occ_end = np.minimum(np.where(c, r_star, 0.0) + sec.window_m, sec.r_max_m)
    return {"free_truth": float(ring(lo, free_end, sec).sum()),
            "free_declared": float(ring(lo, np.minimum(s, free_end), sec).sum()),
            "wrong_occupied": float(ring(r_star[c], np.minimum(s[c], occ_end[c]), sec).sum()),
            "wrong_occluded": float(ring(occ_end[c], s[c], sec).sum()), "bins": int((c | e).sum())}


def u_area(a: Dict[str, float]) -> float:
    return a["free_declared"] / a["free_truth"] if a["free_truth"] > 0 else float("nan")


def l_area(a: Dict[str, float]) -> float:
    d = a["free_declared"] + a["wrong_occupied"] + a["wrong_occluded"]
    return (a["wrong_occupied"] + a["wrong_occluded"]) / d if d > 0 else 0.0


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


def cluster_bootstrap(x: np.ndarray, n: int = 10_000, seed: int = 0) -> List[float]:
    """[mean, 2.5 %, 97.5 %] of per-scene values, scenes resampled with replacement."""
    x = np.asarray(x, dtype=np.float64)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(axis=1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
