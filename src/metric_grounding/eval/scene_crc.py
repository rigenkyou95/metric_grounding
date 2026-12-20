"""Scene-level conformal risk control on a lower bound d_safe = d_hat * exp(-q), q >= 0 (plan
``docs/alpha/alpha_precheck_plan.md`` v2, Section 4.3; the delta protocol, reused by alpha'-0).

Per scene, the frames are the GT obstacle frames (d* <= d_max, missed frames included); their number N_s is the fixed
denominator. Each frame has s = log(d_hat / d*) (+inf when missed) and b = log d_hat (NaN when missed). Frames with
finite b above a rejection threshold t are rejected: their loss is 0 and they stay in the denominator (standard
selective risk). An accepted frame has loss 1{s > q} (d_safe > d*); a missed frame cannot be rejected and always has
loss 1. The scene loss L_s(q) = sum(loss) / N_s lies in [0, 1] (bound B = 1) and is non-increasing in q and in the
rejection rate.

Calibration on k scenes: q_hat = the smallest q >= 0 with (k * mean_s L_s(q) + B) / (k + 1) <= alpha; the candidates
are 0 and the finite positive s of the accepted calibration frames. q_hat = 0 means d_safe = d_hat. NaN = infeasible
(the missed frames alone exceed the bound, or k < 1 / alpha - 1). The rejection threshold is the (1 - r) quantile of b
over all frames with a finite d_hat of the calibration scenes (no GT used), r = 0: no rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

B = 1.0
_TOL = 1e-12


@dataclass
class Scene:
    """One scene: ``s`` and ``b`` of its GT obstacle frames; ``b_all`` = log d_hat of all its frames with a
    finite d_hat (GT obstacle or not), for the rejection threshold and the rejection rate."""

    name: str
    s: np.ndarray
    b: np.ndarray
    b_all: np.ndarray

    def __post_init__(self):
        self.s = np.asarray(self.s, dtype=np.float64)
        self.b = np.asarray(self.b, dtype=np.float64)
        self.b_all = np.asarray(self.b_all, dtype=np.float64)
        if self.s.shape != self.b.shape or self.s.size == 0:
            raise ValueError(f"{self.name}: s and b must be non-empty and of equal length")
        miss = np.isposinf(self.s)
        if np.any(miss & np.isfinite(self.b)) or np.any(~miss & ~np.isfinite(self.b)):
            raise ValueError(f"{self.name}: b must be NaN exactly on the missed frames (s = +inf)")
        if np.any(np.isnan(self.s)) or np.any(np.isneginf(self.s)):
            raise ValueError(f"{self.name}: s must be finite or +inf")
        if np.any(~np.isfinite(self.b_all)):
            raise ValueError(f"{self.name}: b_all must be finite")


def reject_threshold(b_all: np.ndarray, r: float) -> float:
    """(1 - r) quantile (numpy linear) of the finite log d_hat values; +inf when r = 0 or no values."""
    if not 0.0 <= r < 1.0:
        raise ValueError("r must be in [0, 1)")
    b_all = np.asarray(b_all, dtype=np.float64)
    if r == 0.0 or b_all.size == 0:
        return float("inf")
    return float(np.quantile(b_all, 1.0 - r))


def accepted(b: np.ndarray, t: float) -> np.ndarray:
    """A frame is rejected only when its b is finite and > t; missed frames (b NaN) are always accepted."""
    b = np.asarray(b, dtype=np.float64)
    return ~(np.isfinite(b) & (b > t))


def scene_loss(sc: Scene, q: float, t: float) -> float:
    """L_s(q) for one scene (selective risk with the fixed denominator)."""
    if q < 0:
        raise ValueError("q must be >= 0")
    acc = accepted(sc.b, t)
    return float(np.sum(acc & (sc.s > q)) / sc.s.size)


def mean_loss_curve(scenes: Sequence[Scene], qs: np.ndarray, t: float) -> np.ndarray:
    """mean_s L_s(q) for each q in ``qs`` (vectorised; counts s > q by binary search)."""
    qs = np.asarray(qs, dtype=np.float64)
    tot = np.zeros(qs.shape)
    for sc in scenes:
        acc_s = np.sort(sc.s[accepted(sc.b, t)])
        tot += (acc_s.size - np.searchsorted(acc_s, qs, side="right")) / sc.s.size
    return tot / len(scenes)


def calibrate(scenes: Sequence[Scene], alpha: float, t: float) -> float:
    """q_hat >= 0 (NaN = infeasible) on the calibration scenes ``scenes`` with rejection threshold ``t``."""
    k = len(scenes)
    if k == 0 or not 0 < alpha < 1:
        raise ValueError("need k >= 1 and 0 < alpha < 1")
    cand = [np.zeros(1)]
    for sc in scenes:
        s = sc.s[accepted(sc.b, t)]
        cand.append(s[np.isfinite(s) & (s > 0)])
    qs = np.unique(np.concatenate(cand))
    R = mean_loss_curve(scenes, qs, t)
    ok = k * R + B <= alpha * (k + 1) + _TOL
    if not ok.any():
        return float("nan")
    return float(qs[int(np.argmax(ok))])


def evaluate(scenes: Sequence[Scene], q: float, t: float) -> Dict[str, float]:
    """Held-out quantities for a fixed q and t: selective risk (scene mean of L_s), conditional violation rate
    on accepted frames, conservativeness median log(d*/d_safe) = q - s over accepted non-missed frames, rejection
    rates over all finite-d_hat frames and over GT obstacle frames."""
    nan = float("nan")
    risk = float(np.mean([scene_loss(sc, q, t) for sc in scenes]))
    s = np.concatenate([sc.s for sc in scenes])
    b = np.concatenate([sc.b for sc in scenes])
    b_all = np.concatenate([sc.b_all for sc in scenes])
    acc = accepted(b, t)
    viol = acc & (s > q)
    fin = acc & np.isfinite(s)
    return {"risk": risk,
            "cond_violation": float(viol.sum() / acc.sum()) if acc.any() else nan,
            "conservativeness_median": float(np.median(q - s[fin])) if fin.any() else nan,
            "reject_rate_all": float(np.mean(b_all > t)) if b_all.size else nan,
            "reject_rate_obstacle": float(1.0 - acc.mean()),
            "missed_share": float(np.mean(np.isposinf(s)))}


def run_splits(scenes: Sequence[Scene], k: int, alpha: float, r: float, n_splits: int, seed: int
               ) -> List[Dict[str, float]]:
    """``n_splits`` random calibration / held-out splits (k calibration scenes, the rest held out; numpy
    default_rng(seed) permutations of the scenes in the given order, so the same seed gives the same splits for
    every r). One dict per split: q_hat (NaN = infeasible), t, the held-out quantities (NaN when infeasible) and
    the held-out risk of the raw d_hat (q = 0, no rejection)."""
    n = len(scenes)
    if k >= n:
        raise ValueError(f"k = {k} leaves no held-out scene (pool {n})")
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_splits):
        perm = rng.permutation(n)
        cal = [scenes[j] for j in perm[:k]]
        test = [scenes[j] for j in perm[k:]]
        t = reject_threshold(np.concatenate([sc.b_all for sc in cal]), r)
        q = calibrate(cal, alpha, t)
        row = {"split": i, "q_hat": q, "t": t, "feasible": int(np.isfinite(q)),
               "risk_raw": evaluate(test, 0.0, float("inf"))["risk"]}
        if np.isfinite(q):
            row.update(evaluate(test, q, t))
        else:
            row.update({k_: float("nan") for k_ in ("risk", "cond_violation", "conservativeness_median",
                                                     "reject_rate_all", "reject_rate_obstacle", "missed_share")})
        out.append(row)
    return out


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Mean and 5-95 % range over feasible splits of each held-out quantity; infeasible share."""
    nan = float("nan")
    feas = [r for r in rows if r["feasible"]]
    out: Dict[str, float] = {"splits": len(rows), "infeasible_share": 1.0 - len(feas) / len(rows) if rows else nan}
    for key in ("q_hat", "risk", "cond_violation", "conservativeness_median", "reject_rate_all",
                "reject_rate_obstacle", "risk_raw"):
        src = rows if key == "risk_raw" else feas
        v = np.array([r[key] for r in src], dtype=np.float64)
        v = v[np.isfinite(v)]
        out[f"{key}_mean"] = float(v.mean()) if v.size else nan
        out[f"{key}_p05"] = float(np.percentile(v, 5)) if v.size else nan
        out[f"{key}_p95"] = float(np.percentile(v, 95)) if v.size else nan
    return out
