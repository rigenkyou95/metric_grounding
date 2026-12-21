"""Scene-level guarantees for alpha'-0 lower bounds (plan ``docs/alpha/alpha0_plan.md`` v2.1, Sections 1.3-1.4, 4).

Every method row gives, per frame, a log-bound ``a`` and a scale ``u > 0``:
    log d_safe(lambda) = min(log d_max, a - lambda * u),  lambda >= 0,
and a rejection score ``b`` (higher = rejected first; NaN = never rejected). Raw d_hat (row i): a = log d_hat,
u = 1, missed frames a = +inf. Per scene the risk denominator is the number of GT obstacle frames (d* <= d_max,
log d*_c = y). An accepted obstacle frame violates iff a - lambda u > y, i.e. lambda < s = (a - y) / u; rejected
frames have loss 0 and stay in the denominator (selective risk); frames with NaN b are never rejected.

- CRC: lambda_hat = the smallest lambda >= 0 with (k * mean L_s + 1) / (k + 1) <= alpha (B = 1);
- (beta, alpha) coverage: lambda_s = the smallest lambda >= 0 with L_s <= beta per calibration scene; lambda_hat =
  the ceil((k + 1)(1 - alpha))-th smallest lambda_s (inf when that rank exceeds k or the scene needs +inf).
Rejection threshold t = (1 - r) quantile of the finite b of all frames of the calibration scenes (no GT).
Usability on GT-empty frames: d_safe of accepted frames, rejected frames count as d_safe = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

_TOL = 1e-12


@dataclass
class SceneRow:
    """All frames of one scene for one method row."""

    name: str
    obstacle: np.ndarray      # bool
    y: np.ndarray             # log d*_c (obstacle frames: log d*; others log d_max)
    a: np.ndarray
    u: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        for k in ("y", "a", "u", "b"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=np.float64))
        self.obstacle = np.asarray(self.obstacle, dtype=bool)
        n = self.obstacle.size
        if any(getattr(self, k).shape != (n,) for k in ("y", "a", "u", "b")):
            raise ValueError(f"{self.name}: arrays must have equal length")
        if not self.obstacle.any():
            raise ValueError(f"{self.name}: no GT obstacle frame")
        if np.any(~(self.u > 0)) or np.any(np.isnan(self.a)) or np.any(np.isneginf(self.a)):
            raise ValueError(f"{self.name}: u must be > 0 and a finite or +inf")
        if np.any(~np.isfinite(self.y)):
            raise ValueError(f"{self.name}: y must be finite")

    @property
    def s(self) -> np.ndarray:
        """Violation thresholds of the obstacle frames (+inf for a = +inf)."""
        o = self.obstacle
        with np.errstate(invalid="ignore"):
            return np.where(np.isposinf(self.a[o]), np.inf, (self.a[o] - self.y[o]) / self.u[o])


def reject_threshold(b: np.ndarray, r: float) -> float:
    if not 0.0 <= r < 1.0:
        raise ValueError("r must be in [0, 1)")
    b = np.asarray(b, dtype=np.float64)
    b = b[np.isfinite(b)]
    if r == 0.0 or b.size == 0:
        return float("inf")
    return float(np.quantile(b, 1.0 - r))


def accepted(b: np.ndarray, t: float) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    return ~(np.isfinite(b) & (b > t))


def scene_loss(sc: SceneRow, lam: float, t: float) -> float:
    if lam < 0:
        raise ValueError("lambda must be >= 0")
    acc = accepted(sc.b[sc.obstacle], t)
    return float(np.sum(acc & (sc.s > lam)) / sc.obstacle.sum())


def _accepted_s(sc: SceneRow, t: float) -> np.ndarray:
    return sc.s[accepted(sc.b[sc.obstacle], t)]


def calibrate_crc(cal: Sequence[SceneRow], alpha: float, t: float) -> float:
    k = len(cal)
    if k == 0 or not 0 < alpha < 1:
        raise ValueError("need k >= 1 and 0 < alpha < 1")
    accs = [np.sort(_accepted_s(sc, t)) for sc in cal]
    cand = [np.zeros(1)] + [s[np.isfinite(s) & (s > 0)] for s in accs]
    lams = np.unique(np.concatenate(cand))
    tot = np.zeros(lams.shape)
    for sc, s in zip(cal, accs):
        tot += (s.size - np.searchsorted(s, lams, side="right")) / sc.obstacle.sum()
    ok = k * (tot / k) + 1.0 <= alpha * (k + 1) + _TOL
    return float(lams[int(np.argmax(ok))]) if ok.any() else float("nan")


def scene_lambda(sc: SceneRow, beta: float, t: float) -> float:
    """Smallest lambda >= 0 with L_s(lambda) <= beta (inf if impossible)."""
    s = np.sort(_accepted_s(sc, t))[::-1]
    m = int(math.floor(beta * sc.obstacle.sum() + _TOL))       # violations allowed
    if s.size <= m:
        return 0.0
    v = s[m]                                                  # the (m + 1)-th largest
    return float(max(v, 0.0)) if np.isfinite(v) else float("inf")


def calibrate_cov(cal: Sequence[SceneRow], alpha: float, beta: float, t: float) -> float:
    k = len(cal)
    rank = int(math.ceil((k + 1) * (1 - alpha) - _TOL))
    if rank > k:
        return float("nan")
    lam = np.sort([scene_lambda(sc, beta, t) for sc in cal])[rank - 1]
    return float(lam) if np.isfinite(lam) else float("nan")


def log_bound(a: np.ndarray, u: np.ndarray, lam: float, log_dmax: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.minimum(log_dmax, a - lam * u)


def evaluate(test: Sequence[SceneRow], lam: float, t: float, beta: float, d_max: float,
             taus: Sequence[float]) -> Dict[str, float]:
    nan = float("nan")
    ld = math.log(d_max)
    losses = np.array([scene_loss(sc, lam, t) for sc in test])
    obs = np.concatenate([sc.obstacle for sc in test])
    y = np.concatenate([sc.y for sc in test])
    a = np.concatenate([sc.a for sc in test])
    u = np.concatenate([sc.u for sc in test])
    b = np.concatenate([sc.b for sc in test])
    acc = accepted(b, t)
    lb = log_bound(a, u, lam, ld)
    s = np.concatenate([sc.s for sc in test])
    acc_o = acc[obs]
    viol = acc_o & (s > lam)
    fin = acc_o & np.isfinite(s)                     # missed frames (a = +inf) have no finite margin
    emp = ~obs
    out = {"risk": float(losses.mean()), "ssr": float(np.mean(losses <= beta + _TOL)),
           "cond_violation": float(viol.sum() / acc_o.sum()) if acc_o.any() else nan,
           "conservativeness_median": float(np.median(y[obs][fin] - lb[obs][fin])) if fin.any() else nan,
           "reject_rate_all": float(1.0 - acc.mean()), "reject_rate_obstacle": float(1.0 - acc_o.mean()),
           "n_obstacle": int(obs.sum()), "n_empty": int(emp.sum())}
    if emp.any():
        ds = np.where(acc[emp], np.exp(np.where(np.isfinite(lb[emp]), lb[emp], ld)), 0.0)
        out["empty_median_d_safe"] = float(np.median(ds))
        out["empty_full_clear"] = float(np.mean(ds >= d_max - 1e-9))
        for tau in taus:
            out[f"false_alarm_{int(tau)}"] = float(np.mean(ds < tau))
    else:
        out["empty_median_d_safe"] = out["empty_full_clear"] = nan
        for tau in taus:
            out[f"false_alarm_{int(tau)}"] = nan
    return out


def split_perms(n: int, n_splits: int, seed: int) -> List[np.ndarray]:
    """The scene permutations of ``run_splits`` (first k = calibration, rest = held out)."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(n_splits)]


def run_splits(scenes: Sequence[SceneRow], form: str, k: int, alpha: float, beta: float, r: float, n_splits: int,
               seed: int, d_max: float, taus: Sequence[float]) -> List[Dict[str, float]]:
    """Same permutations for every row / form / r with the same seed and scene order."""
    n = len(scenes)
    if k >= n:
        raise ValueError(f"k = {k} leaves no held-out scene (pool {n})")
    out = []
    for i, perm in enumerate(split_perms(n, n_splits, seed)):
        cal, test = [scenes[j] for j in perm[:k]], [scenes[j] for j in perm[k:]]
        t = reject_threshold(np.concatenate([sc.b for sc in cal]), r)
        lam = calibrate_crc(cal, alpha, t) if form == "crc" else calibrate_cov(cal, alpha, beta, t)
        row = {"split": i, "lambda_hat": lam, "t": t, "feasible": int(np.isfinite(lam))}
        if np.isfinite(lam):
            row.update(evaluate(test, lam, t, beta, d_max, taus))
        out.append(row)
    return out


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    nan = float("nan")
    feas = [r for r in rows if r["feasible"]]
    out: Dict[str, float] = {"splits": len(rows), "infeasible_share": 1.0 - len(feas) / len(rows) if rows else nan}
    keys = sorted({k for r in feas for k in r} - {"split", "feasible", "t", "n_obstacle", "n_empty"})
    for key in keys:
        v = np.array([r.get(key, nan) for r in feas], dtype=np.float64)
        v = v[np.isfinite(v)]
        out[f"{key}_mean"] = float(v.mean()) if v.size else nan
        out[f"{key}_p05"] = float(np.percentile(v, 5)) if v.size else nan
        out[f"{key}_p95"] = float(np.percentile(v, 95)) if v.size else nan
    return out
