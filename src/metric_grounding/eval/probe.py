"""P1c probes: ridge regression with scene-grouped CV, the analytic total score and the stratified scene-block
label permutation (plan ``docs/p1/p1bc_plan.md`` 3.2 and 3.4). numpy only.

Ridge: features standardised with the training-fold mean and std (std 0 -> 1), intercept = training mean of y,
coefficients ``V diag(s / (s^2 + lambda)) U^T (y - mean y)`` from the SVD of the standardised training matrix (the
closed form of ``min ||y - b - Xw||^2 + lambda ||w||^2`` with an unpenalised intercept). ``CVRidge`` caches the SVD of
every training fold and of the full matrix, so that refits for new label vectors (the permutation control) only cost
matrix products. lambda = argmin of the pooled validation MSE (first on ties).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np


def scene_folds(scenes: Sequence[str], k: int, seed: int) -> Dict[str, int]:
    """Scene -> fold: unique scene names sorted, shuffled with ``default_rng(seed)``, split with ``array_split``."""
    names = sorted(set(scenes))
    order = np.random.default_rng(int(seed)).permutation(len(names))
    out = {}
    for f, part in enumerate(np.array_split(order, k)):
        for i in part:
            out[names[int(i)]] = f
    return out


class _Fit:
    """Standardisation and SVD of one training matrix."""

    def __init__(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = (X - self.mu) / self.sd
        self.U, self.s, self.Vt = np.linalg.svd(Z, full_matrices=False)

    def coef(self, y: np.ndarray, lam: float) -> tuple:
        y = np.asarray(y, dtype=np.float64)
        b = float(y.mean())
        w = self.Vt.T @ ((self.s / (self.s ** 2 + lam)) * (self.U.T @ (y - b)))
        return w, b

    def predict(self, X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd) @ w + b


def ridge_fit_predict(X_train: np.ndarray, y: np.ndarray, lam: float, X_test: np.ndarray) -> np.ndarray:
    f = _Fit(X_train)
    w, b = f.coef(y, lam)
    return f.predict(X_test, w, b)


class CVRidge:
    def __init__(self, X: np.ndarray, fold_of_row: np.ndarray, lambdas: Sequence[float]):
        self.X = np.asarray(X, dtype=np.float64)
        self.fold = np.asarray(fold_of_row)
        self.lambdas = [float(x) for x in lambdas]
        self.k = int(self.fold.max()) + 1
        self.fits = [_Fit(self.X[self.fold != f]) for f in range(self.k)]
        self.full = _Fit(self.X)

    def cv_mse(self, y: np.ndarray) -> List[float]:
        y = np.asarray(y, dtype=np.float64)
        sse = np.zeros(len(self.lambdas))
        for f, fit in enumerate(self.fits):
            tr, va = self.fold != f, self.fold == f
            for j, lam in enumerate(self.lambdas):
                w, b = fit.coef(y[tr], lam)
                sse[j] += float(np.sum((fit.predict(self.X[va], w, b) - y[va]) ** 2))
        return list(sse / y.size)

    def select_and_fit(self, y: np.ndarray) -> dict:
        mse = self.cv_mse(y)
        j = int(np.argmin(mse))
        w, b = self.full.coef(y, self.lambdas[j])
        return {"lambda": self.lambdas[j], "cv_mse": mse, "w": w, "b": b}

    def predict(self, model: Mapping, X: np.ndarray) -> np.ndarray:
        return self.full.predict(X, model["w"], model["b"])


def total_score(y_scale: np.ndarray, y_struct: np.ndarray) -> np.ndarray:
    """Predicted relative scale error plus predicted scale-aligned AbsRel: (exp(y_scale) - 1) + exp(y_struct)."""
    return np.expm1(np.asarray(y_scale, dtype=np.float64)) + np.exp(np.asarray(y_struct, dtype=np.float64))


def stratified_block_permutation(scene_of_row: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Row index array ``p`` such that ``y[p]`` gives every scene the whole label sequence of another scene of the same
    length (a random permutation of the scenes within each length stratum; order inside a scene kept). Rows of a scene
    must be contiguous and in time order."""
    s = np.asarray(scene_of_row)
    names = list(dict.fromkeys(s.tolist()))
    rows = {n: np.flatnonzero(s == n) for n in names}
    for n, r in rows.items():
        if r.size and not np.array_equal(r, np.arange(r[0], r[0] + r.size)):
            raise ValueError(f"rows of scene {n} are not contiguous")
    strata: Dict[int, List[str]] = {}
    for n in names:
        strata.setdefault(rows[n].size, []).append(n)
    p = np.empty(s.size, dtype=np.int64)
    for size in sorted(strata):
        group = strata[size]
        perm = rng.permutation(len(group))
        for dst, src in zip(group, (group[int(i)] for i in perm)):
            p[rows[dst]] = rows[src]
    return p
