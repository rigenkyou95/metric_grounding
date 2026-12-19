"""Zp-C probes (plan ``docs/z/zp_plan.md`` v2, Section 2.5). numpy only.

Probe: features standardised with the training mean and std (std 0 -> 1), projected on the top ``k`` principal
components of the standardised training matrix (k = min(128, n - 1, d)), then an l2-penalised logistic regression on
the (unwhitened) component scores, ``P(y=1) = sigmoid(b + Z w)``, penalty ``0.5 * lambda * |w|^2``, intercept not
penalised, Newton iterations. lambda is chosen on the training data only, by the pooled out-of-fold log-loss over
the given folds (first minimum on ties), then the probe is refitted on all training rows.

``block_permutation``: the unstratified scene-block permutation of the plan (P1c Section 5 lesson): the label blocks
of the groups (rows of a group contiguous, in time order) are concatenated in a random group order and laid over the
rows in their original order. Groups of unequal length therefore receive a label sequence that crosses block
boundaries; within-block temporal structure is kept and the marginal label rate is exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

EPS = 1e-12


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


@dataclass
class Projection:
    mu: np.ndarray
    sd: np.ndarray
    V: np.ndarray            # (d, k)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd) @ self.V


def fit_projection(X: np.ndarray, k_max: int = 128) -> Projection:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    k = int(min(k_max, X.shape[0] - 1, X.shape[1]))
    if k < 1:
        raise ValueError("need at least two rows")
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Projection(mu, sd, Vt[:k].T)


def _penalised_loss(A: np.ndarray, y: np.ndarray, beta: np.ndarray, pen: np.ndarray) -> float:
    z = A @ beta
    return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(pen * beta * beta))


def fit_logistic_l2(Z: np.ndarray, y: np.ndarray, lam: float, tol: float = 1e-8, max_iter: int = 500) -> np.ndarray:
    """beta = (b, w) of the penalised logistic regression on Z (not re-standardised).

    Damped Newton: direction from the (ridge-stabilised) Hessian, step by Armijo backtracking on the penalised
    negative log-likelihood (c = 1e-4, halving), so the iteration decreases the convex objective monotonically even
    where ``p (1 - p) -> 0`` (near-separable data, small lambda) and the intercept is unpenalised. With both classes
    present and lambda > 0 the objective is strictly convex and coercive, so the minimiser is unique. Converged when
    max |gradient| <= tol * n. One class only: ValueError (callers handle it).
    """
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if y.min() == y.max():
        raise ValueError("labels of one class only")
    A = np.column_stack([np.ones(n), Z])
    pen = np.full(A.shape[1], float(lam))
    pen[0] = 0.0
    p0 = float(y.mean())
    beta = np.zeros(A.shape[1])
    beta[0] = np.log(p0 / (1 - p0))
    f = _penalised_loss(A, y, beta, pen)
    for _ in range(max_iter):
        p = _sigmoid(A @ beta)
        grad = A.T @ (p - y) + pen * beta
        if np.max(np.abs(grad)) <= tol * n:
            return beta
        w = p * (1 - p)
        H = (A * w[:, None]).T @ A + np.diag(pen)
        H[np.diag_indices_from(H)] += 1e-10 * (1.0 + np.trace(H) / H.shape[0])
        try:
            d = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            d = -np.linalg.lstsq(H, grad, rcond=None)[0]
        slope = float(grad @ d)
        if not np.isfinite(slope) or slope >= 0:          # not a descent direction: steepest descent
            d, slope = -grad, -float(grad @ grad)
        t = 1.0
        for _ in range(60):
            f_new = _penalised_loss(A, y, beta + t * d, pen)
            if f_new <= f + 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            raise RuntimeError("logistic regression: line search failed")
        beta = beta + t * d
        if f - f_new <= 1e-15 * max(1.0, abs(f)) and np.max(np.abs(t * d)) <= 1e-12:
            return beta                                 # no further progress at machine precision
        f = f_new
    raise RuntimeError("logistic regression did not converge")


def predict(beta: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return _sigmoid(beta[0] + np.asarray(Z, dtype=np.float64) @ beta[1:])


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class ProbeCV:
    """Projections of every training fold and of the full training matrix, cached for refits on new labels."""

    def __init__(self, X: np.ndarray, fold_of_row: Sequence[int], lambdas: Sequence[float], k_max: int = 128):
        self.X = np.asarray(X, dtype=np.float64)
        self.fold = np.asarray(fold_of_row, dtype=np.int64)
        self.lambdas = [float(v) for v in lambdas]
        self.folds = sorted(set(self.fold.tolist()))
        self.proj = {f: fit_projection(self.X[self.fold != f], k_max) for f in self.folds}
        self.Ztr = {f: self.proj[f](self.X[self.fold != f]) for f in self.folds}
        self.Zva = {f: self.proj[f](self.X[self.fold == f]) for f in self.folds}
        self.full = fit_projection(self.X, k_max)
        self.Zfull = self.full(self.X)

    def oof_logloss(self, y: np.ndarray) -> List[float]:
        y = np.asarray(y, dtype=bool)
        out = []
        for lam in self.lambdas:
            p = np.empty(len(y))
            for f in self.folds:
                tr, va = self.fold != f, self.fold == f
                if y[tr].all() or (~y[tr]).all():
                    p[va] = y[tr].mean()
                    continue
                p[va] = predict(fit_logistic_l2(self.Ztr[f], y[tr], lam), self.Zva[f])
            out.append(log_loss(p, y))
        return out

    def fit(self, y: np.ndarray) -> Dict[str, object]:
        """lambda by pooled out-of-fold log-loss, refit on all rows. Labels of one class only: constant model
        (intercept = logit of the clipped rate, no lambda), so a degenerate permutation or label cannot crash."""
        y = np.asarray(y, dtype=bool)
        if y.all() or (~y).all():
            r = min(max(float(y.mean()), 1e-6), 1 - 1e-6)
            beta = np.zeros(self.Zfull.shape[1] + 1)
            beta[0] = np.log(r / (1 - r))
            return {"lambda": float("nan"), "oof_logloss": [float("nan")] * len(self.lambdas), "beta": beta,
                    "constant": True}
        ll = self.oof_logloss(y)
        j = int(np.argmin(ll))
        beta = fit_logistic_l2(self.Zfull, y, self.lambdas[j])
        return {"lambda": self.lambdas[j], "oof_logloss": ll, "beta": beta, "constant": False}

    def predict(self, model: Dict[str, object], X: np.ndarray) -> np.ndarray:
        return predict(model["beta"], self.full(X))


def group_folds(groups: Sequence[str], k: int, seed: int) -> np.ndarray:
    """Fold index per row: k folds of whole groups (unique names sorted, shuffled with ``default_rng(seed)``);
    k <= 0 or k >= number of groups: one fold per group (leave-one-group-out)."""
    g = np.asarray(groups, dtype=object)
    names = sorted(set(g.tolist()))
    if k <= 0 or k >= len(names):
        m = {n: i for i, n in enumerate(names)}
    else:
        order = np.random.default_rng(int(seed)).permutation(len(names))
        m = {}
        for f, part in enumerate(np.array_split(order, k)):
            for i in part:
                m[names[int(i)]] = f
    return np.array([m[x] for x in g.tolist()], dtype=np.int64)


def block_permutation(groups: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Index array p (labels y[p]): group blocks concatenated in a random group order, laid over the rows."""
    g = np.asarray(groups, dtype=object)
    names = list(dict.fromkeys(g.tolist()))
    rows = {n: np.flatnonzero(g == n) for n in names}
    for n, r in rows.items():
        if not np.array_equal(r, np.arange(r[0], r[0] + r.size)):
            raise ValueError(f"rows of group {n} are not contiguous")
    order = rng.permutation(len(names))
    src = np.concatenate([rows[names[int(i)]] for i in order])
    dst = np.concatenate([rows[n] for n in names])
    p = np.empty(g.size, dtype=np.int64)
    p[dst] = src
    return p
