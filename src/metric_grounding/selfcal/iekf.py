"""Iterated EKF with Huber-weighted blocks and a chi-square gate (T9, plan Section 3 / 6.1).

- :func:`predict`: random walk, ``P += Q dt`` on the first three state components.
- :func:`augment` / :func:`marginalize`: stochastic clone of ``l`` for the temporal block.
- :func:`gate`: per block, the prior innovation's Mahalanobis distance squared with
  ``S = J P J^T + R`` against ``chi2_d(p_gate)``.
- :func:`iterated_update`: Gauss-Newton on the MAP cost
  ``||x - x0||^2_P0 + sum_b rho(||z_b - h_b(x)||_{R_b})`` with IRLS Huber weights per block
  (threshold ``sqrt(chi2_d(p_huber))``, weight ``min(1, k / u)``, ``R_b / w``), recomputed at
  every iteration. Posterior ``P = (I - K J) P0`` at the last iterate and weights.

No ground truth is used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import chi2

from metric_grounding.selfcal.measurements import IDX_L, Measurement

_CHI2_CACHE: Dict[tuple, float] = {}


def chi2_ppf(p: float, d: int) -> float:
    key = (float(p), int(d))
    if key not in _CHI2_CACHE:
        _CHI2_CACHE[key] = float(chi2.ppf(p, d))
    return _CHI2_CACHE[key]


def predict(x: np.ndarray, P: np.ndarray, q: Sequence[float], dt: float):
    """Random walk on ``(l, phi, psi)``; a clone component (index 3), if present, is static."""
    if not dt >= 0:
        raise ValueError(f"dt must be >= 0, got {dt}")
    P = P.copy()
    for i, qi in enumerate(q):
        P[i, i] += float(qi) * float(dt)
    return x.copy(), P


def augment(x: np.ndarray, P: np.ndarray):
    """Append a clone of ``l``: ``x_a = (x, l)``, covariance ``[[P, P e], [e^T P, P_ll]]``."""
    n = x.size
    xa = np.concatenate([x, [x[IDX_L]]])
    Pa = np.zeros((n + 1, n + 1))
    Pa[:n, :n] = P
    Pa[:n, n] = P[:, IDX_L]
    Pa[n, :n] = P[IDX_L, :]
    Pa[n, n] = P[IDX_L, IDX_L]
    return xa, Pa


def marginalize(x: np.ndarray, P: np.ndarray, n: int = 3):
    return x[:n].copy(), P[:n, :n].copy()


def mahalanobis2(e: np.ndarray, S: np.ndarray) -> float:
    return float(e @ np.linalg.solve(S, e))


def gate(x: np.ndarray, P: np.ndarray, m: Measurement, p_gate: float):
    """``(accepted, d2)`` of a block against the prior."""
    e = m.z - m.h(x)
    J = m.jacobian(x)
    S = J @ P @ J.T + m.R
    d2 = mahalanobis2(e, S)
    return bool(np.isfinite(d2) and d2 <= chi2_ppf(p_gate, m.d)), d2


@dataclass
class UpdateResult:
    x: np.ndarray
    P: np.ndarray
    iterations: int
    converged: bool
    weights: List[float] = field(default_factory=list)
    residual_norms: List[float] = field(default_factory=list)


def iterated_update(x0: np.ndarray, P0: np.ndarray, blocks: Sequence[Measurement],
                    p_huber: float = 0.95, max_iter: int = 10,
                    tol: float = 1e-10) -> UpdateResult:
    """Joint robust iterated EKF update over ``blocks`` (see module docstring)."""
    if not blocks:
        return UpdateResult(x=x0.copy(), P=P0.copy(), iterations=0, converged=True)
    z = np.concatenate([b.z for b in blocks])
    ks = [np.sqrt(chi2_ppf(p_huber, b.d)) for b in blocks]
    Rinv_chol = [np.linalg.cholesky(np.linalg.inv(b.R)) for b in blocks]
    x = x0.copy()
    converged = False
    it = 0
    weights = [1.0] * len(blocks)
    norms = [0.0] * len(blocks)
    for it in range(1, max_iter + 1):
        hs = [b.h(x) for b in blocks]
        J = np.vstack([b.jacobian(x) for b in blocks])
        for i, b in enumerate(blocks):
            r = b.z - hs[i]
            u = float(np.linalg.norm(Rinv_chol[i].T @ r))
            norms[i] = u
            weights[i] = 1.0 if u <= ks[i] else ks[i] / u
        R = _block_diag([b.R / w for b, w in zip(blocks, weights)])
        S = J @ P0 @ J.T + R
        K = np.linalg.solve(S.T, (P0 @ J.T).T).T
        x_new = x0 + K @ (z - np.concatenate(hs) - J @ (x0 - x))
        step = float(np.max(np.abs(x_new - x)))
        x = x_new
        if step < tol:
            converged = True
            break
    hs = [b.h(x) for b in blocks]
    J = np.vstack([b.jacobian(x) for b in blocks])
    for i, b in enumerate(blocks):
        u = float(np.linalg.norm(Rinv_chol[i].T @ (b.z - hs[i])))
        norms[i] = u
        weights[i] = 1.0 if u <= ks[i] else ks[i] / u
    R = _block_diag([b.R / w for b, w in zip(blocks, weights)])
    S = J @ P0 @ J.T + R
    K = np.linalg.solve(S.T, (P0 @ J.T).T).T
    I = np.eye(P0.shape[0])
    A = I - K @ J
    P = A @ P0 @ A.T + K @ R @ K.T          # Joseph form (= (I - K J) P0 for this K)
    P = 0.5 * (P + P.T)
    return UpdateResult(x=x, P=P, iterations=it, converged=converged, weights=list(weights),
                        residual_norms=list(norms))


def _block_diag(mats: Sequence[np.ndarray]) -> np.ndarray:
    n = sum(m.shape[0] for m in mats)
    out = np.zeros((n, n))
    i = 0
    for m in mats:
        k = m.shape[0]
        out[i:i + k, i:i + k] = m
        i += k
    return out
