"""Leave-one-rig-out linear probe of M0 (plan ``docs/m/m0_plan.md`` v2, Section 5.4). Trains on LiDAR-derived labels,
so it lives on the evaluation side; applying a fitted probe is ``verify/m0_method`` (no ground truth, GT guard).

``fit_transform`` / ``fit_probe`` take TRAINING-rig arrays only; the held-out rig is touched by ``apply`` alone. The
standardisation, the PCA and the coefficients come from the 85 % part of the training scenes, C from the 15 % part,
without a refit.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..verify.m0_method import Transform, predict, token_columns, token_strips  # noqa: F401  (application side)


def split_scenes(scenes: Sequence[str], fit_share: float, seed: int) -> Tuple[List[str], List[str]]:
    """Seeded split of the sorted unique scene names of one rig into (fit, select)."""
    names = sorted(set(scenes))
    p = np.random.default_rng(seed).permutation(len(names))
    k = int(round(fit_share * len(names)))
    return sorted(names[i] for i in p[:k]), sorted(names[i] for i in p[k:])


def fit_transform(G: np.ndarray, T: Optional[np.ndarray], w: np.ndarray, n_pca: int = 64,
                  block: int = 8192) -> Transform:
    """Weighted standardisation of the geometry group, plus a weighted PCA of the tokens (exact eigendecomposition,
    sign fixed so that the largest-magnitude entry of every axis is positive). The token mean and covariance are
    accumulated over blocks of rows, so ``T`` may be a fp16 (memory-mapped) array and only one block is held in float64."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    tr = Transform(np.zeros(0), np.ones(0), G.shape[1])
    if T is not None:
        parts = [slice(i, i + block) for i in range(0, len(T), block)]
        tr.pca_mean = sum(w[s] @ np.asarray(T[s], dtype=np.float64) for s in parts)
        cov = np.zeros((T.shape[1], T.shape[1]))
        for s in parts:
            D = (np.asarray(T[s], dtype=np.float64) - tr.pca_mean) * np.sqrt(w[s])[:, None]
            cov += D.T @ D
        _, V = np.linalg.eigh(cov)
        V = V[:, ::-1][:, :n_pca]
        tr.basis = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    Z = tr.raw(G, T, block)
    tr.mean = w @ Z
    sd = np.sqrt(w @ (Z - tr.mean) ** 2)
    tr.std = np.where(sd > 1e-9, sd, 1.0)
    return tr


def rig_weights(rig: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
    """Equal total weight per training rig, and per class inside each rig when ``y`` is given."""
    key = np.asarray(rig).astype(str) if y is None else np.char.add(np.asarray(rig).astype(str),
                                                                    np.where(np.asarray(y) > 0, "|1", "|0"))
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    return 1.0 / n[inv] * len(key) / len(n)


def fit_probe(Z_fit, y_fit, w_fit, Z_sel, y_sel, w_sel, Cs: Sequence[float]) -> Dict[str, object]:
    """Logistic regression for every C on the 85 % part; C by the weighted log-loss of the 15 % part (ties: smaller C).
    When the 85 % part holds one class only, the model is the constant 1e-6 or 1 - 1e-6 (C = NaN)."""
    from sklearn.linear_model import LogisticRegression

    y_fit, y_sel = np.asarray(y_fit).astype(int), np.asarray(y_sel).astype(int)
    if y_fit.min() == y_fit.max():
        return {"loss": float("nan"), "C": float("nan"), "coef": np.zeros(Z_fit.shape[1]),
                "intercept": float(np.log(1e6 - 1) * (1 if y_fit[0] else -1))}
    best = None
    for C in sorted(Cs):
        m = LogisticRegression(C=float(C), max_iter=2000, tol=1e-6).fit(Z_fit, y_fit, sample_weight=w_fit)
        p = np.clip(m.predict_proba(Z_sel)[:, 1], 1e-7, 1 - 1e-7)
        loss = float(-(w_sel * np.where(y_sel > 0, np.log(p), np.log(1 - p))).sum() / np.sum(w_sel))
        if best is None or loss < best["loss"]:
            best = {"loss": loss, "C": float(C), "coef": m.coef_[0].copy(), "intercept": float(m.intercept_[0])}
    return best


def balanced_error(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean of the two class error rates; NaN when a class is missing."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    if y.all() or not y.any():
        return float("nan")
    return float(0.5 * ((~pred[y]).mean() + pred[~y].mean()))
