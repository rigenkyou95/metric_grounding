"""Leave-one-rig-out linear probe of M0 (plan ``docs/m/m0_plan.md`` v2, Section 5.4). Trains on LiDAR-derived labels,
so it lives on the evaluation side.

``fit_transform`` / ``fit_probe`` take TRAINING-rig arrays only; the held-out rig is touched by ``apply`` alone. The
standardisation, the PCA and the coefficients come from the 85 % part of the training scenes, C from the 15 % part,
without a refit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def split_scenes(scenes: Sequence[str], fit_share: float, seed: int) -> Tuple[List[str], List[str]]:
    """Seeded split of the sorted unique scene names of one rig into (fit, select)."""
    names = sorted(set(scenes))
    p = np.random.default_rng(seed).permutation(len(names))
    k = int(round(fit_share * len(names)))
    return sorted(names[i] for i in p[:k]), sorted(names[i] for i in p[k:])


def token_columns(theta_edges_deg: np.ndarray, fx: float, cx: float, n_cols: int, patch: int = 14) -> np.ndarray:
    """(bins, n_cols) weights: overlap of the image strip of each angle bin with every token column, rows summing to 1
    (zero when the strip is outside the image). X / Z = (u - cx) / fx, so the strip does not depend on the row."""
    u = cx + fx * np.tan(np.radians(np.asarray(theta_edges_deg, dtype=np.float64))) + 0.5       # pixel-edge units
    lo, hi = np.arange(n_cols) * patch, (np.arange(n_cols) + 1) * patch
    w = np.clip(np.minimum(u[1:, None], hi) - np.maximum(u[:-1, None], lo), 0.0, None)
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)


def token_strips(tokens: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(rows, cols, C) tokens -> (bins, 3 C): upper / middle / lower third of the rows, averaged, concatenated."""
    t = np.asarray(tokens, dtype=np.float32)
    return np.concatenate([weights.astype(np.float32) @ part.mean(axis=0) for part in np.array_split(t, 3, axis=0)], 1)


@dataclass
class Transform:
    mean: np.ndarray
    std: np.ndarray
    n_geo: int
    pca_mean: Optional[np.ndarray] = None
    basis: Optional[np.ndarray] = None

    def raw(self, G: np.ndarray, T: Optional[np.ndarray]) -> np.ndarray:
        if self.basis is None:
            return np.asarray(G, dtype=np.float64)
        return np.concatenate([G, (np.asarray(T, dtype=np.float64) - self.pca_mean) @ self.basis], axis=1)

    def apply(self, G: np.ndarray, T: Optional[np.ndarray] = None) -> np.ndarray:
        return (self.raw(G, T) - self.mean) / self.std


def fit_transform(G: np.ndarray, T: Optional[np.ndarray], w: np.ndarray, n_pca: int = 64) -> Transform:
    """Weighted standardisation of the geometry group, plus a weighted PCA of the tokens (exact eigendecomposition,
    sign fixed so that the largest-magnitude entry of every axis is positive)."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    tr = Transform(np.zeros(0), np.ones(0), G.shape[1])
    if T is not None:
        T = np.asarray(T, dtype=np.float64)
        tr.pca_mean = w @ T
        D = T - tr.pca_mean
        _, V = np.linalg.eigh((D * w[:, None]).T @ D)
        V = V[:, ::-1][:, :n_pca]
        tr.basis = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    Z = tr.raw(G, T)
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
    """Logistic regression for every C on the 85 % part; C by the weighted log-loss of the 15 % part (ties: smaller C)."""
    from sklearn.linear_model import LogisticRegression

    best = None
    for C in sorted(Cs):
        m = LogisticRegression(C=float(C), max_iter=2000, tol=1e-6).fit(Z_fit, y_fit, sample_weight=w_fit)
        p = np.clip(m.predict_proba(Z_sel)[:, 1], 1e-7, 1 - 1e-7)
        loss = float(-(w_sel * np.where(y_sel > 0, np.log(p), np.log(1 - p))).sum() / np.sum(w_sel))
        if best is None or loss < best["loss"]:
            best = {"loss": loss, "C": float(C), "coef": m.coef_[0].copy(), "intercept": float(m.intercept_[0])}
    return best


def predict(model: Dict[str, object], Z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(np.asarray(Z) @ model["coef"] + model["intercept"])))


def balanced_error(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean of the two class error rates; NaN when a class is missing."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    if y.all() or not y.any():
        return float("nan")
    return float(0.5 * ((~pred[y]).mean() + pred[~y].mean()))
