"""Statistics of the V0 verifier gate (configs/experiments/v0_verifier_gate.yaml, D-A20).

Evaluation side: these functions join signals with ground-truth-derived failure labels.

- ``auroc``: Mann-Whitney AUROC with average ranks for ties; a larger score predicts the
  positive class (failure). NaN when one class is missing.
- ``auroc_ci``: cluster bootstrap over drives (eval.bootstrap), percentile interval.
- ``fit_logistic`` / ``lodo_probabilities``: L2-penalised logistic regression (Newton-IRLS,
  intercept not penalised, features standardised on the training data), leave-one-drive-out.
- ``risk_coverage``: mean error of the accepted frames when the frames with the lowest score
  are accepted first.
- ``verdict``: the V0 decision rule, applied in the order GO, REDUNDANT, NO_GO, WEAK.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr

from metric_grounding.eval.bootstrap import cluster_bootstrap


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if s.shape != y.shape:
        raise ValueError("scores and labels differ in shape")
    if not np.all(np.isfinite(s)):
        raise ValueError("non-finite score")
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auroc_ci(scores, labels, drives, resamples: int, seed: int) -> Dict[str, object]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    return cluster_bootstrap(list(drives), lambda i: auroc(s[i], y[i]), resamples, seed)


def spearman(x, y) -> float:
    return float(spearmanr(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))[0])


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float, tol: float = 1e-10,
                 max_iter: int = 100) -> Dict[str, np.ndarray]:
    """Standardise X, fit ``P(y=1) = sigmoid(b + Xs w)`` with penalty ``0.5 * l2 * |w|^2``."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("X must be (n, k) with n = len(y)")
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(y)), (X - mu) / sd])
    beta = np.zeros(Z.shape[1])
    pen = np.full(Z.shape[1], float(l2))
    pen[0] = 0.0
    for it in range(max_iter):
        p = _sigmoid(Z @ beta)
        grad = Z.T @ (p - y) + pen * beta
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen)
        step = np.linalg.solve(H, grad)
        beta = beta - step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("logistic regression did not converge")
    return {"mean": mu, "std": sd, "beta": beta, "iterations": np.asarray(it + 1)}


def predict_logistic(model: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - model["mean"]) / model["std"]
    return _sigmoid(model["beta"][0] + Z @ model["beta"][1:])


def lodo_probabilities(X: np.ndarray, y: np.ndarray, groups: Sequence[str],
                       l2: float) -> np.ndarray:
    """Out-of-fold probabilities, one fold per group (drive), each fit on the other groups."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    g = np.asarray(groups)
    out = np.full(len(y), np.nan)
    for name in dict.fromkeys(g.tolist()):
        test = g == name
        model = fit_logistic(X[~test], y[~test], l2)
        out[test] = predict_logistic(model, X[test])
    return out


def risk_coverage(scores: Sequence[float], errors: Sequence[float],
                  coverages: Sequence[float]) -> Dict[str, object]:
    """Accept the ceil(c * N) frames with the lowest score (stable order); mean error of them."""
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    order = np.argsort(s, kind="stable")
    n = len(s)
    risks = []
    for c in coverages:
        k = max(1, int(math.ceil(float(c) * n - 1e-9)))
        risks.append(float(e[order[:k]].mean()))
    return {"coverage": [float(c) for c in coverages], "risk": risks,
            "aurc": float(np.mean(risks))}


def verdict(auc: float, lo: float, hi: float, delta: float, rule: Dict[str, float]) -> str:
    """V0 rule in order GO, REDUNDANT, NO_GO, WEAK (rule thresholds from the config)."""
    strong = auc >= rule["auroc_go"] and lo > 0.5
    if strong and delta >= rule["delta_go"]:
        return "GO"
    if strong:
        return "REDUNDANT"
    ci_has_half = lo <= 0.5 <= hi
    if auc < rule["auroc_no_go"] or (auc < rule["auroc_go"] and ci_has_half):
        return "NO_GO"
    return "WEAK"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))
