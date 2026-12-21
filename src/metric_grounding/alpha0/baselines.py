"""Baselines of alpha'-0 that are trained on the training rigs (plan ``docs/alpha/alpha0_plan.md`` v2.1, Section 3).

(iii) adaptive scale: sklearn HistGradientBoostingRegressor, quantile loss tau = 0.9, on the one-sided excess
y = max(0, log(min(d_max, d_hat_road) / d*_c)); u_GBDT = max(prediction, 0) + eps. Empty-corridor frames: log d_hat
and log d_hat_road = log d_max, empty flag 1, window pixels 0, window conf median NaN (native NaN handling).
(iv) BtA aggregator choice (QFR or EDS): the higher AUROC for violation of (ii) at lambda = 0 on the training rigs'
validation scenes.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

import numpy as np

GBDT_FEATURES = ("log_d_hat_road", "log_d_hat", "empty", "window_px", "window_conf_med", "roi_conf_med",
                 "log_h_ratio", "f1_valid")


def gbdt_matrix(rows: Sequence[Mapping[str, float]], d_max: float) -> np.ndarray:
    out = []
    for r in rows:
        e = int(r["empty"])
        ldr = math.log(d_max) if e else math.log(float(r["d_hat_road"]))
        ld = math.log(d_max) if e else math.log(float(r["d_hat_w10"]))
        wc = float("nan") if e or int(r["window_px"]) == 0 else float(r["window_conf_med"])
        hr = float(r["h_ratio"])
        out.append([ldr, ld, e, float(r["window_px"]), wc, float(r["roi_conf_med"]),
                    math.log(hr) if math.isfinite(hr) and int(r["f1_valid"]) else 0.0, int(r["f1_valid"])])
    return np.asarray(out, dtype=np.float64)


def one_sided_excess(log_bound: np.ndarray, log_dstar_c: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.asarray(log_bound) - np.asarray(log_dstar_c))


def fit_gbdt(X: np.ndarray, y: np.ndarray, w: np.ndarray, cfg: Mapping, seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(loss="quantile", quantile=float(cfg["quantile"]), max_iter=int(cfg["max_iter"]),
                                      learning_rate=float(cfg["learning_rate"]),
                                      max_leaf_nodes=int(cfg["max_leaf_nodes"]), early_stopping=False,
                                      random_state=seed)
    m.fit(X, y, sample_weight=w)
    return m


def u_gbdt(model, X: np.ndarray, eps: float) -> np.ndarray:
    return np.maximum(model.predict(X), 0.0) + eps


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties averaged); NaN scores dropped."""
    s, l = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(s)
    s, l = s[ok], l[ok]
    n1, n0 = int(l.sum()), int((~l).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[l].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def choose_bta(qfr: np.ndarray, eds: np.ndarray, violation: np.ndarray) -> Dict[str, float]:
    a_q, a_e = auroc(qfr, violation), auroc(eds, violation)
    return {"auroc_qfr": a_q, "auroc_eds": a_e, "choice": "qfr" if not (a_e > a_q) else "eds"}
