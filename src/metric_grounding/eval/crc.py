"""Conformal risk control (Angelopoulos et al., 2022) for frame acceptance with scenes as units (E3 C4).

Rule: accept a frame if its score < t. Loss of scene j: L_j(t) = (accepted and failed frames of j)
/ (frames of j), in [0, B] with B = 1 and non-decreasing in t. With n calibration scenes,
t_hat = sup{t : (n * mean_j L_j(t) + B) / (n + 1) <= alpha}; candidate thresholds are the distinct
scores (accept everything strictly below) and +inf. If no candidate qualifies, t_hat = -inf
(accept nothing). Guarantee (exchangeable scenes): E[L_test(t_hat)] <= alpha.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def scene_losses(t: float, scores: Sequence[np.ndarray], failed: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([float(np.mean((np.asarray(s) < t) & np.asarray(f, bool))) for s, f in zip(scores, failed)])


def crc_threshold(scores: Sequence[np.ndarray], failed: Sequence[np.ndarray], alpha: float,
                  bound: float = 1.0) -> float:
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scenes")
    all_s = np.concatenate([np.asarray(s, np.float64) for s in scores])
    if not np.all(np.isfinite(all_s)):
        raise ValueError("non-finite score")
    cands = np.concatenate([np.unique(all_s), [np.inf]])
    best = -np.inf
    # loss is non-decreasing in t: scan upwards and stop at the first violation
    for t in cands:
        if (n * scene_losses(t, scores, failed).mean() + bound) / (n + 1) <= alpha:
            best = float(t)
        else:
            break
    return best


def acceptance(t: float, scores: Sequence[np.ndarray], failed: Sequence[np.ndarray]) -> Dict[str, float]:
    s = np.concatenate([np.asarray(x, np.float64) for x in scores])
    f = np.concatenate([np.asarray(x, bool) for x in failed])
    acc = s < t
    return {"threshold": float(t), "accepted_frac": float(acc.mean()),
            "loss_mean_over_scenes": float(scene_losses(t, scores, failed).mean()),
            "failure_rate_accepted": float(f[acc].mean()) if acc.any() else float("nan")}
