"""Cluster bootstrap over drives (kitti_seq_v1 statistics; decision D-A5).

Frames of one drive are correlated, so the resampling unit is the drive: each replicate
draws as many drives as there are, with replacement, and takes every frame of every drawn
drive (a drive drawn twice contributes its frames twice). A statistic is any function of the
per-frame arrays of the replicate. The interval is the percentile interval.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np


def cluster_indices(clusters: Sequence[str]):
    """``(names, list of index arrays)`` of the frames of every cluster, in first-seen order."""
    names, groups = [], {}
    for i, c in enumerate(clusters):
        if c not in groups:
            groups[c] = []
            names.append(c)
        groups[c].append(i)
    return names, [np.asarray(groups[c], dtype=np.int64) for c in names]


def cluster_bootstrap(clusters: Sequence[str], statistic: Callable[[np.ndarray], float],
                      resamples: int, seed: int, level: float = 0.95) -> Dict[str, object]:
    """Percentile cluster-bootstrap interval of ``statistic(frame_indices)``.

    ``statistic`` receives an int array of frame indices (with repeats) and returns a float.
    Replicates whose statistic is not finite are dropped and counted.
    Returns ``estimate`` (on all frames), ``lo``, ``hi``, ``resamples``, ``seed``,
    ``clusters``, ``dropped``.
    """
    names, idx = cluster_indices(clusters)
    k = len(names)
    if k == 0:
        raise ValueError("no clusters")
    rng = np.random.default_rng(int(seed))
    est = float(statistic(np.concatenate(idx)))
    vals = []
    dropped = 0
    for _ in range(int(resamples)):
        pick = rng.integers(0, k, size=k)
        v = float(statistic(np.concatenate([idx[j] for j in pick])))
        if np.isfinite(v):
            vals.append(v)
        else:
            dropped += 1
    vals = np.asarray(vals)
    a = (1.0 - level) / 2.0
    lo, hi = (np.quantile(vals, [a, 1.0 - a]) if vals.size else (np.nan, np.nan))
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "resamples": int(resamples),
            "seed": int(seed), "clusters": k, "dropped": dropped}


def mean_ci(values: Sequence[float], clusters: Sequence[str], resamples: int,
            seed: int) -> Dict[str, object]:
    """Cluster-bootstrap interval of the mean over frames."""
    v = np.asarray(values, dtype=np.float64)
    return cluster_bootstrap(clusters, lambda i: float(np.mean(v[i])), resamples, seed)


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """OLS slope of y on x with intercept; NaN if x has no spread."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    sxx = float(xm @ xm)
    return float(xm @ (y - y.mean()) / sxx) if sxx > 0 else float("nan")
