"""motion1 (D-A39), evaluation side: control row ``A_corr``, errors of the multi-view rows, tables and verdict levels.

Everything here reads ground truth and is never imported by the estimation stages.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

from . import motion0 as m0
from .bootstrap import cluster_bootstrap

LEVELS = ("stop", "partial", "pass")                # lowest first


def median_log_ratio(pred: np.ndarray, gt: np.ndarray) -> float:
    """Median over the points of a cell of log(prediction / truth); NaN if one prediction is missing."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.median(np.log(np.asarray(pred, dtype=np.float64) / np.asarray(gt, dtype=np.float64))))


def scaled_error(log_ratio: np.ndarray, scale) -> np.ndarray:
    """|scale * exp(m) - 1|, the cell error of motion0 for a prediction multiplied by ``scale``."""
    return np.abs(np.asarray(scale, dtype=np.float64) * np.exp(np.asarray(log_ratio, dtype=np.float64)) - 1.0)


def row_stats(scene: np.ndarray, sel: np.ndarray, err: np.ndarray, cov: np.ndarray, ref: Mapping[str, np.ndarray], n: int) -> dict:
    """Scene statistic of a row and of the reference rows ``ref`` on the same covered cells, with coverage."""
    cov = cov & np.isfinite(err)
    k = sel & cov
    b, ns = m0.scene_stat(scene[k], err[k], n)
    c, _ = m0.scene_coverage(scene[sel], cov[sel], n)
    out = {"err_pct": 100 * b}
    for name, e in ref.items():
        a, _ = m0.scene_stat(scene[k], e[k], n)
        out |= {f"{name}_same_cells_pct": 100 * a, f"ratio_{name}": b / a if a else float("nan")}
    per = m0.scene_medians(scene[k], err[k], n)
    return out | {"median_scene_err_pct": 100 * float(np.median(list(per.values()))) if per else float("nan"),
                  "coverage_pct": 100 * c, "cells": int(sel.sum()), "covered": int(k.sum()), "scenes": ns}


def ratio_ci(scene, sel, err, cov, ref, n, resamples, seed) -> dict:
    """Ratio of the scene statistics of a row and of ``ref`` on the same cells, with the scene bootstrap interval."""
    k = sel & cov & np.isfinite(err)
    b, a = m0.scene_medians(scene[k], err[k], n), m0.scene_medians(scene[k], ref[k], n)
    names = sorted(b)
    vb, va = np.array([b[s] for s in names]), np.array([a[s] for s in names])
    return cluster_bootstrap(names, lambda i: float(vb[i].mean() / va[i].mean()), int(resamples), int(seed))


def difference_ci(scene, sel, err1, cov1, err2, cov2, n, resamples, seed) -> dict:
    """Difference (row 1 - row 2) of the scene statistics on the cells covered by both, paired by scene."""
    k = sel & cov1 & cov2 & np.isfinite(err1) & np.isfinite(err2)
    a, b = m0.scene_medians(scene[k], err1[k], n), m0.scene_medians(scene[k], err2[k], n)
    names = sorted(a)
    d = np.array([a[s] - b[s] for s in names])
    out = cluster_bootstrap(names, lambda i: float(d[i].mean()), int(resamples), int(seed))
    return out | {"err_1": float(np.mean(list(a.values()))), "err_2": float(np.mean(list(b.values()))), "cells": int(k.sum())}


def level(ratio: float, upper: float, coverage: float, G: Mapping) -> str:
    """``pass``, ``partial`` or ``stop`` (plan 5.2); the upper limits are strict, the others are not."""
    for name in ("pass", "partial"):
        if ratio <= G[name]["max_ratio"] and upper < G[name]["max_ratio_upper"] and coverage >= G["min_coverage"]:
            return name
    return "stop"


def lower_level(levels: Sequence[str]) -> str:
    """The lowest of several levels: the verdict when a row must reach a level against every denominator."""
    return LEVELS[min(LEVELS.index(x) for x in levels)]


def cell_points(idx: np.ndarray, depth: np.ndarray, shape: Sequence[int], road: np.ndarray, fx: float, cx: float, D: Mapping) -> Dict[tuple, np.ndarray]:
    """Positions of the LiDAR points of every motion0 cell of one frame: {(row, col): indices into ``idx``}."""
    rows, members = m0.cells_from_sparse(idx, depth, shape, road, fx, cx, int(D["cell_px"]), int(D["min_points"]), float(D["max_spread"]))
    return {(r["row"], r["col"]): p for r, p in zip(rows, members)}
