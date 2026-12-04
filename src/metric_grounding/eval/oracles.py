"""Oracle scales from LiDAR (decision D5, docs/decisions.md). **Analysis only.**

These functions read ground truth by construction. They exist to measure headroom (H1, H1b)
and must never be used inside an estimation method; every result produced with them is
named ``oracle_*`` (CLAUDE.md Section 6).

All functions take 1-D arrays of already-masked, **unclipped** values (``gt[mask]``,
``pred[mask]``); the scaled prediction ``s * pred`` is clipped later by the metrics, as for
any other method. The same function serves the per-frame oracle (one frame's pixels) and
the pooled sequence / global oracle (pixels of several frames concatenated, so every pixel
has equal weight).

Kinds:
- ``median_ratio`` (D5 primary): ``median(gt / pred)``.
- ``log_ls`` (D5 sensitivity): least squares in log space, ``exp(mean(log gt - log pred))``.
- ``ratio_of_medians``: ``median(gt) / median(pred)``, monodepth2's median scaling
  (``evaluate_depth.py``); recorded for comparability with the literature.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

ORACLE_KINDS = ("median_ratio", "log_ls", "ratio_of_medians")


def _check(gt_vals: np.ndarray, pred_vals: np.ndarray):
    gt = np.asarray(gt_vals, dtype=np.float64)
    pred = np.asarray(pred_vals, dtype=np.float64)
    if gt.ndim != 1 or gt.shape != pred.shape:
        raise ValueError(f"expected equal-length 1-D arrays, got {gt.shape} and {pred.shape}")
    if gt.size == 0:
        raise ValueError("no pixels")
    if not (np.all(np.isfinite(gt)) and np.all(gt > 0)
            and np.all(np.isfinite(pred)) and np.all(pred > 0)):
        raise ValueError("oracle inputs must be finite and positive (mask them first)")
    return gt, pred


def oracle_scale(gt_vals: np.ndarray, pred_vals: np.ndarray, kind: str = "median_ratio") -> float:
    """Scale ``s`` such that ``s * pred`` best matches ``gt`` under the given criterion."""
    gt, pred = _check(gt_vals, pred_vals)
    if kind == "median_ratio":
        return float(np.median(gt / pred))
    if kind == "log_ls":
        return float(np.exp(np.mean(np.log(gt) - np.log(pred))))
    if kind == "ratio_of_medians":
        return float(np.median(gt) / np.median(pred))
    raise ValueError(f"unknown oracle kind {kind!r}; expected one of {ORACLE_KINDS}")


def oracle_scales(gt_vals: np.ndarray, pred_vals: np.ndarray,
                  kinds: Sequence[str] = ORACLE_KINDS) -> Dict[str, float]:
    """``{kind: oracle_scale(...)}`` for several kinds."""
    return {k: oracle_scale(gt_vals, pred_vals, k) for k in kinds}
