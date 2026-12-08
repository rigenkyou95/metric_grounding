"""Huber and least-squares fits of the relative-depth model to depth anchors (E1-5, H2).

Model, with ``x = 1 / Z`` (Z: anchor depth, m) and ``y`` = raw Depth Anything V2 output
(disparity-like) at the anchor pixel:

- scale-only: ``y = a * x``          -> ``Z = a / y``
- affine:     ``y = a * x + b``      -> ``Z = a / (y - b)``

Procedure (docs/e1_h2h3_plan.md Section 3.1; every constant fixed before any run):

1. initial high-breakdown fit: scale-only ``a0 = median(y / x)``; affine: Siegel repeated
   median (``scipy.stats.siegelslopes``, method ``hierarchical``);
2. residual scale from the initial residuals, computed once and then held fixed:
   ``sigma = 1.4826 * MAD(r0)``; Huber threshold ``delta = 1.345 * sigma``;
3. IRLS with weights ``min(1, delta / |r|)`` until the largest relative parameter change is
   below ``tol`` (at most ``max_iter`` iterations);
4. ``sigma == 0``: ordinary least squares, flagged ``degenerate_scale``.

``ols_fit`` is the ordinary least-squares fit of the same model on the same points (the user
asked for both estimators, 2026-12-08); ``anchor_cv_error`` is the ground-truth-free
cross-validation used to choose between them (docs/e1_h2h3_plan.md Section 3.2).

This module uses no ground truth; it is used both by the candidate stage (anchors = road
geometry) and, with LiDAR depths, by explicitly named ``oracle_*`` analyses.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np
from scipy.stats import siegelslopes

HUBER_C = 1.345
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class HuberFit:
    a: float
    b: float                 # 0.0 for the scale-only model
    affine: bool
    n: int
    sigma: float             # fixed residual scale (from the initial fit)
    delta: float             # Huber threshold = HUBER_C * sigma
    iterations: int
    converged: bool
    degenerate_scale: bool
    downweighted_frac: float  # fraction of points with weight < 1 at the solution

    def as_dict(self, prefix: str = "") -> Dict[str, object]:
        return {f"{prefix}{k}": v for k, v in asdict(self).items()}


def _weighted_ls(x: np.ndarray, y: np.ndarray, w: np.ndarray, affine: bool):
    if affine:
        sw = w.sum()
        mx = (w * x).sum() / sw
        my = (w * y).sum() / sw
        sxx = (w * (x - mx) ** 2).sum()
        if sxx <= 0:
            raise ValueError("degenerate x (all anchor depths equal)")
        a = (w * (x - mx) * (y - my)).sum() / sxx
        return a, my - a * mx
    return (w * x * y).sum() / (w * x * x).sum(), 0.0


def huber_fit(x: np.ndarray, y: np.ndarray, affine: bool, min_points: int = 8,
              tol: float = 1e-10, max_iter: int = 200) -> Optional[HuberFit]:
    """Huber fit of ``y = a x (+ b)``; ``None`` if fewer than ``min_points`` finite points."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    n = int(x.size)
    if n < min_points:
        return None
    if affine:
        if np.ptp(x) == 0:
            return None
        res = siegelslopes(y, x, method="hierarchical")
        a, b = float(res.slope), float(res.intercept)
    else:
        a, b = float(np.median(y / x)), 0.0
    r0 = y - (a * x + b)
    sigma = float(MAD_TO_SIGMA * np.median(np.abs(r0 - np.median(r0))))
    degenerate = not sigma > 0
    delta = HUBER_C * sigma
    it, converged = 0, False
    w = np.ones_like(x)
    for it in range(1, max_iter + 1):
        if degenerate:
            w = np.ones_like(x)
        else:
            r = np.abs(y - (a * x + b))
            w = np.minimum(1.0, delta / np.maximum(r, 1e-300))
        a_new, b_new = _weighted_ls(x, y, w, affine)
        change = max(abs(a_new - a) / max(abs(a), 1e-12),
                     abs(b_new - b) / max(abs(a_new) * float(np.median(x)), 1e-12))
        a, b = float(a_new), float(b_new)
        if degenerate or change < tol:
            converged = True
            break
    r = np.abs(y - (a * x + b))
    down = 0.0 if degenerate else float(np.mean(r > delta))
    return HuberFit(a=a, b=b, affine=affine, n=n, sigma=sigma, delta=delta, iterations=it,
                    converged=converged, degenerate_scale=degenerate, downweighted_frac=down)


def ols_fit(x: np.ndarray, y: np.ndarray, affine: bool,
            min_points: int = 8) -> Optional[HuberFit]:
    """Ordinary least squares of ``y = a x (+ b)``; same validity rules as ``huber_fit``.

    Returned in a ``HuberFit`` record with ``sigma = delta = nan``, one iteration and no
    down-weighting, so both estimators share one output format.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    n = int(x.size)
    if n < min_points or (affine and np.ptp(x) == 0):
        return None
    a, b = _weighted_ls(x, y, np.ones_like(x), affine)
    return HuberFit(a=float(a), b=float(b), affine=affine, n=n, sigma=float("nan"),
                    delta=float("nan"), iterations=1, converged=True, degenerate_scale=False,
                    downweighted_frac=0.0)


FITTERS = {"huber": huber_fit, "ols": ols_fit}


def anchor_cv_error(x: np.ndarray, y: np.ndarray, affine: bool, method: str, k: int = 5,
                    min_points: int = 8) -> Optional[float]:
    """Median held-out relative depth error over ``k`` interleaved anchor folds (no GT).

    Fold of anchor ``i`` (in the given order) = ``i mod k``. For each fold the model is fitted
    on the other folds and the held-out anchors are predicted with ``Z = a / (y - b)``;
    the error is ``|Z - 1/x| * x``. A failed fit (``None`` or ``a <= 0``) or a failed pixel
    (``y - b <= 0``) counts as an infinite error. ``None`` if a training fold would have
    fewer than ``min_points`` points.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    fit = FITTERS[method]
    idx = np.arange(x.size)
    errs = []
    for f in range(k):
        test = idx % k == f
        if (~test).sum() < min_points:
            return None
        m = fit(x[~test], y[~test], affine=affine, min_points=min_points)
        if m is None or not m.a > 0:
            errs += [np.inf] * int(test.sum())
            continue
        z = depth_from_fit(y[test], m.a, m.b)
        e = np.abs(z * x[test] - 1.0)
        errs += list(np.where(np.isfinite(e), e, np.inf))
    return float(np.median(errs)) if errs else None


def depth_from_fit(raw: np.ndarray, a: float, b: float) -> np.ndarray:
    """``Z = a / (raw - b)`` as float64; NaN where the denominator is <= 0 or not finite.

    NaN pixels are prediction failures under the ``standard_eigen`` protocol (never filled).
    """
    raw = np.asarray(raw, dtype=np.float64)
    den = raw - b
    out = np.full(raw.shape, np.nan)
    ok = np.isfinite(den) & (den > 0)
    out[ok] = a / den[ok]
    return out
