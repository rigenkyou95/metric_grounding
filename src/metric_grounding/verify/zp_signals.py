"""Method-side window signals of the Zp pre-check (plan ``docs/z/zp_plan.md`` v2, Sections 2.4 and 2.5). No ground
truth. numpy / OpenCV only.

- ``cos_divergence``: training-free cross-view disagreement (2610.35806) = 1 - mean pairwise cosine similarity of the
  per-view pooled feature vectors (M_cos on the final multi-view layer, E_cos on the encoder output).
- ``conf_stats``: window confidence baselines. ``mean`` over all pixels of all views; ``min`` = the smallest per-view
  mean (the per-pixel minimum of MapAnything's ``1 + exp(x)`` confidence is 1.0 in every view, so it carries no
  information). The monitors use ``-mean`` and ``-min``.
- ``b_raw``: median log depth of the reference frame over the pixels above the road (finite predicted depth inside
  the crop box and outside the road mask), the window analogue of X0's B_raw.
- ``image_stats``: B2 image statistics of P1c / E3 (``run_e3_ddad_signals.image_stats``): mean grey level, Laplacian
  variance, fraction of grey pixels >= 250.
- ``window_anchor``: Zp-B anchor of one window from the per-view road heights c (window median over >= ``min_frames``
  usable views; the reference view alone as the ablation).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import cv2
import numpy as np

SAT_GRAY = 250


def cos_divergence(feats: np.ndarray) -> float:
    """1 - mean over view pairs (i < j) of the cosine similarity of rows of ``feats`` (V, D); NaN for V < 2 or a
    zero / non-finite row."""
    F = np.asarray(feats, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] < 2 or not np.all(np.isfinite(F)):
        return float("nan")
    n = np.linalg.norm(F, axis=1)
    if not np.all(n > 0):
        return float("nan")
    U = F / n[:, None]
    S = U @ U.T
    iu = np.triu_indices(F.shape[0], k=1)
    return float(1.0 - S[iu].mean())


def conf_stats(conf: np.ndarray) -> Dict[str, float]:
    """``conf`` (V, h, w): ``mean`` over all finite pixels and ``min`` of the per-view means."""
    c = np.asarray(conf, dtype=np.float64)
    per_view = []
    for v in c:
        f = v[np.isfinite(v)]
        per_view.append(float(f.mean()) if f.size else float("nan"))
    f = c[np.isfinite(c)]
    pv = [x for x in per_view if math.isfinite(x)]
    return {"mean": float(f.mean()) if f.size else float("nan"), "min": float(min(pv)) if pv else float("nan")}


def b_raw(depth_canvas: np.ndarray, road: np.ndarray, min_pixels: int = 1) -> float:
    """Median log depth over finite positive depth outside the road mask; NaN below ``min_pixels`` pixels."""
    d = np.asarray(depth_canvas, dtype=np.float64)
    if d.shape != road.shape:
        raise ValueError("depth and road mask differ in shape")
    m = np.isfinite(d) & (d > 0) & ~np.asarray(road, dtype=bool)
    return float(np.median(np.log(d[m]))) if m.sum() >= min_pixels else float("nan")


def log_depth_median(depth_canvas: np.ndarray) -> float:
    """Median log depth over all finite positive pixels (Z-C3 baseline)."""
    d = np.asarray(depth_canvas, dtype=np.float64)
    m = np.isfinite(d) & (d > 0)
    return float(np.median(np.log(d[m]))) if m.any() else float("nan")


def image_stats(bgr: np.ndarray) -> Dict[str, float]:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {"b2_lum_mean": float(g.mean()), "b2_lap_var": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "b2_sat_frac": float((g >= SAT_GRAY).mean())}


def window_anchor(c_views: Sequence[Optional[float]], H_cal: float, min_frames: int) -> Dict[str, float]:
    """Zp-B anchor: ``c_fm_w`` = median of the finite positive per-view road heights when at least ``min_frames``
    exist (else NaN: anchor unavailable), ``c_fm_ref`` = the reference view's (view 0) height;
    ``s_anchor_w = H_cal / c_fm_w``, ``s_anchor_ref = H_cal / c_fm_ref``."""
    vals = [float(x) if x is not None else float("nan") for x in c_views]
    ok = [x for x in vals if math.isfinite(x) and x > 0]
    c_w = float(np.median(ok)) if len(ok) >= min_frames else float("nan")
    c_ref = vals[0] if vals and math.isfinite(vals[0]) and vals[0] > 0 else float("nan")
    return {"c_fm_w": c_w, "c_fm_ref": c_ref, "n_c_valid": len(ok),
            "s_anchor_w": H_cal / c_w if math.isfinite(c_w) else float("nan"),
            "s_anchor_ref": H_cal / c_ref if math.isfinite(c_ref) else float("nan")}
