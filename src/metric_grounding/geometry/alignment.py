"""Relative-depth conversion and single-scale alignment to geometric anchors.

Ported from the post-review legacy functions ``iqr_keep_mask`` and
``estimate_scale_candidate`` (eval_kitti_geometry_anchor.py L327-393, SHA256 083ff751...0a70).
``rel_from_raw`` follows the controlled reproduction
(reproducibility_verified/controlled_reproduction.py L70), which is the Phase 0 reference.

Whether a single multiplicative scale is the right model is hypothesis H2; this module
implements the legacy model only.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def rel_from_raw(raw: np.ndarray, raw_clip_min: float = 1e-6) -> np.ndarray:
    """Depth-oriented relative map from Depth Anything V2's disparity-like output.

    For finite raw > 0: ``1 / clip(raw, raw_clip_min)``. Non-finite or non-positive raw
    values map to 0 (excluded later, because ratios skip relative depth <= eps).

    Note: the legacy ``transform_rel_depth`` mapped raw <= 0 to 1/1e-6 instead of 0. The
    controlled reproduction (Phase 0 reference) uses the behaviour implemented here; the two
    agree on every finite positive value.
    """
    raw = np.asarray(raw, dtype=np.float32)
    out = np.zeros_like(raw, dtype=np.float32)
    valid = np.isfinite(raw) & (raw > 0)
    out[valid] = 1.0 / np.clip(raw[valid], raw_clip_min, None)
    return out


def scaled_depth_from_raw(raw: np.ndarray, scale: float,
                          raw_min_exclusive: float = 1e-6) -> np.ndarray:
    """Metric depth ``scale / raw`` (float64) from the disparity-like DA V2 output.

    Computed as a division, exactly as the Phase 0 reference evaluates the candidate
    (controlled_reproduction.py L90-93: ``s_geo / raw``); ``scale * rel_from_raw(raw)`` can
    differ in the last bits. Pixels with non-finite raw or ``raw <= raw_min_exclusive`` are
    NaN (the paired evaluation excludes them through the same threshold).
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    raw = np.asarray(raw, dtype=np.float64)
    out = np.full(raw.shape, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(raw) & (raw > raw_min_exclusive)
    out[valid] = float(scale) / raw[valid]
    return out


def iqr_keep_mask(values: np.ndarray, k: float = 1.5,
                  degenerate_threshold: float = 1e-12) -> np.ndarray:
    """Keep values inside [Q1 - k*IQR, Q3 + k*IQR] (numpy linear percentiles).

    If IQR < ``degenerate_threshold`` all values are kept.
    """
    values = np.asarray(values)
    if values.size == 0:
        return np.zeros((0,), dtype=bool)
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    if iqr < degenerate_threshold:
        return np.ones_like(values, dtype=bool)
    lo = q1 - k * iqr
    hi = q3 + k * iqr
    return (values >= lo) & (values <= hi)


def estimate_scale_candidate(points_xy: np.ndarray,
                             z_geo: np.ndarray,
                             rel_depth: np.ndarray,
                             min_ratios: int = 8,
                             iqr_k: float = 1.5,
                             ratio_eps: float = 1e-8,
                             iqr_degenerate_threshold: float = 1e-12
                             ) -> Tuple[Optional[float], Dict]:
    """Frame-level scale candidate ``median(IQR-filtered Z_geo / (D_rel + eps))``.

    Points outside the map or with non-finite or ``<= ratio_eps`` relative depth are
    skipped. ``min_ratios`` is required both before and after the IQR filter; otherwise
    ``(None, debug)`` is returned with ``debug["reason"]`` explaining why.
    """
    if len(points_xy) == 0 or len(z_geo) == 0:
        return None, {"reason": "no_geo_points", "n_raw": 0, "n_filt": 0}
    if len(points_xy) != len(z_geo):
        raise ValueError("points_xy and z_geo must have the same length")

    h, w = rel_depth.shape[:2]
    ratios = []
    for (x, y), zg in zip(points_xy, z_geo):
        x = int(x)
        y = int(y)
        if x < 0 or x >= w or y < 0 or y >= h:
            continue
        d = float(rel_depth[y, x])
        if not np.isfinite(d) or d <= ratio_eps:
            continue
        ratios.append(float(zg) / (d + ratio_eps))

    if len(ratios) < min_ratios:
        return None, {"reason": "too_few_ratio_points", "n_raw": len(ratios), "n_filt": 0}

    ratios_arr = np.array(ratios, dtype=np.float32)
    keep = iqr_keep_mask(ratios_arr, k=iqr_k, degenerate_threshold=iqr_degenerate_threshold)
    kept = ratios_arr[keep]
    if len(kept) < min_ratios:
        return None, {"reason": "too_few_after_iqr", "n_raw": len(ratios_arr),
                      "n_filt": int(len(kept))}

    scale = float(np.median(kept))
    return scale, {
        "reason": "ok",
        "n_raw": int(len(ratios_arr)),
        "n_filt": int(len(kept)),
        "ratio_med": scale,
        "ratio_mean": float(np.mean(kept)),
        "ratio_std": float(np.std(kept)),
    }
