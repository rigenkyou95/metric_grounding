"""Dense candidate depth exactly as the Phase 0 reference evaluates it (legacy_v1)."""

from __future__ import annotations

import numpy as np


def scaled_depth_from_raw(raw: np.ndarray, scale: float,
                          raw_min_exclusive: float = 1e-6) -> np.ndarray:
    """Metric depth ``scale / raw`` (float64) from the disparity-like DA V2 output.

    Computed as a division in float64, exactly as the reference evaluates the candidate
    (controlled_reproduction.py L90-93: ``s_geo / raw`` with ``raw`` cast to float64).
    A clean implementation would use ``scale * rel_from_raw(raw)``, which can differ in the
    last bits; that is why this lives in ``legacy_v1``.

    Pixels with non-finite raw or ``raw <= raw_min_exclusive`` are NaN; the ``legacy_paired``
    evaluation protocol excludes them through the same threshold.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    raw = np.asarray(raw, dtype=np.float64)
    out = np.full(raw.shape, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(raw) & (raw > raw_min_exclusive)
    out[valid] = float(scale) / raw[valid]
    return out
