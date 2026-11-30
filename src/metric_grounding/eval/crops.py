"""Evaluation crops for KITTI depth (CLAUDE.md Section 6).

The IET paper says "standard Eigen crop", but the legacy evaluator
(eval_kitti_geometry_anchor.py ``eigen_crop_mask``, L107-114) implements the **Garg crop**.
Phase 0 reproduces the legacy behaviour, so ``garg`` is the protocol default; the true Eigen
crop is available for later experiments. Reports must state "Eigen split, Garg crop".

Both use the same ``int()`` truncation of fractional bounds as the legacy code.
"""

from __future__ import annotations

import numpy as np

# (row_start, row_end, col_start, col_end) as fractions of (h, h, w, w).
_CROPS = {
    "garg": (0.40810811, 0.99189189, 0.03594771, 0.96405229),
    "eigen": (0.3324324, 0.91351351, 0.0359477, 0.96405229),
}


def crop_bounds(h: int, w: int, name: str):
    """Integer bounds ``(y1, y2, x1, x2)`` of the crop; rows y1..y2-1, cols x1..x2-1."""
    if name not in _CROPS:
        raise ValueError(f"unknown crop {name!r}; expected one of {sorted(_CROPS)}")
    if h <= 0 or w <= 0:
        raise ValueError(f"invalid image size {(h, w)}")
    r1, r2, c1, c2 = _CROPS[name]
    return int(r1 * h), int(r2 * h), int(c1 * w), int(c2 * w)


def crop_mask(h: int, w: int, name: str) -> np.ndarray:
    """Boolean (h, w) mask that is True inside the named crop. ``name="none"`` keeps all."""
    if name == "none":
        return np.ones((h, w), dtype=bool)
    y1, y2, x1, x2 = crop_bounds(h, w, name)
    mask = np.zeros((h, w), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask
