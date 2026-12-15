"""P1c: pooling of UniDepthV2 ``depth_features`` over the unpadded image only (plan ``docs/p1/p1bc_plan.md`` 3.1).

The (C, h, w) feature grid covers the padded image (padded_H, padded_W) uniformly. A cell is kept when its centre lies
inside the real image: row i is valid iff pad_top <= (i + 0.5) * padded_H / h < pad_top + H, column j likewise with
pad_left and W. The pooled vector is [mean over valid cells, std over valid cells] (2C, float32). Padding still reaches
the valid cells through attention; that cannot be removed here and is stated with the results.
"""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np


def valid_cells(h: int, w: int, geom: Mapping[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Boolean masks of the valid grid rows (h,) and columns (w,)."""
    rc = (np.arange(h) + 0.5) * geom["padded_H"] / h
    cc = (np.arange(w) + 0.5) * geom["padded_W"] / w
    rows = (rc >= geom["pad_top"]) & (rc < geom["pad_top"] + geom["H"])
    cols = (cc >= geom["pad_left"]) & (cc < geom["pad_left"] + geom["W"])
    return rows, cols


def tokens_to_grid(tokens: np.ndarray, h: int, w: int) -> np.ndarray:
    """(h*w, C) token sequence in row-major order -> (C, h, w)."""
    if tokens.ndim != 2 or tokens.shape[0] != h * w:
        raise ValueError(f"{tokens.shape[0] if tokens.ndim == 2 else tokens.shape} tokens != {h} x {w}")
    return np.ascontiguousarray(tokens.T.reshape(tokens.shape[1], h, w))


def pool_valid(feat: np.ndarray, geom: Mapping[str, int]) -> Tuple[np.ndarray, int]:
    """(2C float32 [mean, std] over valid cells, number of valid cells)."""
    if feat.ndim != 3:
        raise ValueError("expected a (C, h, w) feature map")
    c, h, w = feat.shape
    rows, cols = valid_cells(h, w, geom)
    sel = feat[:, rows][:, :, cols].reshape(c, -1).astype(np.float64)
    n = sel.shape[1]
    if n == 0:
        raise ValueError("no valid feature cells")
    return np.concatenate([sel.mean(axis=1), sel.std(axis=1)]).astype(np.float32), int(n)
