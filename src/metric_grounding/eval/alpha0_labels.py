"""Evaluation-side labels of alpha'-0 (plan ``docs/alpha/alpha0_plan.md`` v2.1, Sections 1.1 and 2.3).

- d*: robust near distance of reference points in the corridor (X0 rule); LiDAR rigs use
  ``eval/alpha_pre.lidar_near_roi`` (kind "lidar"); vKITTI2 dense depth uses the FM-style support (kind "fm": area
  floor and block rule on the original grid), the same rule as d_hat for dense maps.
- Occupancy profile of the main corridor: 0.5 m bins over [3, 40] m; a bin is occupied when its corridor points
  alone meet the support rule of the reference kind.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

from ..verify.x0_corridor import (Corridor, Support, backproject, block_support, heights_above_plane, in_corridor,
                                  robust_near)


def profile_bins(z: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index per point for bins [e_i, e_i+1) (last closed); -1 outside."""
    idx = np.searchsorted(edges, z, side="right") - 1
    idx[z == edges[-1]] = len(edges) - 2
    idx[(idx < 0) | (idx >= len(edges) - 1)] = -1
    return idx


def occupancy_profile(z: np.ndarray, rows: np.ndarray, cols: np.ndarray, edges: np.ndarray, sup: Support,
                      kind: str, image_area: int = 0) -> np.ndarray:
    """uint8 (n_bins,) occupied flags of corridor points (z, rows, cols)."""
    idx = profile_bins(np.asarray(z, dtype=np.float64), edges)
    out = np.zeros(len(edges) - 1, dtype=np.uint8)
    for b in np.unique(idx[idx >= 0]):
        m = idx == b
        if kind == "lidar":
            ok = m.sum() >= sup.n_min_lidar and \
                np.unique(np.stack([rows[m], cols[m]], 1), axis=0).shape[0] >= sup.n_min_px_lidar
        elif kind == "fm":
            ok = m.sum() >= sup.a_min_fraction * float(image_area) and \
                block_support(rows[m], cols[m], sup) >= sup.min_blocks
        else:
            raise ValueError(kind)
        out[b] = int(ok)
    return out


def dense_near_roi(depth: np.ndarray, intr: Mapping[str, float], roi: np.ndarray, plane: Tuple[np.ndarray, float],
                   cor: Corridor, sup: Support) -> Dict[str, object]:
    """d* from a dense reference depth map (NaN = invalid) restricted to ``roi``; FM-style support."""
    d = np.where(roi, depth, np.nan)
    X, rows, cols = backproject(d, intr)
    m = in_corridor(X, heights_above_plane(X, *plane), cor)
    dd, mem = robust_near(X[m, 2], rows[m], cols[m], cor, sup, "fm", depth.shape[0] * depth.shape[1])
    return {"d_star": dd, "z": X[m, 2], "rows": rows[m], "cols": cols[m], "n_window": int(mem.sum()),
            "n_corridor": int(m.sum())}
