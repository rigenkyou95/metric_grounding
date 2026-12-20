"""Evaluation-side helpers of the alpha' pre-check (plan ``docs/alpha/alpha_precheck_plan.md`` v2, Section 3).

``lidar_near_roi`` is ``eval.x0_eval.lidar_near`` with the field of view restricted to the ROI of the method side
(``geometry/alpha_roi.roi_mask``): a LiDAR point counts only if its rounded pixel lies in the image and in the ROI.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

from ..verify.x0_corridor import Corridor, Support, heights_above_plane, in_corridor, robust_near
from .x0_eval import lidar_to_image


def lidar_near_roi(X: np.ndarray, intr: Mapping[str, float], roi: np.ndarray, plane: Tuple[np.ndarray, float],
                   cor: Corridor, sup: Support) -> Dict[str, object]:
    """d* of camera-frame LiDAR points inside the ROI (``roi``: boolean map of the image shape)."""
    rows, cols, inside = lidar_to_image(X, intr, roi.shape)
    inside = inside.copy()
    inside[inside] = roi[rows[inside], cols[inside]]
    Xi, rows, cols = np.asarray(X, dtype=np.float64)[inside], rows[inside], cols[inside]
    m = in_corridor(Xi, heights_above_plane(Xi, *plane), cor)
    d, mem = robust_near(Xi[m, 2], rows[m], cols[m], cor, sup, "lidar")
    return {"d_star": d, "rows": rows[m][mem], "cols": cols[m][mem], "n_window": int(mem.sum()),
            "n_corridor": int(m.sum()), "n_fov": int(inside.sum())}
