"""Oracle camera height and pitch from LiDAR depths on the road (E1-6b; analysis only).

Camera-Z road model (CLAUDE.md Section 5): ``Z = H cos(alpha) / sin(phi + alpha)`` with
``tan(alpha) = t = (y - c_y) / f_y``. Expanding the sine gives

    1 / Z = sin(phi) / H + (cos(phi) / H) * t,

linear in t. A line ``1/Z = c0 + c1 t`` therefore gives ``phi = atan2(c0, c1)`` and
``H = 1 / hypot(c0, c1)``. The line is fitted with the Huber procedure of
geometry/robust_fit.py (affine model).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from metric_grounding.geometry.robust_fit import huber_fit


def fit_road_extrinsics(y: np.ndarray, z: np.ndarray, fy: np.ndarray, cy: np.ndarray,
                        min_points: int = 8) -> Optional[Dict[str, float]]:
    """``{"H", "pitch_deg", "n", "c0", "c1"}`` or None (too few points or c1 <= 0).

    ``fy`` and ``cy`` may be scalars or per-point arrays (frames from several calibrations).
    """
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    t = (y - np.asarray(cy, dtype=np.float64)) / np.asarray(fy, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(z) & (z > 0) & (t > 0)
    f = huber_fit(t[ok], 1.0 / z[ok], affine=True, min_points=min_points)
    if f is None or not f.a > 0:
        return None
    c1, c0 = f.a, f.b
    return {"H": 1.0 / math.hypot(c0, c1), "pitch_deg": math.degrees(math.atan2(c0, c1)),
            "n": f.n, "c0": c0, "c1": c1}
