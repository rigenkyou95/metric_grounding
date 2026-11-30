"""Road-plane metric anchors (Camera-Z projection). CLAUDE.md Section 5.

Ported from the post-review legacy function ``estimate_geometry_anchors``
(highway_perception_v2/scripts/kitti/eval_kitti_geometry_anchor.py L248-324,
SHA256 083ff751...0a70). The per-point scalar loop is kept on purpose: it reproduces the
legacy numerics bit for bit (numpy scalar and array ufuncs may round differently).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def camera_z_depth(y: float, fy: float, cy: float, cam_height: float,
                   pitch_rad: float) -> Tuple[float, float, float]:
    """Depth along the optical axis of a road-plane point imaged at row ``y``.

    alpha = atan((y - cy) / fy), theta = pitch + alpha (pitch positive = camera down),
    Z = H * cos(alpha) / sin(theta).

    Returns ``(z, alpha, theta)`` as Python floats. No validity filtering here.
    """
    alpha = np.arctan((float(y) - cy) / max(fy, 1e-6))
    theta = pitch_rad + alpha
    z = cam_height * np.cos(alpha) / np.sin(theta)
    return float(z), float(alpha), float(theta)


def estimate_geometry_anchors(points_xy: np.ndarray,
                              fy: float,
                              cy: float,
                              cam_height: float,
                              pitch_deg: float,
                              img_h: int,
                              img_w: int,
                              anchor_min_m: float,
                              anchor_max_m: float,
                              min_theta_deg: float = 0.5,
                              z_sanity_min_exclusive_m: float = 0.5,
                              z_sanity_max_inclusive_m: float = 200.0
                              ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Convert support points to metric anchors under a flat-road, fixed-pose model.

    A point is kept iff it lies inside the image, ``theta > min_theta_deg``, ``z`` is
    finite, ``z_sanity_min_exclusive_m < z <= z_sanity_max_inclusive_m`` and
    ``anchor_min_m <= z <= anchor_max_m``.

    Returns ``(points int32 [N,2] as (x, y), z float32 [N], debug)``.
    """
    empty = (np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32))
    if points_xy is None or len(points_xy) == 0:
        return empty[0], empty[1], {"num_points": 0, "reason": "no_support_points"}

    H = float(cam_height)
    pitch = np.deg2rad(float(pitch_deg))
    min_theta = np.deg2rad(float(min_theta_deg))

    kept_xy = []
    kept_z = []
    for x, y in points_xy:
        x = int(x)
        y = int(y)
        if x < 0 or x >= img_w or y < 0 or y >= img_h:
            continue
        alpha = np.arctan((float(y) - cy) / max(fy, 1e-6))
        theta = pitch + alpha
        if theta <= min_theta:
            continue
        z = H * np.cos(alpha) / np.sin(theta)
        if not np.isfinite(z):
            continue
        if z <= z_sanity_min_exclusive_m or z > z_sanity_max_inclusive_m:
            continue
        if z < anchor_min_m or z > anchor_max_m:
            continue
        kept_xy.append([x, y])
        kept_z.append(float(z))

    if not kept_xy:
        return empty[0], empty[1], {"num_points": 0, "reason": "no_valid_geometry_anchor",
                                    "anchor_min_m": float(anchor_min_m),
                                    "anchor_max_m": float(anchor_max_m)}

    pts = np.array(kept_xy, dtype=np.int32)
    z_geo = np.array(kept_z, dtype=np.float32)
    return pts, z_geo, {
        "num_points": int(len(pts)),
        "z_min": float(np.min(z_geo)),
        "z_med": float(np.median(z_geo)),
        "z_max": float(np.max(z_geo)),
        "anchor_min_m": float(anchor_min_m),
        "anchor_max_m": float(anchor_max_m),
    }


def horizon_row(fy: float, cy: float, pitch_deg: float) -> float:
    """Image row where theta = 0 (the road-plane horizon) for the given pitch."""
    return cy - fy * math.tan(math.radians(pitch_deg))
