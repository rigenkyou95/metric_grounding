"""Road support-point sampling for the legacy KITTI geometry candidate.

Ported from the post-review legacy function ``sample_support_points``
(highway_perception_v2/scripts/kitti/eval_kitti_geometry_anchor.py L188-245,
SHA256 083ff751...0a70). No Gaussian lane weighting and no hood suppression: this is the
simplified variant used for the IET KITTI evaluation (CLAUDE.md Section 3.2).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _foreground(mask: np.ndarray) -> np.ndarray:
    """Boolean foreground of a binary mask given as bool, {0,1} or {0,255}.

    Matches the legacy ``normalize_mask(...) > 0`` for these encodings.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    if mask.dtype == np.bool_:
        return mask
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)  # same cast as the legacy normalize_mask
    return mask > 0


def sample_support_points(road_mask: np.ndarray,
                          lane_mask: np.ndarray,
                          y_ratio0: float = 0.45,
                          center_width_ratio: float = 0.50,
                          step_y_px: int = 8,
                          step_x_px: int = 12,
                          min_row_width_px: int = 20,
                          min_lane_pixels_for_center: int = 2) -> Tuple[np.ndarray, Dict]:
    """Sample road support points from the bottom row upwards.

    Rows ``h-1, h-1-step_y, ...`` down to ``int(h * y_ratio0)`` (inclusive if hit).
    A row is used if it has at least ``min_row_width_px`` road pixels and its road extent
    is at least ``min_row_width_px``. The band centre is the median lane column if the row
    has at least ``min_lane_pixels_for_center`` lane pixels, otherwise the middle of the
    road extent. The band half-width is ``0.5 * extent * center_width_ratio``; band limits
    use ``int()`` truncation as in the legacy code. Points are taken every ``step_x_px``
    columns inside the band where the road mask is set.

    Returns ``(points int32 [N,2] as (x, y), debug)``.
    """
    road = _foreground(road_mask)
    lane = _foreground(lane_mask)
    if road.shape != lane.shape:
        raise ValueError(f"mask shapes differ: {road.shape} vs {lane.shape}")

    h, w = road.shape
    y0 = int(h * y_ratio0)
    points = []
    row_counts = []

    for y in range(h - 1, y0 - 1, -step_y_px):
        road_xs = np.where(road[y])[0]
        if len(road_xs) < min_row_width_px:
            row_counts.append(0)
            continue
        x_left = int(road_xs.min())
        x_right = int(road_xs.max())
        row_width = x_right - x_left + 1
        if row_width < min_row_width_px:
            row_counts.append(0)
            continue

        lane_xs = np.where(lane[y])[0]
        if len(lane_xs) >= min_lane_pixels_for_center:
            row_center = float(np.median(lane_xs))
        else:
            row_center = 0.5 * (x_left + x_right)

        half_keep = 0.5 * row_width * center_width_ratio
        keep_left = max(0, int(row_center - half_keep))
        keep_right = min(w - 1, int(row_center + half_keep))

        n = 0
        for x in range(keep_left, keep_right + 1, step_x_px):
            if road[y, x]:
                points.append([x, y])
                n += 1
        row_counts.append(n)

    pts = np.array(points, dtype=np.int32).reshape(-1, 2)
    return pts, {"num_points": int(len(pts)), "row_counts": row_counts}
