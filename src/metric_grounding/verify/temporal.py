"""P1a temporal-consistency signals (plan ``docs/p1/p1a_temporal_plan.md``, decision D-A26).

Method side: every function here uses only predicted depth maps and method-side masks of the current
and earlier frames of one scene / drive. Nothing reads ground truth or uses future frames.

Notation (plan Section 2): frames t = 0, 1, 2, ... of one segment in time order; D_t predicted depth.
- ``frame_change``: on a region P_t (pixels valid in both frames), r_t(p) = log D_t(p) - log D_{t-1}(p);
  Delta_t = median r_t; scaled_t = median |r_t - Delta_t|; missing (NaN) if |P_t| < ``MIN_PIXELS``.
- ``temporal_series``: T1_t = |Delta_t|; T2_t = |Delta_t - Delta_{t-1}|; T3_t = population standard
  deviation (ddof = 0) of the finite Delta_s with t - WINDOW + 1 <= s <= t, if at least
  ``MIN_WINDOW_VALUES`` of them exist. Delta_0 is always missing (no earlier frame).
- ``segments``: a gap in the frame numbers starts a new segment (t restarts at 0).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from metric_grounding.verify.signals import garg_bounds

MIN_PIXELS = 500                         # plan Section 2: minimum |P_t| for Delta_t
WINDOW = 10                              # T3 causal window (frames, including t)
MIN_WINDOW_VALUES = 3                    # T3 needs at least this many finite Delta values
ROI_FRACTIONS = (0.65, 0.92, 0.25, 0.75)  # T1-fixed-roi: (row_start, row_end, col_start, col_end) of H, W
DDAD_STRIDE = 4                          # DDAD depth and masks on the [::4, ::4] grid


def downsample(a: np.ndarray, stride: int = DDAD_STRIDE) -> np.ndarray:
    """Strided slice ``a[::stride, ::stride]`` (no interpolation, no half-pixel shift)."""
    return np.asarray(a)[::stride, ::stride]


def roi_bounds(h: int, w: int, fractions: Tuple[float, float, float, float] = ROI_FRACTIONS
               ) -> Tuple[int, int, int, int]:
    """``(y1, y2, x1, x2)`` of the fixed bottom-centre region: floor for the start, ceil for the end."""
    r1, r2, c1, c2 = fractions
    return math.floor(r1 * h), math.ceil(r2 * h), math.floor(c1 * w), math.ceil(c2 * w)


def box_mask(h: int, w: int, bounds: Tuple[int, int, int, int]) -> np.ndarray:
    y1, y2, x1, x2 = bounds
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def roi_mask(h: int, w: int) -> np.ndarray:
    return box_mask(h, w, roi_bounds(h, w))


def garg_mask(h: int, w: int) -> np.ndarray:
    """Garg crop of the actual image size (KITTI drives differ in size), as the evaluation crop."""
    return box_mask(h, w, garg_bounds(h, w))


def valid_depth(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d)
    return np.isfinite(d) & (d > 0)


def frame_change(d_prev: np.ndarray, d_cur: np.ndarray, region: Optional[np.ndarray] = None,
                 min_pixels: int = MIN_PIXELS) -> Dict[str, float]:
    """Delta_t, scaled_t and n on ``region`` (None = whole image) among pixels valid in both frames."""
    a = np.asarray(d_prev, dtype=np.float64)
    b = np.asarray(d_cur, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"depth shapes differ: {a.shape} vs {b.shape}")
    sel = valid_depth(a) & valid_depth(b)
    if region is not None:
        region = np.asarray(region, dtype=bool)
        if region.shape != a.shape:
            raise ValueError(f"region shape {region.shape} != depth shape {a.shape}")
        sel &= region
    n = int(sel.sum())
    if n < min_pixels:
        return {"delta": float("nan"), "scaled": float("nan"), "n": n}
    r = np.log(b[sel]) - np.log(a[sel])
    delta = float(np.median(r))
    return {"delta": delta, "scaled": float(np.median(np.abs(r - delta))), "n": n}


def temporal_series(deltas: Sequence[float], window: int = WINDOW,
                    min_values: int = MIN_WINDOW_VALUES) -> Dict[str, List[float]]:
    """T1, T2, T3 of one segment from its Delta series (index = t; Delta_0 must be NaN)."""
    d = [float(x) for x in deltas]
    if d and math.isfinite(d[0]):
        raise ValueError("Delta_0 must be missing: frame 0 of a segment has no earlier frame")
    t1, t2, t3 = [], [], []
    for t, x in enumerate(d):
        t1.append(abs(x) if math.isfinite(x) else float("nan"))
        prev = d[t - 1] if t >= 1 else float("nan")
        t2.append(abs(x - prev) if (math.isfinite(x) and math.isfinite(prev)) else float("nan"))
        past = [v for v in d[max(0, t - window + 1): t + 1] if math.isfinite(v)]
        t3.append(float(np.std(past)) if len(past) >= min_values else float("nan"))
    return {"T1": t1, "T2": t2, "T3": t3}


def segments(frame_numbers: Sequence[int]) -> List[List[int]]:
    """Positions of ``frame_numbers`` (sorted ascending) split where consecutive numbers differ by != 1."""
    nums = list(frame_numbers)
    if any(b <= a for a, b in zip(nums, nums[1:])):
        raise ValueError("frame numbers must be strictly increasing")
    out: List[List[int]] = []
    for i, n in enumerate(nums):
        if i == 0 or n - nums[i - 1] != 1:
            out.append([])
        out[-1].append(i)
    return out


class SegmentTracker:
    """Causal per-segment state: feed frames in time order, get the signals of the current frame.

    ``update`` uses only the previous frame's depth and mask and the Delta history of the segment, so the
    output at t cannot depend on frames after t. Regions: ``road`` (mask_t & mask_{t-1} & base region),
    ``full`` (base region) and ``roi`` (fixed box, no mask)."""

    def __init__(self, base_region: Optional[np.ndarray] = None, use_roi: bool = True):
        self.base = base_region
        self.use_roi = use_roi
        self.prev_depth: Optional[np.ndarray] = None
        self.prev_road: Optional[np.ndarray] = None
        self.deltas: List[float] = []

    def reset(self) -> None:
        self.prev_depth, self.prev_road, self.deltas = None, None, []

    def update(self, depth: np.ndarray, road: Optional[np.ndarray]) -> Dict[str, float]:
        depth = np.asarray(depth, dtype=np.float32)
        t = len(self.deltas)
        nan = float("nan")
        row: Dict[str, float] = {"t": t}
        if self.prev_depth is None:
            road_c = full_c = roi_c = {"delta": nan, "scaled": nan, "n": 0}
        else:
            if self.prev_depth.shape != depth.shape:
                raise ValueError("depth shape changed within a segment")
            h, w = depth.shape
            base = self.base if self.base is not None else np.ones((h, w), dtype=bool)
            if road is not None and self.prev_road is not None:
                road_c = frame_change(self.prev_depth, depth, base & road & self.prev_road)
            else:
                road_c = {"delta": nan, "scaled": nan, "n": 0}
            full_c = frame_change(self.prev_depth, depth, base)
            roi_c = frame_change(self.prev_depth, depth, roi_mask(h, w)) if self.use_roi else \
                {"delta": nan, "scaled": nan, "n": 0}
        self.deltas.append(road_c["delta"])
        s = temporal_series(self.deltas)
        row.update({"n_road": road_c["n"], "delta_road": road_c["delta"],
                    "T1": s["T1"][-1], "T2": s["T2"][-1], "T3": s["T3"][-1],
                    "T1_scaled": road_c["scaled"],
                    "n_full": full_c["n"], "delta_full": full_c["delta"],
                    "T1_full": abs(full_c["delta"]) if math.isfinite(full_c["delta"]) else nan,
                    "n_roi": roi_c["n"], "delta_roi": roi_c["delta"],
                    "T1_roi": abs(roi_c["delta"]) if math.isfinite(roi_c["delta"]) else nan})
        self.prev_depth = depth
        self.prev_road = None if road is None else np.asarray(road, dtype=bool)
        return row
