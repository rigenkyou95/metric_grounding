"""Frame-level verification signals of V0 (configs/experiments/v0_verifier_gate.yaml, D-A20).

Method side: every function here uses only model outputs and method-side masks. None reads
ground truth or uses the position of ground-truth pixels.

- S1 road inconsistency: ``|log s|`` of the single-frame F1 road-plane scale (D-A16b).
- S2 model uncertainty: mean and 90th percentile of UniDepthV2's sigma on a fixed region.
- S3 cross-model disagreement: median over a fixed grid of ``|log(D_a / D_b)|``.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

# Garg crop fractions (row_start, row_end, col_start, col_end), identical to
# ``eval.crops._CROPS["garg"]`` (checked by a test); copied because the method side may not
# import the evaluation package (GroundTruthGuard).
GARG_FRACTIONS = (0.40810811, 0.99189189, 0.03594771, 0.96405229)
P_HIGH = 90.0                     # S2 high quantile (percent, numpy linear)
GRID_STRIDE, GRID_OFFSET = 8, 4   # S3 grid
CLIP = (1.0, 80.0)                # S3 prediction clipping (m), as the evaluation protocol


def s1_road_inconsistency(s_f1: float, f1_valid: bool) -> float:
    """``|log s_F1|``; NaN for frames without a valid F1 plane."""
    if not f1_valid or not (s_f1 > 0) or not math.isfinite(s_f1):
        return float("nan")
    return abs(math.log(s_f1))


def region_stats(sigma: np.ndarray, region: Optional[np.ndarray]) -> Dict[str, float]:
    """Mean and P_HIGH percentile of the finite sigma values inside ``region`` (None = all)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    sel = np.isfinite(sigma)
    if region is not None:
        region = np.asarray(region, dtype=bool)
        if region.shape != sigma.shape:
            raise ValueError(f"region shape {region.shape} != sigma shape {sigma.shape}")
        sel &= region
    v = sigma[sel]
    if v.size == 0:
        return {"mean": float("nan"), "p90": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "p90": float(np.percentile(v, P_HIGH)), "n": int(v.size)}


def quarter_map(sigma: np.ndarray) -> np.ndarray:
    """sigma at 1/4 resolution (cv2.INTER_AREA, width and height rounded down), float16."""
    h, w = sigma.shape
    small = cv2.resize(np.asarray(sigma, dtype=np.float32), (w // 4, h // 4),
                       interpolation=cv2.INTER_AREA)
    return small.astype(np.float16)


def garg_bounds(h: int, w: int) -> Tuple[int, int, int, int]:
    """``(y1, y2, x1, x2)`` with the same int() truncation as the evaluation crop."""
    r1, r2, c1, c2 = GARG_FRACTIONS
    return int(r1 * h), int(r2 * h), int(c1 * w), int(c2 * w)


def grid_indices(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the fixed S3 grid: Garg region, stride 8 px, offset 4 px."""
    y1, y2, x1, x2 = garg_bounds(h, w)
    ys = np.arange(y1 + GRID_OFFSET, y2, GRID_STRIDE)
    xs = np.arange(x1 + GRID_OFFSET, x2, GRID_STRIDE)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return yy.ravel(), xx.ravel()


def sample_grid(depth: np.ndarray) -> np.ndarray:
    """Depth on the S3 grid, clipped to CLIP; non-finite or <= 0 -> NaN (before clipping)."""
    d = np.asarray(depth, dtype=np.float64)
    yy, xx = grid_indices(*d.shape)
    v = d[yy, xx]
    bad = ~np.isfinite(v) | (v <= 0)
    v = np.clip(v, *CLIP)
    v[bad] = np.nan
    return v


def pair_disagreement(va: np.ndarray, vb: np.ndarray) -> float:
    """Median of ``|log(a / b)|`` over grid points valid in both samples (NaN if none)."""
    ok = np.isfinite(va) & np.isfinite(vb)
    if not ok.any():
        return float("nan")
    return float(np.median(np.abs(np.log(va[ok] / vb[ok]))))


def s3_per_model(samples: Mapping[str, np.ndarray]) -> Dict[str, float]:
    """S3 for every model: median of its pair disagreements with every other model."""
    keys = list(samples)
    if len(keys) < 2:
        raise ValueError("S3 needs at least two models")
    pair = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            pair[(a, b)] = pair[(b, a)] = pair_disagreement(samples[a], samples[b])
    out = {}
    for a in keys:
        v = np.asarray([pair[(a, b)] for b in keys if b != a])
        v = v[np.isfinite(v)]
        out[a] = float(np.median(v)) if v.size else float("nan")
    return out
