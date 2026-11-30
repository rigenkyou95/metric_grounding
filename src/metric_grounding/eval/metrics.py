"""Depth metrics, validity masks and paired evaluation (CLAUDE.md Section 6).

Matches the legacy evaluator (eval_kitti_geometry_anchor.py ``make_valid_mask`` L117-131,
``compute_metrics`` L134-155) and the Phase 0 reference
(reproducibility_verified/controlled_reproduction.py, SHA256 8a604575...d6, L79-96):

- valid reference pixels: finite and ``gt_min < gt < gt_max`` (strict), inside the crop;
- every compared prediction must be finite and above its own lower bound;
- **paired** evaluation uses one common mask for all methods (identical pixels);
- gt and predictions are clipped to ``[clip_min, clip_max]`` before metrics, in float64;
- per-frame metrics are averaged arithmetically over frames.

LiDAR (gt) is evaluation-only. Nothing in this module may be imported by candidate code.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np

from metric_grounding.eval.crops import crop_mask

METRIC_NAMES = ("AbsRel", "SqRel", "RMSE", "RMSElog", "delta1", "delta2", "delta3")


def gt_valid_mask(gt: np.ndarray, gt_min_exclusive: float = 1.0,
                  gt_max_exclusive: float = 80.0) -> np.ndarray:
    """Finite reference depths strictly inside (gt_min, gt_max)."""
    gt = np.asarray(gt)
    with np.errstate(invalid="ignore"):
        return np.isfinite(gt) & (gt > gt_min_exclusive) & (gt < gt_max_exclusive)


def positive_valid_mask(values: np.ndarray, min_exclusive: float) -> np.ndarray:
    """Finite values strictly above ``min_exclusive`` (prediction / raw-input validity)."""
    values = np.asarray(values)
    with np.errstate(invalid="ignore"):
        return np.isfinite(values) & (values > min_exclusive)


def common_valid_mask(gt: np.ndarray,
                      conditions: Iterable[np.ndarray],
                      crop: str = "garg",
                      gt_min_exclusive: float = 1.0,
                      gt_max_exclusive: float = 80.0) -> np.ndarray:
    """gt validity AND crop AND every boolean array in ``conditions`` (same shape as gt)."""
    gt = np.asarray(gt)
    if gt.ndim != 2:
        raise ValueError(f"gt must be 2-D, got shape {gt.shape}")
    mask = gt_valid_mask(gt, gt_min_exclusive, gt_max_exclusive)
    for cond in conditions:
        cond = np.asarray(cond)
        if cond.shape != gt.shape or cond.dtype != np.bool_:
            raise ValueError(f"condition must be bool with shape {gt.shape}, "
                             f"got {cond.dtype} {cond.shape}")
        mask &= cond
    mask &= crop_mask(gt.shape[0], gt.shape[1], crop)
    return mask


def mask_sha256(mask: np.ndarray) -> str:
    """SHA256 of a boolean mask's raw bytes (C order), as stored in the reference CSVs."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_:
        raise ValueError("mask must be boolean")
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def compute_metrics(gt: np.ndarray, pred: np.ndarray,
                    clip_min: float = 1.0, clip_max: float = 80.0) -> Dict[str, float]:
    """Standard depth metrics on already-masked 1-D (or any-shape) arrays.

    Both inputs are cast to float64 and clipped to ``[clip_min, clip_max]`` first.
    delta thresholds use a strict ``<``. Raises on empty or shape-mismatched input.
    """
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch: {gt.shape} vs {pred.shape}")
    if gt.size == 0:
        raise ValueError("no pixels to evaluate")
    if not (0 < clip_min < clip_max):
        raise ValueError("require 0 < clip_min < clip_max")

    gt = np.clip(gt, clip_min, clip_max)
    pred = np.clip(pred, clip_min, clip_max)
    thresh = np.maximum(gt / pred, pred / gt)
    return {
        "AbsRel": float(np.mean(np.abs(gt - pred) / gt)),
        "SqRel": float(np.mean(((gt - pred) ** 2) / gt)),
        "RMSE": float(np.sqrt(np.mean((gt - pred) ** 2))),
        "RMSElog": float(np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2))),
        "delta1": float(np.mean(thresh < 1.25)),
        "delta2": float(np.mean(thresh < 1.25 ** 2)),
        "delta3": float(np.mean(thresh < 1.25 ** 3)),
    }


def clip_fractions(pred: np.ndarray, clip_min: float = 1.0,
                   clip_max: float = 80.0) -> Dict[str, float]:
    """Fraction of (masked) predictions below ``clip_min`` and above ``clip_max``.

    Diagnostic only (new in metric_grounding); it does not change the metrics.
    """
    pred = np.asarray(pred, dtype=np.float64)
    if pred.size == 0:
        raise ValueError("no pixels")
    return {"clip_low_frac": float(np.mean(pred < clip_min)),
            "clip_high_frac": float(np.mean(pred > clip_max))}


def evaluate_paired_frame(gt: np.ndarray,
                          preds: Mapping[str, np.ndarray],
                          mask: np.ndarray,
                          clip_min: float = 1.0,
                          clip_max: float = 80.0,
                          min_valid_pixels: int = 50) -> Dict[str, float]:
    """Evaluate several full-resolution predictions on one shared mask.

    Returns a flat dict: ``common_pixels``, ``mask_sha256`` and ``<name>_<metric>`` /
    ``<name>_clip_low_frac`` / ``<name>_clip_high_frac`` for every prediction.
    Raises if the mask has fewer than ``min_valid_pixels`` pixels.
    """
    gt = np.asarray(gt)
    n = int(np.count_nonzero(mask))
    if n < min_valid_pixels:
        raise ValueError(f"only {n} valid pixels (< {min_valid_pixels})")
    out: Dict[str, float] = {"common_pixels": n, "mask_sha256": mask_sha256(mask)}
    g = gt[mask]
    for name, pred in preds.items():
        pred = np.asarray(pred)
        if pred.shape != gt.shape:
            raise ValueError(f"{name}: shape {pred.shape} != gt {gt.shape}")
        p = pred[mask]
        for k, v in compute_metrics(g, p, clip_min, clip_max).items():
            out[f"{name}_{k}"] = v
        for k, v in clip_fractions(p, clip_min, clip_max).items():
            out[f"{name}_{k}"] = v
    return out


def mean_over_frames(rows: Sequence[Mapping[str, float]], keys: Iterable[str]) -> Dict[str, float]:
    """Arithmetic mean of per-frame values (the protocol's aggregation)."""
    if len(rows) == 0:
        raise ValueError("no frames")
    return {k: float(np.mean([float(r[k]) for r in rows])) for k in keys}
