"""Named evaluation protocols (CLAUDE.md Section 6).

A protocol fixes **which pixels are compared**; the metrics themselves
(``metrics.compute_metrics``: clip to [1, 80] m, float64) are shared.

``legacy_paired`` (implemented; used by the frozen protocol ``iet_kitti_v1``)
    The paired evaluation behind the revised IET Table 3, as in
    reproducibility_verified/controlled_reproduction.py L91-93 and
    compare_kitti_m1_metric_paired.py ``common_mask``. One common mask for all methods:
      finite gt, 1 < gt < 80 (strict)
      AND Garg crop
      AND finite raw DA V2 output with raw > 1e-6   <- depends on the relative-depth input
      AND every compared prediction finite and > 1e-8.
    Because the mask depends on the DA V2 output and on every compared method, the pixel set
    changes when the set of methods changes. Results are comparable only within one run.

``standard_eigen`` (interface only; not implemented yet)
    For new experiments (E1 onward): the mask is determined by the ground truth alone,
      finite gt, 1 < gt < 80 (strict) AND Garg crop,
    so every method is scored on the same pixels regardless of its own output. How a method
    that has no valid prediction at a mask pixel is handled (count as failure, fill, or
    report coverage) must be decided before this protocol is implemented. The name follows
    the convention "Eigen split, Garg crop"; it does not mean the Eigen crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from metric_grounding.eval.metrics import common_valid_mask, positive_valid_mask


@dataclass(frozen=True)
class EvalProtocol:
    name: str
    crop: str
    gt_min_exclusive_m: float
    gt_max_exclusive_m: float
    clip_min_m: float
    clip_max_m: float
    min_valid_pixels: int
    pred_min_exclusive: float
    raw_min_exclusive: float | None  # None: the mask does not depend on the raw input
    implemented: bool


LEGACY_PAIRED = EvalProtocol(
    name="legacy_paired", crop="garg",
    gt_min_exclusive_m=1.0, gt_max_exclusive_m=80.0, clip_min_m=1.0, clip_max_m=80.0,
    min_valid_pixels=50, pred_min_exclusive=1e-8, raw_min_exclusive=1e-6, implemented=True)

STANDARD_EIGEN = EvalProtocol(
    name="standard_eigen", crop="garg",
    gt_min_exclusive_m=1.0, gt_max_exclusive_m=80.0, clip_min_m=1.0, clip_max_m=80.0,
    min_valid_pixels=50, pred_min_exclusive=1e-8, raw_min_exclusive=None, implemented=False)

PROTOCOLS = {p.name: p for p in (LEGACY_PAIRED, STANDARD_EIGEN)}


def get_protocol(name: str) -> EvalProtocol:
    if name not in PROTOCOLS:
        raise ValueError(f"unknown evaluation protocol {name!r}; known: {sorted(PROTOCOLS)}")
    return PROTOCOLS[name]


def legacy_paired_mask(gt: np.ndarray, raw: np.ndarray,
                       preds: Mapping[str, np.ndarray]) -> np.ndarray:
    """Common mask of the ``legacy_paired`` protocol (see module docstring)."""
    p = LEGACY_PAIRED
    conditions = [positive_valid_mask(raw, p.raw_min_exclusive)]
    conditions += [positive_valid_mask(v, p.pred_min_exclusive) for v in preds.values()]
    return common_valid_mask(gt, conditions, crop=p.crop,
                             gt_min_exclusive=p.gt_min_exclusive_m,
                             gt_max_exclusive=p.gt_max_exclusive_m)


def standard_eigen_mask(gt: np.ndarray) -> np.ndarray:
    """Mask of the ``standard_eigen`` protocol: gt validity and Garg crop only.

    Not implemented: the handling of missing predictions inside this mask is undecided.
    """
    raise NotImplementedError("standard_eigen is reserved; see eval/protocols.py docstring")
