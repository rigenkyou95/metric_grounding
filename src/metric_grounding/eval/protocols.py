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

``standard_eigen`` (E1 primary; decision D4, docs/decisions.md)
    GT from the ``monodepth2`` projection. The GT mask is determined by the ground truth
    alone,
      finite gt, 1 < gt < 80 (strict) AND Garg crop.
    A prediction that is non-finite or <= 0 at a GT-mask pixel is a **failure** at that
    pixel: failures are counted per method and reported, never filled. Metrics of a set of
    compared methods are computed on the **intersection** of the GT mask with the valid
    pixels of every compared method, so all methods are scored on identical pixels.
    Clip to [1, 80] m before metrics. The name follows the convention "Eigen split, Garg
    crop"; it does not mean the Eigen crop.

``standard_eigen_md2range`` (E1 secondary row, for comparison with the literature)
    As ``standard_eigen`` but with monodepth2's ``evaluate_depth.py`` range:
    1e-3 < gt < 80 and clipping to [1e-3, 80].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np

from metric_grounding.eval.metrics import (common_valid_mask, evaluate_paired_frame,
                                           positive_valid_mask)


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
    gt_projection: str


LEGACY_PAIRED = EvalProtocol(
    name="legacy_paired", crop="garg",
    gt_min_exclusive_m=1.0, gt_max_exclusive_m=80.0, clip_min_m=1.0, clip_max_m=80.0,
    min_valid_pixels=50, pred_min_exclusive=1e-8, raw_min_exclusive=1e-6, implemented=True,
    gt_projection="legacy_v1")

STANDARD_EIGEN = EvalProtocol(
    name="standard_eigen", crop="garg",
    gt_min_exclusive_m=1.0, gt_max_exclusive_m=80.0, clip_min_m=1.0, clip_max_m=80.0,
    min_valid_pixels=50, pred_min_exclusive=0.0, raw_min_exclusive=None, implemented=True,
    gt_projection="monodepth2")

STANDARD_EIGEN_MD2RANGE = EvalProtocol(
    name="standard_eigen_md2range", crop="garg",
    gt_min_exclusive_m=1e-3, gt_max_exclusive_m=80.0, clip_min_m=1e-3, clip_max_m=80.0,
    min_valid_pixels=50, pred_min_exclusive=0.0, raw_min_exclusive=None, implemented=True,
    gt_projection="monodepth2")

PROTOCOLS = {p.name: p for p in (LEGACY_PAIRED, STANDARD_EIGEN, STANDARD_EIGEN_MD2RANGE)}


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


def standard_eigen_mask(gt: np.ndarray, protocol: EvalProtocol = STANDARD_EIGEN) -> np.ndarray:
    """GT mask of a ``standard_eigen`` protocol: gt validity and crop only."""
    if protocol.raw_min_exclusive is not None:
        raise ValueError(f"{protocol.name} is not a GT-only protocol")
    return common_valid_mask(gt, [], crop=protocol.crop,
                             gt_min_exclusive=protocol.gt_min_exclusive_m,
                             gt_max_exclusive=protocol.gt_max_exclusive_m)


def evaluate_standard_frame(gt: np.ndarray, preds: Mapping[str, np.ndarray],
                            protocol: EvalProtocol = STANDARD_EIGEN) -> Dict[str, object]:
    """One frame under a ``standard_eigen`` protocol.

    Returns ``gt_pixels`` (GT-mask size), per method ``<name>_failed_pixels`` and
    ``<name>_failed_frac`` (invalid predictions inside the GT mask), and the paired
    evaluation on the intersection (``common_pixels``, ``mask_sha256``, ``<name>_<metric>``,
    clip fractions). Raises ``ValueError`` if the GT mask or the intersection has fewer
    than ``protocol.min_valid_pixels`` pixels.
    """
    gt = np.asarray(gt)
    gt_mask = standard_eigen_mask(gt, protocol)
    n_gt = int(np.count_nonzero(gt_mask))
    if n_gt < protocol.min_valid_pixels:
        raise ValueError(f"only {n_gt} GT pixels (< {protocol.min_valid_pixels})")
    out: Dict[str, object] = {"gt_pixels": n_gt}
    common = gt_mask.copy()
    for name, pred in preds.items():
        pred = np.asarray(pred)
        if pred.shape != gt.shape:
            raise ValueError(f"{name}: shape {pred.shape} != gt {gt.shape}")
        valid = positive_valid_mask(pred, protocol.pred_min_exclusive)
        failed = int(np.count_nonzero(gt_mask & ~valid))
        out[f"{name}_failed_pixels"] = failed
        out[f"{name}_failed_frac"] = failed / n_gt
        common &= valid
    out.update(evaluate_paired_frame(gt, preds, common, clip_min=protocol.clip_min_m,
                                     clip_max=protocol.clip_max_m,
                                     min_valid_pixels=protocol.min_valid_pixels))
    return out
