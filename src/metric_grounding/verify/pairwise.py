"""R1 pairwise model disagreement and committee scores (method side; ``docs/r1/r1_ddad_plan.md`` step B).

Uses only model outputs on the fixed S3 grid of ``verify.signals`` (no ground truth). For an ordered
pair (a, b), on grid points valid in both, with ``r = log(a / b)`` (computed exactly as the E3 S3
code does, so the frozen S3 is reproduced bitwise):

- ``signed`` = median r (global scale part, a relative to b),
- ``abs``    = median |r| (the S3 pair disagreement),
- ``struct`` = median |r - median r| (disagreement left after a global scale).

A committee score of a target is the median of a pair statistic over the committee members
(target excluded); members whose pair value is not finite are skipped (as E3 S3).

S6' (uncalibrated focal disagreement): median over the other focal-predicting variants of
``|log(f_target / f_other)|``; needs no calibrated focal length.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

STATS = ("signed", "abs", "struct")


def pair_stats(va: np.ndarray, vb: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(va) & np.isfinite(vb)
    if not ok.any():
        return {"signed": float("nan"), "abs": float("nan"), "struct": float("nan"), "n": 0}
    r = np.log(va[ok] / vb[ok])
    m = float(np.median(r))
    return {"signed": m, "abs": float(np.median(np.abs(r))), "struct": float(np.median(np.abs(r - m))),
            "n": int(ok.sum())}


def all_pair_stats(samples: Mapping[str, np.ndarray]) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Statistics of every ordered pair of distinct models."""
    keys = list(samples)
    return {(a, b): pair_stats(samples[a], samples[b]) for a in keys for b in keys if a != b}


def committee_score(pairs: Mapping[Tuple[str, str], Mapping[str, float]], target: str,
                    members: Iterable[str], stat: str = "abs") -> float:
    """Median over ``members`` (target removed) of the pair statistic (target, member); |signed| for ``signed``."""
    vals = []
    for m in members:
        if m == target:
            continue
        x = float(pairs[(target, m)][stat])
        if math.isfinite(x):
            vals.append(abs(x) if stat == "signed" else x)
    return float(np.median(vals)) if vals else float("nan")


def committee_signed(pairs: Mapping[Tuple[str, str], Mapping[str, float]], target: str,
                     members: Iterable[str]) -> float:
    """Median over members of the signed scale disagreement (positive = target deeper than committee)."""
    vals = [float(pairs[(target, m)]["signed"]) for m in members if m != target]
    vals = [x for x in vals if math.isfinite(x)]
    return float(np.median(vals)) if vals else float("nan")


def focal_disagreement(focals: Mapping[str, float], target: str, others: Sequence[str]) -> float:
    """S6': median over ``others`` of |log(f_target / f_other)|; NaN without a valid target or other focal."""
    ft = focals.get(target, float("nan"))
    if not (ft > 0 and math.isfinite(ft)):
        return float("nan")
    vals = [abs(math.log(ft / focals[o])) for o in others
            if o != target and focals.get(o, float("nan")) > 0 and math.isfinite(focals[o])]
    return float(np.median(vals)) if vals else float("nan")
