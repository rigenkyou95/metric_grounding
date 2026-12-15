"""Decision rules of the R2 pre-registration (``docs/r2/r2_kitti_plan.md`` Section 4, config ``rules``).

Evaluation side; pure functions of already computed numbers (AUROCs, CIs, shares). Every rule returns a
dict with a ``verdict`` string and the numbers it used, so the result file shows why.

Verdict words: ``holds`` / ``fails`` / ``undecidable`` (H2a, H2b), ``consistent`` / ``flipped`` (H3a items),
``transfers`` / ``does_not_transfer`` / ``uncertain`` (H3b), ``not_applicable`` (H4, H5 preconditions).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from metric_grounding.eval.verifier_stats import auroc


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def pair_law_statistic(scores: np.ndarray, labels: np.ndarray, ratios: Sequence[float],
                       min_pairs: int) -> Callable[[np.ndarray], float]:
    """Statistic for the H2a bootstrap: Spearman(ratio, AUROC) over the pairs (columns) whose AUROC is finite
    on the resampled frames; NaN when fewer than ``min_pairs`` pairs remain.

    ``scores``: (frames, pairs) disagreement of each pair; ``labels``: (frames, pairs) failure label of the
    pair's target; ``ratios``: per pair, dev mean AbsRel(reference) / dev mean AbsRel(target).
    """
    S = np.asarray(scores, dtype=np.float64)
    Y = np.asarray(labels, dtype=bool)
    r = np.asarray(ratios, dtype=np.float64)
    if S.shape != Y.shape or S.shape[1] != r.size:
        raise ValueError("scores, labels and ratios disagree in shape")

    def stat(idx: np.ndarray) -> float:
        a = np.array([auroc(S[idx, j], Y[idx, j]) for j in range(S.shape[1])])
        ok = np.isfinite(a)
        if ok.sum() < min_pairs:
            return float("nan")
        return float(spearmanr(r[ok], a[ok])[0])

    return stat


def h2a_verdict(estimate: float, ci_hi: float, n_pairs: int, rule: Mapping[str, float]) -> Dict[str, object]:
    """H2a: Spearman <= spearman_max and CI upper bound < ci_upper_below; < min_pairs usable pairs -> undecidable."""
    out = {"spearman": estimate, "ci_hi": ci_hi, "pairs": int(n_pairs), "rule": dict(rule)}
    if n_pairs < int(rule["min_pairs"]) or not _finite(estimate) or not _finite(ci_hi):
        out["verdict"] = "undecidable"
    elif estimate <= float(rule["spearman_max"]) and ci_hi < float(rule["ci_upper_below"]):
        out["verdict"] = "holds"
    else:
        out["verdict"] = "fails"
    out["r2_kill"] = out["verdict"] == "fails"
    return out


def h2b_verdict(pairs: Sequence[Mapping[str, float]], rule: Mapping[str, float]) -> Dict[str, object]:
    """H2b: every pair with dev ratio < ratio_below has test AUROC >= auroc_min; fewer than min_dev_pairs such
    pairs -> undecidable. ``pairs``: dicts with ``ratio`` (dev) and ``auroc`` (test; NaN = unusable)."""
    sel = [p for p in pairs if float(p["ratio"]) < float(rule["ratio_below"])]
    out = {"pairs_below_ratio": len(sel), "aurocs": [p.get("auroc") for p in sel], "rule": dict(rule)}
    if len(sel) < int(rule["min_dev_pairs"]):
        out["verdict"] = "undecidable"
    elif all(_finite(p.get("auroc")) and float(p["auroc"]) >= float(rule["auroc_min"]) for p in sel):
        out["verdict"] = "holds"
    else:
        out["verdict"] = "fails"
    return out


def h3a_check(dev_bias: Mapping[str, float], rule: Mapping[str, Sequence[str]]) -> Dict[str, object]:
    """H3a: dev median frame bias b (median log(pred / gt)) < 0 for ``negative``, > 0 for ``positive``."""
    items = {}
    for v in rule["negative"]:
        items[v] = {"bias": dev_bias[v], "expected": "negative",
                    "verdict": "consistent" if dev_bias[v] < 0 else "flipped"}
    for v in rule["positive"]:
        items[v] = {"bias": dev_bias[v], "expected": "positive",
                    "verdict": "consistent" if dev_bias[v] > 0 else "flipped"}
    return {"items": items, "all_consistent": all(x["verdict"] == "consistent" for x in items.values())}


def h3b_verdict(auc: float, ci_lo: float, rule: Mapping[str, float]) -> Dict[str, object]:
    """H3b: transfers if AUROC >= transfer_auroc and CI lower bound > transfer_ci_lo; does not transfer if
    AUROC < no_transfer_below; otherwise uncertain (unusable AUROC -> uncertain)."""
    out = {"auroc": auc, "ci_lo": ci_lo, "rule": dict(rule)}
    if not _finite(auc):
        out["verdict"] = "uncertain"
    elif auc >= float(rule["transfer_auroc"]) and _finite(ci_lo) and ci_lo > float(rule["transfer_ci_lo"]):
        out["verdict"] = "transfers"
    elif auc < float(rule["no_transfer_below"]):
        out["verdict"] = "does_not_transfer"
    else:
        out["verdict"] = "uncertain"
    return out


def h4_verdict(structure_share_dev: float, combo_auc: float, shared_spearman: Mapping[str, float],
               rule: Mapping[str, float]) -> Dict[str, object]:
    """H4 (conditional): if the dev q80 failures of the D-cal best model are >= structure_share_min structure-type,
    it holds when its frozen D-cal combo AUROC < combo_auroc_below and at least shared_min_variants other variants
    have a scale-aligned AbsRel Spearman >= shared_spearman_min with it."""
    out = {"structure_share_dev": structure_share_dev, "combo_auroc": combo_auc,
           "shared_spearman": dict(shared_spearman), "rule": dict(rule)}
    if not (structure_share_dev >= float(rule["structure_share_min"])):
        out["verdict"] = "not_applicable"
        return out
    n_shared = sum(1 for x in shared_spearman.values() if _finite(x) and x >= float(rule["shared_spearman_min"]))
    out["n_shared"] = n_shared
    ok = _finite(combo_auc) and combo_auc < float(rule["combo_auroc_below"]) and \
        n_shared >= int(rule["shared_min_variants"])
    out["verdict"] = "holds" if ok else "fails"
    return out


def h5_verdict(rows: Mapping[str, Mapping[str, float]], rule: Mapping[str, float]) -> Dict[str, object]:
    """H5 (conditional): for every variant with dev affine share >= affine_share_min, the test AUROC of the
    structure part of its disagreement with the D-cal best model is >= struct_auroc_min.
    ``rows``: variant -> {affine_share_dev, struct_auroc}."""
    sel = {v: r for v, r in rows.items() if r["affine_share_dev"] >= float(rule["affine_share_min"])}
    out = {"variants": {v: dict(r) for v, r in sel.items()}, "rule": dict(rule)}
    if not sel:
        out["verdict"] = "not_applicable"
    elif all(_finite(r.get("struct_auroc")) and r["struct_auroc"] >= float(rule["struct_auroc_min"])
             for r in sel.values()):
        out["verdict"] = "holds"
    else:
        out["verdict"] = "fails"
    return out
