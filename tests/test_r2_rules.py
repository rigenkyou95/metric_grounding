"""Tests for eval/r2_rules.py (R2 decision rules, plan Section 4)."""

import math

import numpy as np
import pytest

from metric_grounding.eval import r2_rules as R

H2A = {"label": "q80", "spearman_max": -0.5, "ci_upper_below": 0.0, "min_pairs": 21}
H2B = {"ratio_below": 0.5, "auroc_min": 0.80, "min_dev_pairs": 3}
H3B = {"target": "x", "label": "q80", "transfer_auroc": 0.70, "transfer_ci_lo": 0.60, "no_transfer_below": 0.60}
H4 = {"structure_share_min": 0.5, "combo_auroc_below": 0.7, "shared_spearman_min": 0.5, "shared_min_variants": 3}
H5 = {"affine_share_min": 0.5, "struct_auroc_min": 0.7}


def test_h2a():
    assert R.h2a_verdict(-0.7, -0.2, 42, H2A)["verdict"] == "holds"
    assert R.h2a_verdict(-0.5, -0.01, 42, H2A)["verdict"] == "holds"       # boundary: <= -0.5 and < 0
    assert R.h2a_verdict(-0.7, 0.0, 42, H2A)["verdict"] == "fails"         # CI upper bound must be < 0
    v = R.h2a_verdict(-0.4, -0.1, 42, H2A)
    assert v["verdict"] == "fails" and v["r2_kill"]
    u = R.h2a_verdict(-0.9, -0.5, 20, H2A)
    assert u["verdict"] == "undecidable" and not u["r2_kill"]
    assert R.h2a_verdict(float("nan"), -0.5, 42, H2A)["verdict"] == "undecidable"


def test_h2b():
    pairs = [{"ratio": 0.4, "auroc": 0.9}, {"ratio": 0.3, "auroc": 0.85}, {"ratio": 0.6, "auroc": 0.2}]
    assert R.h2b_verdict(pairs, H2B)["verdict"] == "undecidable"            # only 2 pairs below 0.5
    pairs.append({"ratio": 0.45, "auroc": 0.80})
    assert R.h2b_verdict(pairs, H2B)["verdict"] == "holds"
    pairs[-1]["auroc"] = 0.79
    assert R.h2b_verdict(pairs, H2B)["verdict"] == "fails"
    pairs[-1]["auroc"] = float("nan")
    assert R.h2b_verdict(pairs, H2B)["verdict"] == "fails"


def test_h3a():
    rule = {"negative": ["a", "b"], "positive": ["c"]}
    r = R.h3a_check({"a": -0.2, "b": 0.05, "c": 0.1}, rule)
    assert r["items"]["a"]["verdict"] == "consistent"
    assert r["items"]["b"]["verdict"] == "flipped"
    assert r["items"]["c"]["verdict"] == "consistent"
    assert not r["all_consistent"]


def test_h3b():
    assert R.h3b_verdict(0.75, 0.65, H3B)["verdict"] == "transfers"
    assert R.h3b_verdict(0.75, 0.60, H3B)["verdict"] == "uncertain"        # CI lower bound must be > 0.60
    assert R.h3b_verdict(0.59, 0.40, H3B)["verdict"] == "does_not_transfer"
    assert R.h3b_verdict(0.65, 0.55, H3B)["verdict"] == "uncertain"
    assert R.h3b_verdict(float("nan"), float("nan"), H3B)["verdict"] == "uncertain"


def test_h4():
    sh = {"a": 0.6, "b": 0.55, "c": 0.5, "d": 0.1}
    assert R.h4_verdict(0.4, 0.5, sh, H4)["verdict"] == "not_applicable"
    assert R.h4_verdict(0.6, 0.65, sh, H4)["verdict"] == "holds"
    assert R.h4_verdict(0.6, 0.70, sh, H4)["verdict"] == "fails"
    assert R.h4_verdict(0.6, 0.65, {"a": 0.6, "b": 0.4}, H4)["verdict"] == "fails"


def test_h5():
    assert R.h5_verdict({"a": {"affine_share_dev": 0.3, "struct_auroc": 0.9}}, H5)["verdict"] == "not_applicable"
    rows = {"a": {"affine_share_dev": 0.6, "struct_auroc": 0.72}, "b": {"affine_share_dev": 0.1, "struct_auroc": 0.2}}
    assert R.h5_verdict(rows, H5)["verdict"] == "holds"
    rows["a"]["struct_auroc"] = 0.69
    assert R.h5_verdict(rows, H5)["verdict"] == "fails"


def test_pair_law_statistic():
    rng = np.random.default_rng(0)
    n, k = 400, 6
    ratios = np.linspace(0.3, 2.0, k)
    Y = rng.random((n, k)) < 0.3
    # AUROC decreasing with the ratio: signal strength 2 - ratio
    S = np.column_stack([Y[:, j] * (2.0 - ratios[j]) + 0.5 * rng.normal(size=n) for j in range(k)])
    stat = R.pair_law_statistic(S, Y, ratios, min_pairs=4)
    assert stat(np.arange(n)) == pytest.approx(-1.0)
    assert math.isnan(R.pair_law_statistic(S, Y, ratios, min_pairs=7)(np.arange(n)))
    Y2 = Y.copy()
    Y2[:, 0] = False                                   # one pair without positives is dropped
    assert R.pair_law_statistic(S, Y2, ratios, min_pairs=5)(np.arange(n)) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        R.pair_law_statistic(S, Y, ratios[:-1], 3)
