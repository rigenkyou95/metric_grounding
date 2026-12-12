"""Tests of the V0 verifier signals and statistics (D-A20)."""

import itertools
import math

import numpy as np
import pytest

from metric_grounding.eval import crops, verifier_stats as vs
from metric_grounding.models.fm_unidepth_unc import sigma_from_confidence
from metric_grounding.verify import signals as sg


# ---------------------------------------------------------------- signals (method side)

def test_s1_is_abs_log_scale_and_nan_without_plane():
    assert sg.s1_road_inconsistency(1.1, True) == pytest.approx(math.log(1.1))
    assert sg.s1_road_inconsistency(1 / 1.1, True) == pytest.approx(math.log(1.1))
    assert math.isnan(sg.s1_road_inconsistency(1.1, False))
    assert math.isnan(sg.s1_road_inconsistency(0.0, True))


def test_sigma_is_log_confidence():
    conf = np.array([[1.0, math.e], [0.0, np.inf]], dtype=np.float32)
    s = sigma_from_confidence(conf)
    assert s[0, 0] == 0.0 and s[0, 1] == pytest.approx(1.0)
    assert np.isnan(s[1, 0]) and np.isnan(s[1, 1])


def test_region_stats_mean_and_p90():
    sigma = np.arange(20, dtype=np.float32).reshape(4, 5)
    region = np.zeros((4, 5), bool)
    region[2:] = True                       # values 10..19
    r = sg.region_stats(sigma, region)
    assert r["mean"] == pytest.approx(14.5)
    assert r["p90"] == pytest.approx(np.percentile(np.arange(10, 20), 90))
    assert r["n"] == 10
    assert sg.region_stats(sigma, None)["n"] == 20
    assert np.isnan(sg.region_stats(sigma, np.zeros((4, 5), bool))["mean"])
    with pytest.raises(ValueError):
        sg.region_stats(sigma, np.ones((2, 2), bool))


def test_quarter_map_shape_and_dtype():
    q = sg.quarter_map(np.ones((375, 1242), np.float32))
    assert q.shape == (93, 310) and q.dtype == np.float16
    assert np.all(q == 1)


def test_garg_fractions_match_evaluation_crop():
    for h, w in [(375, 1242), (370, 1226), (376, 1241)]:
        assert sg.garg_bounds(h, w) == crops.crop_bounds(h, w, "garg")


def test_grid_inside_garg_and_fixed():
    h, w = 375, 1242
    yy, xx = sg.grid_indices(h, w)
    y1, y2, x1, x2 = crops.crop_bounds(h, w, "garg")
    assert yy.min() == y1 + 4 and xx.min() == x1 + 4
    assert yy.max() < y2 and xx.max() < x2
    assert set(np.diff(np.unique(yy))) == {8} and set(np.diff(np.unique(xx))) == {8}


def test_pair_disagreement_and_s3():
    rng = np.random.default_rng(0)
    d = rng.uniform(5, 50, size=(375, 1242))
    a = sg.sample_grid(d)
    b = sg.sample_grid(d * 1.1)
    c = sg.sample_grid(d)
    assert sg.pair_disagreement(a, b) == pytest.approx(math.log(1.1))
    assert sg.pair_disagreement(a, c) == 0.0
    s3 = sg.s3_per_model({"a": a, "b": b, "c": c})
    assert s3["b"] == pytest.approx(math.log(1.1))
    assert s3["a"] == pytest.approx(math.log(1.1) / 2)   # median of {log 1.1, 0}


def test_sample_grid_clips_and_drops_invalid():
    d = np.full((375, 1242), 100.0)
    d[sg.grid_indices(375, 1242)[0][0], sg.grid_indices(375, 1242)[1][0]] = -1.0
    v = sg.sample_grid(d)
    assert np.isnan(v[0]) and np.nanmax(v) == 80.0


# ---------------------------------------------------------------- statistics (eval side)

def _auroc_brute(s, y):
    pos = [a for a, l in zip(s, y) if l]
    neg = [a for a, l in zip(s, y) if not l]
    tot = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg))
    return tot / (len(pos) * len(neg))


def test_auroc_matches_pairwise_count_with_ties():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, size=60).astype(float)
    y = rng.random(60) < 0.4
    assert vs.auroc(s, y) == pytest.approx(_auroc_brute(s, y))
    assert vs.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert vs.auroc([1, 2, 3, 4], [1, 1, 0, 0]) == 0.0
    assert math.isnan(vs.auroc([1, 2], [1, 1]))


def test_auroc_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(2)
    drives = np.repeat(list("abcdefg"), 40)
    y = rng.random(280) < 0.3
    s = y + rng.normal(0, 1, 280)
    r1 = vs.auroc_ci(s, y, drives, 500, 7)
    r2 = vs.auroc_ci(s, y, drives, 500, 7)
    assert r1 == r2 and r1["lo"] <= r1["estimate"] <= r1["hi"]


def test_logistic_recovers_direction_and_lodo_is_out_of_fold():
    rng = np.random.default_rng(3)
    n = 700
    X = rng.normal(size=(n, 2))
    y = rng.random(n) < 1 / (1 + np.exp(-(2.0 * X[:, 0] - 0.5)))
    m = vs.fit_logistic(X, y, l2=1.0)
    assert m["beta"][1] > 1.0 and abs(m["beta"][2]) < 0.3
    groups = np.repeat(list("abcdefg"), n // 7)
    p = vs.lodo_probabilities(X, y, groups, l2=1.0)
    y2 = y.copy()
    y2[groups == "a"] = ~y2[groups == "a"]            # change only the labels of drive a
    p2 = vs.lodo_probabilities(X, y2, groups, l2=1.0)
    assert np.array_equal(p[groups == "a"], p2[groups == "a"])
    assert not np.array_equal(p[groups != "a"], p2[groups != "a"])


def test_risk_coverage():
    s = [0.1, 0.4, 0.2, 0.3]
    e = [1.0, 4.0, 2.0, 3.0]
    r = vs.risk_coverage(s, e, [0.25, 0.5, 1.0])
    assert r["risk"] == [1.0, 1.5, 2.5]
    assert r["aurc"] == pytest.approx(np.mean([1.0, 1.5, 2.5]))


@pytest.mark.parametrize("auc,lo,hi,delta,expected", [
    (0.70, 0.55, 0.80, 0.05, "GO"),
    (0.70, 0.55, 0.80, 0.01, "REDUNDANT"),
    (0.70, 0.45, 0.85, 0.05, "WEAK"),
    (0.62, 0.52, 0.70, 0.05, "WEAK"),
    (0.62, 0.45, 0.75, 0.05, "NO_GO"),
    (0.58, 0.52, 0.66, 0.10, "NO_GO"),
])
def test_verdict_order(auc, lo, hi, delta, expected):
    rule = {"auroc_go": 0.65, "auroc_no_go": 0.60, "delta_go": 0.03}
    assert vs.verdict(auc, lo, hi, delta, rule) == expected


def test_analyse_row_end_to_end_on_synthetic_frames():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_v0_analysis as ra
    rng = np.random.default_rng(5)
    R = []
    for i in range(350):
        err = float(rng.uniform(0.03, 0.25))
        R.append({"drive": "abcdefg"[i % 7], "date": "d1" if i % 7 < 4 else "d2", "err": err,
                  "S1": err + rng.normal(0, 0.05), "S2_full_mean": err + rng.normal(0, 0.02),
                  "S2_full_p90": rng.normal(), "S2_road_mean": rng.normal(),
                  "S2_road_p90": rng.normal(), "S3": rng.normal()})
    bs = {"resamples": 200, "seed": 1, "unstable_below": 0.05}
    out = ra.analyse_row(R, [0.10, 0.15], 80, bs, 1.0, [0.5, 1.0], "0.1")
    t = out["taus"]["0.1"]
    assert set(out["taus"]) == {"0.1", "0.15", "q80"}
    assert abs(out["taus"]["q80"]["positive_rate"] - 0.2) < 0.01
    assert t["auroc"]["S2_full_mean"]["estimate"] > t["auroc"]["S1"]["estimate"] > 0.6
    assert t["auroc"]["S2_road_p90"]["estimate"] < 0.65            # noise feature
    assert t["delta_auroc"]["estimate"] < 0.03                      # S1 adds little to S2
    rc = out["risk_coverage"]
    assert rc["oracle"]["risk"][0] <= rc["S1"]["risk"][0] <= rc["random"]["risk"][0] + 0.02
    assert rc["S1"]["risk"][-1] == pytest.approx(np.mean([r["err"] for r in R]))
