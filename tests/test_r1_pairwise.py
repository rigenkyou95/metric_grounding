import math

import numpy as np
import pytest

from metric_grounding.verify.pairwise import (all_pair_stats, committee_score, committee_signed, focal_disagreement,
                                              pair_stats)
from metric_grounding.verify.signals import pair_disagreement, sample_grid


def _grids(seed=0):
    rng = np.random.default_rng(seed)
    base = np.exp(rng.uniform(0, 4.3, (120, 200)))
    maps = {"a": base, "b": 0.8 * base, "c": base * np.exp(rng.normal(0, 0.1, base.shape)), "d": base + 3.0}
    maps["c"][0, :10] = np.nan
    return {k: sample_grid(v) for k, v in maps.items()}


def test_pair_stats_pure_scale():
    g = _grids()
    st = pair_stats(g["b"], g["a"])
    assert st["signed"] == pytest.approx(math.log(0.8), abs=1e-6)   # clipping at 1 m touches a few points
    assert st["struct"] == pytest.approx(0.0, abs=1e-6)
    assert st["abs"] == pytest.approx(-math.log(0.8), abs=1e-6)


def test_pair_stats_abs_equals_v0_pair_disagreement_bitwise():
    g = _grids(1)
    for a in g:
        for b in g:
            if a != b:
                assert pair_stats(g[a], g[b])["abs"] == pair_disagreement(g[a], g[b])


def test_pair_stats_no_overlap():
    x = np.array([np.nan, 1.0])
    y = np.array([2.0, np.nan])
    st = pair_stats(x, y)
    assert st["n"] == 0 and math.isnan(st["abs"])


def test_committee_reproduces_e3_s3_expression():
    g = _grids(2)
    pairs = all_pair_stats(g)
    for target in g:
        others = [m for m in g if m != target]
        # E3 run_e3_ddad_signals.py: median over members of median |log(g_target / g_member)|
        ref = []
        for m in others:
            ok = np.isfinite(g[target]) & np.isfinite(g[m])
            ref.append(float(np.median(np.abs(np.log(g[target][ok] / g[m][ok])))))
        assert committee_score(pairs, target, g) == float(np.median(ref))


def test_committee_skips_target_and_nan_members():
    pairs = {("t", "x"): {"abs": 0.1, "signed": -0.1, "struct": 0.0},
             ("t", "y"): {"abs": float("nan"), "signed": float("nan"), "struct": float("nan")},
             ("t", "z"): {"abs": 0.3, "signed": 0.2, "struct": 0.1}}
    assert committee_score(pairs, "t", ["t", "x", "y", "z"]) == pytest.approx(0.2)
    assert committee_score(pairs, "t", ["x", "z"], "signed") == pytest.approx(0.15)
    assert committee_signed(pairs, "t", ["x", "z"]) == pytest.approx(0.05)
    assert math.isnan(committee_score(pairs, "t", ["y"]))


def test_focal_disagreement():
    f = {"u": 2000.0, "d": 1600.0, "m": 2500.0, "x": float("nan")}
    assert focal_disagreement(f, "u", ["d", "m", "x"]) == pytest.approx(
        np.median([abs(math.log(2000 / 1600)), abs(math.log(2000 / 2500))]))
    assert math.isnan(focal_disagreement(f, "x", ["u"]))
    assert math.isnan(focal_disagreement(f, "u", ["x"]))
