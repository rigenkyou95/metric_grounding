import math

import numpy as np
import pytest

from metric_grounding.eval.dimed_compare import check, pair_records, summarize


def rec(name, s, d1=0.9, rel=0.1, n=100):
    return {"filename": name, "metric_scale": s, "depth_metric": {"delta1": d1, "rel": rel}, "n_pix": n}


def test_summarize_matches_definitions():
    rs = [rec("a", 0.5, d1=0.4), rec("b", 2.0, d1=0.9), rec("c", 1.0, d1=1.0)]
    s = summarize(rs)
    l = np.log([2.0, 0.5, 1.0])               # ln(1 / s*)
    assert s["bias"] == pytest.approx(l.mean())
    assert s["dispersion"] == pytest.approx(np.std(l))       # population std, as DIMED
    assert s["abs_err"] == pytest.approx(np.mean(np.abs(l)))
    assert s["fail_rate"] == pytest.approx(1 / 3)
    assert s["delta1"] == pytest.approx((0.4 + 0.9 + 1.0) / 3)


def test_bias_sign_positive_means_too_deep():
    # s* = median(gt / pred) < 1  -> prediction deeper than gt -> positive bias
    assert summarize([rec("a", 0.8)])["bias"] > 0


def test_pair_records_requires_same_filenames():
    with pytest.raises(ValueError):
        pair_records([rec("a", 1.0)], [rec("b", 1.0)])
    with pytest.raises(ValueError):
        pair_records([rec("a", 1.0), rec("a", 1.0)], [rec("a", 1.0)])


def test_check_identical_passes_and_shift_fails():
    ref = [rec(str(i), 1.0 + 0.01 * i) for i in range(50)]
    table = {k: v for k, v in summarize(ref).items() if k in ("delta1", "rel", "bias", "dispersion", "abs_err")}
    out = check(ref, ref, table, 0.003, 0.01)
    assert out["pass"] and out["per_image"]["abs_dlns_max"] == 0.0 and out["per_image"]["n_pix_identical"] == 50
    shifted = [dict(r, metric_scale=r["metric_scale"] * math.exp(0.02)) for r in ref]
    out = check(shifted, ref, table, 0.003, 0.01)
    assert not out["pass_per_image"] and not out["pass_table"]
    assert out["diff_vs_table"]["bias"] == pytest.approx(-0.02)
