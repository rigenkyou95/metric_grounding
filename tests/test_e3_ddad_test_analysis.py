import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ta", REPO / "scripts" / "run_e3_ddad_test_analysis.py")
ta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ta)

C3 = {"usable_if_r_at_least": 1.0, "usable_auroc_min": 0.70, "not_usable_auroc_max": 0.65}


def test_combo_prob_matches_fitter():
    from metric_grounding.eval.verifier_stats import fit_logistic, predict_logistic
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = X[:, 0] + rng.normal(size=200) > 0.5
    m = fit_logistic(X, y, 1.0)
    c = {"mean": m["mean"].tolist(), "std": m["std"].tolist(), "beta": m["beta"].tolist()}
    assert np.allclose(ta.combo_prob(c, X), predict_logistic(m, X))


def test_fill_missing_s1():
    out = ta.fill_missing_s1(np.array([0.1, np.nan, 0.3]))
    assert out.tolist() == [0.1, 1.3, 0.3]


def test_c2():
    r = lambda a, lo, hi: {"auroc": a, "lo": lo, "hi": hi}  # noqa: E731
    assert ta.c2_verdict({"a": r(0.5, 0.4, 0.58), "b": r(0.52, 0.45, 0.59)}, ["a", "b"]) == "REPLICATED"
    assert ta.c2_verdict({"a": r(0.61, 0.52, 0.7), "b": r(0.5, 0.4, 0.58)}, ["a", "b"]) == "CONTRADICTED"
    assert ta.c2_verdict({"a": r(0.57, 0.48, 0.66), "b": r(0.5, 0.4, 0.58)}, ["a", "b"]) == "INCONCLUSIVE"


def test_c3():
    rows = {"a": {"stable": True, "r": 1.5, "s1_auroc": 0.8}, "b": {"stable": True, "r": 0.5, "s1_auroc": 0.6},
            "c": {"stable": False, "r": 0.5, "s1_auroc": 0.9}}
    assert ta.c3_verdict(rows, C3)["verdict"] == "HOLDS"
    rows["b"]["s1_auroc"] = 0.66
    assert ta.c3_verdict(rows, C3)["verdict"] == "PARTIAL"
    rows["a"]["s1_auroc"] = 0.69
    assert ta.c3_verdict(rows, C3)["verdict"] == "FAILS"
    one_side = {"a": {"stable": True, "r": 1.5, "s1_auroc": 0.8}}
    assert ta.c3_verdict(one_side, C3)["verdict"] == "FAILS"   # needs a row on each side


def test_c1():
    rule = {"auroc_min": 0.70, "rows_min": 2}
    row = lambda met, a, st=True: {"stable": st, "c1": {"s3": {"met": met, "auroc": a}}}  # noqa: E731
    assert ta.c1_verdict({"a": row(True, 0.8), "b": row(True, 0.75)}, rule, ["s3"])["verdict"] == "HOLDS"
    assert ta.c1_verdict({"a": row(True, 0.8), "b": row(False, 0.75)}, rule, ["s3"])["verdict"] == "WEAK"
    assert ta.c1_verdict({"a": row(True, 0.8), "b": row(True, 0.75, False)}, rule, ["s3"])["verdict"] == "FAILS"
