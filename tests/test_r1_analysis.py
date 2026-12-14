import math

import numpy as np
import pytest

from metric_grounding.eval.failure_decomp import TYPE_CODES
from metric_grounding.eval.r1_analysis import (auc_entry, committee_score, committees_for, first_n_table,
                                               half_mass_scenes, is_stable, label_and_types, scene_groups,
                                               t1_check, t1p_check, t2_check, type_subsets)

ARCH = {"uK": "unidepth", "uN": "unidepth", "dK": "depth_pro", "dN": "depth_pro", "mK": "moge", "mN": "moge",
        "v": "dav2"}
REP = {"unidepth": "uK", "depth_pro": "dK", "moge": "mK", "dav2": "v"}
UNCAL = ["uN", "dN", "mN", "v"]
DEV = {"uK": 0.07, "uN": 0.11, "dK": 0.17, "dN": 0.24, "mK": 0.15, "mN": 0.26, "v": 0.175}


def test_label_and_types_abs_and_delta():
    m = {"abs_rel_raw": np.array([0.3, 0.3, 0.3, 0.05]), "abs_rel_scale": np.array([0.05, 0.2, 0.2, 0.05]),
         "abs_rel_affine": np.array([0.05, 0.05, 0.2, 0.05]),
         "delta1_raw": np.array([0.4, 0.9, 0.3, 0.3]), "delta1_scale": np.array([0.6, 0.9, 0.4, 0.4]),
         "delta1_affine": np.array([0.6, 0.9, 0.7, 0.4])}
    y, t = label_and_types(m, {"metric": "abs_rel", "above": "tau_q80"}, 0.1)
    assert y.tolist() == [True, True, True, False]
    assert t.tolist() == [TYPE_CODES["scale"], TYPE_CODES["affine"], TYPE_CODES["structure"], 0]
    y, t = label_and_types(m, {"metric": "delta1", "below": 0.5}, 0.1)
    assert y.tolist() == [True, False, True, True]
    assert t.tolist() == [TYPE_CODES["scale"], 0, TYPE_CODES["affine"], TYPE_CODES["structure"]]


def test_is_stable():
    assert not is_stable(np.array([True] + [False] * 99), 0.05)
    assert is_stable(np.array([True] * 10 + [False] * 90), 0.05)


def test_committees():
    c = committees_for("uK", list(ARCH), ARCH, REP, UNCAL, DEV, "uK")
    assert c["frozen"] == ["dK", "mK", "v"] and c["uncal"] == ["dN", "mN", "v"]
    assert "better" not in c and "ref_cal" not in c          # nothing better than the best model
    assert c["s7"] == ["uN"] and c["loo_moge"] == ["dK", "v"]
    c = committees_for("dK", list(ARCH), ARCH, REP, UNCAL, DEV, "uK")
    assert c["better"] == ["uK", "uN", "mK"] and c["ref_cal"] == ["uK"] and c["s7"] == ["dN"]
    c = committees_for("v", list(ARCH), ARCH, REP, UNCAL, DEV, "uK")
    assert "s7" not in c and c["uncal"] == ["uN", "dN", "mN"]


def test_committee_score_stats_and_nan():
    vals = {("t", "a", "abs"): np.array([0.1, np.nan]), ("t", "b", "abs"): np.array([0.3, 0.2]),
            ("t", "a", "signed"): np.array([-0.1, np.nan]), ("t", "b", "signed"): np.array([0.3, -0.2])}
    get = lambda a, b, s: vals[(a, b, s)]
    assert np.allclose(committee_score(get, "t", ["a", "b"], "abs"), [0.2, 0.2])
    assert np.allclose(committee_score(get, "t", ["a", "b"], "scale"), [0.2, 0.2])


def test_auc_entry_and_type_subsets():
    rng = np.random.default_rng(0)
    y = np.array([True] * 20 + [False] * 80)
    types = np.where(y, np.where(np.arange(100) < 10, TYPE_CODES["scale"], TYPE_CODES["structure"]), 0)
    x = np.where(types == TYPE_CODES["scale"], 5.0, rng.random(100))      # detects scale-type only
    sub = type_subsets(y, types, ["scale", "affine"])
    scenes = np.array([f"s{i % 10}" for i in range(100)])
    g = auc_entry(x, y, scenes, False, 0, 0, sub["global"])
    s = auc_entry(x, y, scenes, False, 0, 0, sub["structure"])
    assert g["auroc"] == 1.0 and g["pos"] == 10 and g["n"] == 90
    assert s["auroc"] < 0.8
    x2 = x.copy()
    x2[0] = np.nan
    e = auc_entry(x2, y, scenes, True, 50, 1)
    assert e["nan_dropped"] == 1 and e["lo"] <= e["auroc"] <= e["hi"]
    assert math.isnan(auc_entry(x, np.zeros(100, bool), scenes, False, 0, 0)["auroc"])


def test_half_mass_scenes():
    y = np.array([1, 1, 1, 1, 0, 1, 0, 1], bool)
    sc = np.array(["a", "a", "a", "a", "b", "b", "c", "c"])
    assert half_mass_scenes(y, sc) == 1            # scene a holds 4 of 6
    assert half_mass_scenes(np.zeros(3, bool), sc[:3]) == 0
    assert half_mass_scenes(np.array([1, 1, 1, 1], bool), np.array(["a", "b", "c", "d"])) == 2


def test_first_n_table():
    sc = ["a"] * 4 + ["b"] * 2
    g = scene_groups(sc)
    score = np.array([0.1, 0.3, 0.9, 0.9, 0.5, 0.6])
    y = np.array([0, 0, 1, 1, 0, 1], bool)
    rows = first_n_table(score, y, g, 2, 0.5)
    assert len(rows) == 1 and rows[0][0] == "a" and rows[0][1] == pytest.approx(0.2) and rows[0][3] is True


def test_kill_checks():
    t1 = t1_check({"uK": 0.014, "dK": 0.56, "mK": 0.52}, 0.05)
    assert t1["all_camera_rows_below"] is False and t1["triggered"] is False
    ent = {"q80": {"s3u": {"auroc": 0.72, "lo": 0.58}}, "abs015": {"combo": {"auroc": 0.69, "lo": 0.62}}}
    t = t1p_check(0.014, ent, 0.05, 0.70, 0.60)
    assert t["a_holds"] and t["b_holds"] and t["triggered"]
    ent["abs015"]["combo"] = {"auroc": 0.71, "lo": 0.61}
    assert not t1p_check(0.014, ent, 0.05, 0.70, 0.60)["triggered"]
    rows = {"r1": {"n_global": 40, "n_structure": 35, "auc_global": 0.9, "auc_structure": 0.85},
            "r2": {"n_global": 5, "n_structure": 300, "auc_global": 0.9, "auc_structure": 0.5}}
    t2 = t2_check(rows, 30, 0.10)
    assert t2["eligible_rows"] == ["r1"] and t2["triggered"] is True
    assert t2_check({"r2": rows["r2"]}, 30, 0.10)["triggered"] is None
