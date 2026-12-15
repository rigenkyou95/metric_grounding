"""Tests for the helpers of the R2 CPU entry points (signals, evaluation, analysis)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from metric_grounding.eval.headroom import frame_values
from metric_grounding.eval.metrics import compute_metrics
from metric_grounding.eval.protocols import STANDARD_EIGEN
from metric_grounding.verify.pairwise import all_pair_stats

REPO = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sig = load("run_r2_kitti_signals")
ev = load("run_r2_kitti_eval")
an = load("run_r2_kitti_analysis")


def test_focal_from_row():
    assert sig.focal_from_row({"pred_fx": "700.5"}) == 700.5
    assert sig.focal_from_row({"extra": json.dumps({"pred_fx": 720.0})}) == 720.0
    assert sig.focal_from_row({"extra": json.dumps({"pred_f_px": 650.0})}) == 650.0     # Depth Pro
    assert math.isnan(sig.focal_from_row({"extra": "{}"}))
    assert math.isnan(sig.focal_from_row({"pred_fx": "", "extra": ""}))


def test_flip_matches_depth(tmp_path):
    d, other = tmp_path / "depth", tmp_path / "other"
    assert sig.flip_matches_depth({"mode": "flip_only", "source_run": str(d)}, other, d)
    assert not sig.flip_matches_depth({"mode": "flip_only", "source_run": str(other)}, other, d)
    assert sig.flip_matches_depth({"mode": "full", "store_depth": True, "reference_run": None}, d, d)
    assert not sig.flip_matches_depth({"mode": "full", "store_depth": True, "reference_run": None}, other, d)
    assert sig.flip_matches_depth({"mode": "full", "store_depth": False, "reference_run": str(d)}, other, d)
    assert not sig.flip_matches_depth({"mode": "full", "store_depth": False, "reference_run": None}, other, d)


def test_frozen_s3_excludes_own_architecture():
    rng = np.random.default_rng(1)
    g = {v: np.exp(rng.normal(size=50)) * 10 for v in ("uK", "uN", "dK", "mK", "a")}
    pairs = all_pair_stats(g)
    arch = {"uK": "u", "uN": "u", "dK": "d", "mK": "m", "a": "a"}
    rep = {"u": "uK", "d": "dK", "m": "mK", "a": "a"}
    want = float(np.median([pairs[("uN", m)]["abs"] for m in ("dK", "mK", "a")]))
    assert sig.frozen_s3(pairs, "uN", arch, rep) == want
    want = float(np.median([pairs[("dK", m)]["abs"] for m in ("uK", "mK", "a")]))
    assert sig.frozen_s3(pairs, "dK", arch, rep) == want


def _frame(seed=0, h=375, w=1242):
    rng = np.random.default_rng(seed)
    gt = np.zeros((h, w))
    sel = rng.random((h, w)) < 0.05
    gt[sel] = rng.uniform(0.5, 90, sel.sum())
    preds = {v: (gt * rng.uniform(0.8, 1.2) + rng.normal(0, 1, (h, w))).astype(np.float32) for v in ("a", "b")}
    preds["b"][200, 600] = np.nan
    return gt, preds


def test_evaluate_frame_raw_metrics_equal_e1_definition():
    gt, preds = _frame()
    rng = {"lo": 1.0, "hi": 80.0, "bands": [[1, 10], [10, 20], [20, 40], [40, 80]]}
    rows = ev.evaluate_frame(gt, preds, {}, rng, 20)
    fv = frame_values(gt, preds, STANDARD_EIGEN, "", "", -1)
    for r in rows:
        e1 = compute_metrics(fv.gt, 1.0 * fv.preds[r["variant"]], 1.0, 80.0)    # E1 headroom raw row
        assert r["abs_rel"] == e1["AbsRel"] and r["rmse"] == e1["RMSE"] and r["delta1"] == e1["delta1"]
        assert r["abs_rel_raw"] == pytest.approx(r["abs_rel"], abs=1e-15)
        assert r["n_valid"] == fv.common_pixels and r["frame_valid"] == 1
    assert ev.paired_mask(gt, preds.values()).sum() == fv.common_pixels


def test_evaluate_frame_below_min_pixels():
    gt = np.zeros((375, 1242))
    gt[300, 100:120] = 10.0
    rows = ev.evaluate_frame(gt, {"a": np.ones_like(gt) * 9}, {}, {"lo": 1, "hi": 80, "bands": [[1, 80]]}, 20)
    assert rows == [{"variant": "a", "frame_valid": 0, "n_valid": 0}]


def test_t0_compare():
    rows = [{"variant": "a", "drive": "d", "frame": "1", "frame_valid": 1, "abs_rel": 0.1}]
    ref = [{"method": "A", "drive": "d", "frame": "1", "AbsRel": "0.1"}]
    assert ev.t0_compare(rows, ref, {"a": "A"}, {"abs_rel": "AbsRel"}, 1e-9, "x")["pass"]
    ref[0]["AbsRel"] = "0.1000001"
    assert not ev.t0_compare(rows, ref, {"a": "A"}, {"abs_rel": "AbsRel"}, 1e-9, "x")["pass"]
    assert not ev.t0_compare(rows, [], {"a": "A"}, {"abs_rel": "AbsRel"}, 1e-9, "x")["pass"]   # missing


def test_auc_ci_drops_nonfinite():
    x = np.array([0.1, 0.9, np.nan, 0.8, 0.2])
    y = np.array([0, 1, 1, 1, 0], bool)
    e = an.auc_ci(x, y, ["a", "a", "b", "b", "b"], 0, 0)
    assert e["n"] == 4 and e["dropped"] == 1 and e["auroc"] == 1.0
    e = an.auc_ci(x, np.zeros(5, bool), ["a"] * 5, 0, 0)
    assert math.isnan(e["auroc"])


def test_road_scale_variant_of():
    rs = load("run_r2_kitti_road_scale")
    assert rs.variant_of({"model": "unidepth_v2_vitl", "intrinsics": "kitti"}) == "unidepth_v2_vitl_K"
    assert rs.variant_of({"model": "dav2_metric_vkitti_vits", "intrinsics": "none"}) == "dav2_metric_vkitti_vits_none"


def test_v0_s3_matches_s3_per_model():
    from metric_grounding.verify.signals import s3_per_model
    rng = np.random.default_rng(3)
    names = sig.V0_MODELS                           # V0 key -> R2 variant
    grids = {k: np.exp(rng.normal(size=300)) * 20 for k in sorted(names)}
    grids[sorted(names)[1]][5] = np.nan
    want = s3_per_model(grids)                      # V0: sorted keys, each pair once
    pairs = all_pair_stats({names[k]: g for k, g in grids.items()})
    row = {sig.pair_col(a, b, "abs"): st["abs"] for (a, b), st in pairs.items()}
    for k, v in names.items():
        assert sig.v0_s3(row, v) == want[k]         # exact


def test_time_ordered_groups():
    keys = [("a", "0000000069"), ("b", "0000000003"), ("a", "0000000054"), ("a", "0000000100")]
    g = an.time_ordered_groups(keys)
    assert g["a"].tolist() == [2, 0, 3] and g["b"].tolist() == [1]
