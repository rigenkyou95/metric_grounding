"""Tests for the helpers of scripts/run_e3_ddad_signals.py (S5, B2, quarter region, mask packing)."""

import importlib.util
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sig = _load("run_e3_ddad_signals")
masks = _load("run_e3_ddad_road_masks")


def test_s5_causal():
    s = [1.0, 2.0, float("nan"), 1.0, 4.0]
    v = [True, True, False, True, True]
    out = sig.s5_series(s, v, window=5)
    assert math.isnan(out[0]) and math.isnan(out[2])
    assert out[1] == math.log(2.0)
    assert out[3] == abs(0.0 - np.median([0.0, math.log(2.0)]))
    # changing a later frame leaves earlier outputs unchanged
    out2 = sig.s5_series(s[:4] + [100.0], v)
    assert out2[:4] == out[:4] or all((a == b) or (math.isnan(a) and math.isnan(b)) for a, b in zip(out2[:4], out[:4]))
    # window: only the last 2 valid frames count
    out3 = sig.s5_series([1.0, 1.0, 8.0, 8.0], [True] * 4, window=2)
    assert out3[3] == abs(math.log(8.0) - np.median([0.0, math.log(8.0)]))


def test_image_stats():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:5] = 255
    st = sig.image_stats(img)
    assert st["b2_sat_frac"] == 0.5 and abs(st["b2_lum_mean"] - 127.5) < 1e-9 and st["b2_lap_var"] > 0


def test_quarter_region_and_packing():
    m = np.zeros((8, 8), bool)
    m[4:, :] = True
    q = sig.quarter_region(m, (2, 2))
    assert q.tolist() == [[False, False], [True, True]]
    m2 = np.random.default_rng(0).random((5, 13)) > 0.5
    assert np.array_equal(sig.unpack_mask(masks.pack_mask(m2)), m2)


def test_variant_architectures():
    for v in ("unidepth_v2_vitl_K", "unidepth_v2_vitl_none", "depth_pro_K", "moge2_vitl_none",
              "dav2_metric_vkitti_vits_none"):
        assert v.rsplit("_", 1)[0] in sig.ARCH


ev = _load("run_e3_ddad_eval")


def test_eval_metrics_and_pairing():
    gt = np.array([10.0, 20.0, 0.5, 90.0, 40.0])
    p1 = np.array([11.0, 20.0, 5.0, 90.0, np.nan])
    p2 = np.array([10.0, 10.0, 5.0, 85.0, 40.0])
    ok = ev.paired_mask(gt, [p1, p2], 1.0, 80.0, False)
    assert ok.tolist() == [True, True, False, False, False]
    ok200 = ev.paired_mask(gt, [p1, p2], 1.0, 200.0, True)
    assert ok200.tolist() == [True, True, False, True, False]
    m = ev.frame_metrics(p1[ok], gt[ok], 1.0, 80.0)
    assert abs(m["abs_rel"] - 0.05) < 1e-12 and m["delta1"] == 1.0
    m2 = ev.frame_metrics(np.array([5.0, 10.0]), np.array([10.0, 20.0]), 1.0, 80.0)
    assert abs(m2["s_star"] - 2.0) < 1e-12 and m2["abs_rel_oracle_s"] < 1e-12
    assert abs(m2["log_bias"] + np.log(2.0)) < 1e-12
    m3 = ev.frame_metrics(np.array([0.5, 100.0]), np.array([10.0, 20.0]), 1.0, 80.0)
    assert m3["clip_lo_frac"] == 0.5 and m3["clip_hi_frac"] == 0.5


def test_c3_ratio():
    an = _load("run_e3_ddad_dev_analysis")
    rng = np.random.default_rng(1)
    s_star = rng.normal(0, 0.2, 500)
    f1 = s_star + rng.normal(0.05, 0.1, 500)
    c = an.c3_ratio(s_star, f1)
    assert 1.6 < c["r"] < 2.4 and abs(c["median_residual"] - 0.05) < 0.02
