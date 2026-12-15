"""Tests for the P1a temporal-consistency signals (plan docs/p1/p1a_temporal_plan.md Section 5)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from metric_grounding.utils.gt_guard import GroundTruthGuard
from metric_grounding.verify import temporal as tm

REPO = Path(__file__).resolve().parents[1]
LOG11 = math.log(1.1)


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sig = load("run_p1a_temporal_signals")
an = load("run_p1a_temporal_analysis")


def scene(n=8, h=40, w=50, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(5.0, 50.0, size=(h, w)).astype(np.float32)
    road = np.zeros((h, w), dtype=bool)
    road[h // 2:, :] = True
    return [base.copy() for _ in range(n)], road


def run(depths, road, base_region=None):
    tr = tm.SegmentTracker(base_region=base_region)
    return [tr.update(d, road) for d in depths]


# 1. causality
def test_causal_future_frames_do_not_change_past():
    depths, road = scene(n=10)
    for t in range(1, 10):
        depths[t] = depths[t] * np.float32(1.0 + 0.03 * math.sin(t))
    a = run(depths, road)
    changed = [d.copy() for d in depths]
    for t in range(6, 10):
        changed[t] = changed[t] * np.float32(2.0 + t)
    b = run(changed, road)
    keys = ["delta_road", "T1", "T2", "T3", "T1_scaled", "delta_full", "T1_full", "delta_roi", "T1_roi"]
    for t in range(6):
        for k in keys:
            x, y = a[t][k], b[t][k]
            assert (math.isnan(x) and math.isnan(y)) or x == y, (t, k)


# 2. start frames
def test_start_frames_missing():
    depths, road = scene(n=5)
    r = run(depths, road)
    assert all(math.isnan(r[0][k]) for k in ("T1", "T2", "T3", "T1_full", "T1_roi"))
    assert not math.isnan(r[1]["T1"]) and math.isnan(r[1]["T2"]) and math.isnan(r[1]["T3"])
    assert not math.isnan(r[2]["T1"]) and not math.isnan(r[2]["T2"]) and math.isnan(r[2]["T3"])
    assert not math.isnan(r[3]["T3"])


# 3. a constant bias is invisible
def test_constant_bias_gives_zero():
    depths, road = scene(n=6, h=80, w=100)     # ROI 22 x 50 px >= 500
    r = run([d * np.float32(1.37) for d in depths], road)
    for t in range(1, 6):
        assert abs(r[t]["T1"]) < 1e-6 and abs(r[t]["T1_full"]) < 1e-6 and abs(r[t]["T1_roi"]) < 1e-6
    for t in range(2, 6):
        assert abs(r[t]["T2"]) < 1e-6
    assert abs(r[5]["T3"]) < 1e-6


# 4. a single-frame scale jump (and the false spike at the recovery frame)
def test_single_frame_jump():
    depths, road = scene(n=7)
    k = 3
    depths[k] = depths[k] * np.float32(1.1)
    r = run(depths, road)
    assert r[k]["T1"] == pytest.approx(LOG11, abs=1e-6)
    assert r[k + 1]["T1"] == pytest.approx(LOG11, abs=1e-6)          # recovery frame spike
    assert r[k + 2]["T1"] == pytest.approx(0.0, abs=1e-6)
    assert r[k]["T2"] == pytest.approx(LOG11, abs=1e-6)
    assert r[k + 1]["T2"] == pytest.approx(2 * LOG11, abs=1e-6)
    assert r[k + 2]["T2"] == pytest.approx(LOG11, abs=1e-6)
    assert r[k]["T1_scaled"] == pytest.approx(0.0, abs=1e-6)          # pure scale change


# 5. too few pixels
def test_too_few_pixels():
    depths, road = scene(n=6, h=40, w=50)      # road = 20 x 50 = 1000 px
    small = np.zeros_like(road)
    small[30:35, :10] = True                   # 50 px < 500
    roads = [road, road, road, small, road, road]
    tr = tm.SegmentTracker()
    r = [tr.update(d, m) for d, m in zip(depths, roads)]
    assert math.isnan(r[3]["delta_road"]) and math.isnan(r[3]["T1"])
    assert math.isnan(r[4]["T1"])              # P_4 = road_4 & road_3 is still small
    assert math.isnan(r[4]["T2"]) and math.isnan(r[5]["T2"])
    assert not math.isnan(r[5]["T1"])
    # T3 at 5: finite Delta in the window = {1, 2, 5} -> 3 values
    assert not math.isnan(r[5]["T3"])


def test_t3_window_and_ddof():
    d = [float("nan"), 0.1, -0.1, 0.3, float("nan")] + [0.0] * 10
    s = tm.temporal_series(d)
    assert s["T3"][3] == pytest.approx(float(np.std([0.1, -0.1, 0.3])))
    assert s["T3"][4] == pytest.approx(float(np.std([0.1, -0.1, 0.3])))    # missing Delta_4: window values kept
    # at t = 13 the window is 4..13: Delta_4 missing, 5..13 are 0 -> std 0
    assert s["T3"][13] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        tm.temporal_series([0.1, 0.2])


# 6. gaps restart the segment
def test_segments_and_gap_restart():
    assert tm.segments([0, 1, 2, 5, 6, 9]) == [[0, 1, 2], [3, 4], [5]]
    with pytest.raises(ValueError):
        tm.segments([0, 2, 1])
    depths, road = scene(n=5)
    rows = sig.process_sequence([0, 1, 2, 7, 8], [f"{i}" for i in (0, 1, 2, 7, 8)],
                                lambda v, n: depths[[0, 1, 2, 7, 8].index(int(n))], lambda n: road,
                                ["m"], lambda h, w: None)
    assert [r["t"] for r in rows] == [0, 1, 2, 0, 1]
    assert math.isnan(rows[3]["T1"]) and not math.isnan(rows[4]["T1"])


# 7. guard: R1 runs and LiDAR-like paths are refused (separate process: the guard refuses to start when the
#    evaluation package is imported, which this test module does)
def test_p1_guard_blocks_r1_runs(tmp_path):
    import subprocess
    import sys
    code = r"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from metric_grounding.data import p1_guard
from metric_grounding.utils.gt_guard import GroundTruthGuard
tmp = Path(sys.argv[1])
out = tmp / "outputs"
r1 = out / "20261215-024406_r1_ddad_decomp_dev"
r1.mkdir(parents=True)
(r1 / "decomp_per_frame.csv").write_text("x", encoding="utf-8")
lidar = tmp / "ddad" / "ddad_train_val" / "000000" / "point_cloud"
lidar.mkdir(parents=True)
(lidar / "x.npz").write_text("x", encoding="utf-8")
ok = out / "20261213-031423_e3_ddad_unidepth_v2_vitl_K_dev"
ok.mkdir(parents=True)
(ok / "a.npz").write_text("x", encoding="utf-8")
paths = {"e3_ddad": {"ddad_root": str(tmp / "ddad"), "gt_val_zip": str(tmp / "gt.zip"),
                     "moge_eval_ddad_zip": str(tmp / "m.zip")},
         "e2_0": {"moge_eval_data_root": str(tmp / "moge")}}
dirs, files = p1_guard.p1_ddad_guard_lists(paths, out)
assert r1 in dirs and lidar in dirs
refused = 0
with GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files):
    for p in (r1 / "decomp_per_frame.csv", lidar / "x.npz"):
        try:
            open(p, encoding="utf-8").close()
        except PermissionError:
            refused += 1
    open(ok / "a.npz", encoding="utf-8").close()
assert refused == 2
print("OK")
"""
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path), str(REPO / "src")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr


# 8. DDAD time order
def test_ddad_time_order_check():
    sig.check_ddad_time_order([{"scene": "a", "sample_idx": "0", "time_rank": "0"},
                               {"scene": "a", "sample_idx": "1", "time_rank": "1"}])
    with pytest.raises(SystemExit):
        sig.check_ddad_time_order([{"scene": "a", "sample_idx": "0", "time_rank": "1"}])


# 9. region bounds on the actual KITTI sizes
@pytest.mark.parametrize("h,w,garg,roi", [
    (370, 1224, (151, 366, 43, 1180), (240, 341, 306, 918)),
    (376, 1241, (153, 372, 44, 1196), (244, 346, 310, 931)),
])
def test_region_bounds(h, w, garg, roi):
    """Hand values: int(Decimal(fraction) * size) for Garg (evaluation truncation), floor / ceil for the ROI."""
    from decimal import Decimal
    from metric_grounding.eval.crops import crop_bounds
    from metric_grounding.verify.signals import garg_bounds
    fr = ("0.40810811", "0.99189189", "0.03594771", "0.96405229")
    assert tuple(int(Decimal(f) * n) for f, n in zip(fr, (h, h, w, w))) == garg
    assert garg_bounds(h, w) == garg
    assert tuple(crop_bounds(h, w, "garg")) == garg
    assert tm.roi_bounds(h, w) == roi
    m = tm.roi_mask(h, w)
    assert m.sum() == (roi[1] - roi[0]) * (roi[3] - roi[2])
    assert tm.garg_mask(h, w).sum() == (garg[1] - garg[0]) * (garg[3] - garg[2])


# 10. DDAD downsampling
def test_ddad_downsample_shape_and_alignment():
    d = np.arange(1216 * 1936, dtype=np.float32).reshape(1216, 1936)
    m = np.zeros((1216, 1936), dtype=bool)
    m[::4, ::4] = True
    ds, ms = tm.downsample(d), tm.downsample(m)
    assert ds.shape == (304, 484) and ms.shape == (304, 484)
    assert ms.all()
    assert ds[1, 1] == d[4, 4]


def test_ddad_mask_unpack_roundtrip():
    m = np.random.default_rng(1).random((7, 9)) > 0.5
    z = {"road_bits": np.packbits(m.ravel()), "shape": np.array(m.shape, dtype=np.int32)}
    assert (sig.unpack_ddad_mask(z) == m).all()


def test_frame_change_ignores_invalid_and_region():
    a = np.full((30, 30), 10.0)
    b = np.full((30, 30), 11.0)
    b[0, 0] = np.nan
    a[1, 1] = 0.0
    r = tm.frame_change(a, b, None, min_pixels=10)
    assert r["n"] == 898 and r["delta"] == pytest.approx(math.log(1.1))
    reg = np.zeros((30, 30), dtype=bool)
    reg[:2, :2] = True
    assert math.isnan(tm.frame_change(a, b, reg, min_pixels=10)["delta"])


def test_gate_logic():
    G = {"auroc_min": 0.70, "rows_min": 4, "row_floor": 0.50, "target_variants": ["u_none", "u_K"],
         "baseline_margin": 0.05, "ddad_ci_lo_min": 0.60, "reading": "B"}
    vs = ["u_none", "u_K", "a", "b", "c", "d", "e"]
    rows = []
    for ds in ("ddad", "kitti"):
        for v in vs:
            rows.append({"dataset": ds, "variant": v, "signal": "T1", "label": "q80", "subset": "own",
                         "auroc": 0.75, "stable": True, "lo": 0.65})
            rows.append({"dataset": ds, "variant": v, "signal": "T1", "label": "q80", "subset": "common",
                         "auroc": 0.75, "stable": True, "lo": 0.65})
            rows.append({"dataset": ds, "variant": v, "signal": "b1_flip_median", "label": "q80",
                         "subset": "common", "auroc": 0.68, "stable": True, "lo": 0.6})
    g = an.gate(rows, G, vs, ["T1"])
    assert g["T1"]["pass_reading_A"] and g["T1"]["pass_reading_B"] and g["pass"]
    # KITTI condition 3 fails -> reading A passes, reading B (binding) fails
    for r in rows:
        if r["dataset"] == "kitti" and r["signal"] == "T1" and r["subset"] == "common":
            r["auroc"] = 0.70
    g = an.gate(rows, G, vs, ["T1"])
    assert g["T1"]["pass_reading_A"] and not g["T1"]["pass_reading_B"] and not g["pass"]
    for r in rows:
        if r["dataset"] == "kitti" and r["signal"] == "T1" and r["subset"] == "common":
            r["auroc"] = 0.75
    # baseline too close (0.75 - 0.72 < 0.05) -> condition 3 fails
    for r in rows:
        if r["signal"] == "b1_flip_median":
            r["auroc"] = 0.72
    assert not an.gate(rows, G, vs, ["T1"])["T1"]["pass_reading_A"]
    for r in rows:
        if r["signal"] == "b1_flip_median":
            r["auroc"] = 0.60
    # DDAD CI lower bound too low -> reading A fails
    for r in rows:
        if r["dataset"] == "ddad" and r["signal"] == "T1" and r["subset"] == "common":
            r["lo"] = 0.55
    assert not an.gate(rows, G, vs, ["T1"])["T1"]["pass_reading_A"]
    for r in rows:
        r["lo"] = 0.65 if r["signal"] == "T1" else r["lo"]
    # cross-variant patchwork: DDAD passes only with u_none, KITTI only with u_K -> reading B fails
    for r in rows:
        if r["signal"] == "T1" and r["subset"] == "common":
            if (r["dataset"], r["variant"]) in (("ddad", "u_K"), ("kitti", "u_none")):
                r["auroc"] = 0.66
    g = an.gate(rows, G, vs, ["T1"])
    assert g["T1"]["c3_ddad"] and g["T1"]["c3_kitti"] and g["T1"]["c3_same_variant_both"] == []
    assert [x["variant"] for x in g["T1"]["c3_rows_ddad"] if x["pass"]] == ["u_none"]
    assert [x["variant"] for x in g["T1"]["c3_rows_kitti"] if x["pass"]] == ["u_K"]
    assert g["T1"]["pass_reading_A"] and not g["T1"]["pass_reading_B"] and not g["pass"]
    for r in rows:
        if r["signal"] == "T1" and r["subset"] == "common":
            r["auroc"] = 0.75
    assert an.gate(rows, G, vs, ["T1"])["T1"]["c3_same_variant_both"] == ["u_K", "u_none"]
    # a stable row below 0.5 -> condition 2 fails
    rows[0]["auroc"] = 0.45
    assert not an.gate(rows, G, vs, ["T1"])["T1"]["c2"]
