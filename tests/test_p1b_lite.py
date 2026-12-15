"""Tests for P1b-lite (verify/zoom.py, the subset draw, the analysis kill rule and the inference guard)."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.verify import zoom as zm  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# 1. subset draw: one frame per consecutive segment, deterministic, a new rng per call
def test_sample_frames_segments_and_seed():
    groups = {"b": list(range(100)), "a": list(range(1000, 1050))}
    p1 = zm.sample_frames(groups, 8, seed=20261208)
    p2 = zm.sample_frames(groups, 8, seed=20261208)
    assert p1 == p2 and list(p1) == ["a", "b"]
    for name, picks in p1.items():
        segs = np.array_split(np.arange(len(groups[name])), 8)
        assert len(picks) == 8
        for seg, pick in zip(segs, picks):
            assert groups[name][seg[0]] <= pick <= groups[name][seg[-1]]
    # the rng runs over scenes in name order: scene "a" is drawn first
    rng = np.random.default_rng(20261208)
    first = np.array_split(np.arange(50), 8)[0]
    assert p1["a"][0] == 1000 + int(first[int(rng.integers(0, first.size))])
    assert zm.sample_frames(groups, 8, seed=1) != p1
    with pytest.raises(ValueError):
        zm.sample_frames({"x": [1, 2]}, 8)


# 2. crop box and effective factors (rounding)
def test_crop_box_and_factors():
    b = zm.crop_box(1216, 1936, 1.5)
    assert (b["h_c"], b["w_c"], b["y0"], b["x0"]) == (811, 1291, 202, 322)
    sx, sy, se = zm.effective_factors(b)
    assert sx == 1936 / 1291 and sy == 1216 / 811 and se == pytest.approx(math.sqrt(sx * sy))
    k = zm.crop_box(375, 1242, 2.0)
    assert (k["h_c"], k["w_c"], k["y0"], k["x0"]) == (188, 621, 93, 310)
    assert zm.crop_box(10, 10, 1.0) == {"x0": 0, "y0": 0, "w_c": 10, "h_c": 10, "W": 10, "H": 10}


# 3. zoomed intrinsics: hand values, and they map the projection of a 3-D point like the pixel-centre resampling
def test_zoom_intrinsics_hand_values_and_projection():
    K = {"fx": 2181.53, "fy": 2181.60, "cx": 928.02, "cy": 615.96}
    b = zm.crop_box(1216, 1936, 2.0)          # h_c 608, w_c 968, y0 304, x0 484
    k2 = zm.zoom_intrinsics(K, b)
    assert k2["fx"] == pytest.approx(2.0 * 2181.53) and k2["fy"] == pytest.approx(2.0 * 2181.60)
    assert k2["cx"] == pytest.approx((928.02 - 484 + 0.5) * 2.0 - 0.5)
    assert k2["cy"] == pytest.approx((615.96 - 304 + 0.5) * 2.0 - 0.5)
    X, Y, Z = 1.3, -0.4, 17.0
    u, v = K["fx"] * X / Z + K["cx"], K["fy"] * Y / Z + K["cy"]
    u2, v2 = k2["fx"] * X / Z + k2["cx"], k2["fy"] * Y / Z + k2["cy"]
    sx, sy, _ = zm.effective_factors(b)
    assert u2 == pytest.approx((u - b["x0"] + 0.5) * sx - 0.5)
    assert v2 == pytest.approx((v - b["y0"] + 0.5) * sy - 0.5)


# 4. zoom image: size, content of the crop, and a uniform image stays uniform
def test_zoom_image():
    img = np.full((120, 200, 3), 77, np.uint8)
    b = zm.crop_box(120, 200, 1.5)
    z = zm.zoom_image(img, b)
    assert z.shape == img.shape and z.dtype == np.uint8 and np.all(z == 77)
    img2 = np.zeros((120, 200, 3), np.uint8)
    img2[:, :100] = 255
    z2 = zm.zoom_image(img2, zm.crop_box(120, 200, 2.0))
    assert z2[:, :90].min() == 255 and z2[:, 110:].max() == 0


# 5. m_s: constant fields give log(b / a); non-positive pixels are ignored; alpha recovers D ~ s^-alpha
def test_zoom_log_ratio_and_alpha():
    b = zm.crop_box(100, 160, 2.0)
    d1 = np.full((100, 160), 20.0, np.float32)
    ds = np.full((100, 160), 20.0 * 2.0 ** -0.3, np.float32)
    m, n = zm.zoom_log_ratio(d1, ds, b)
    assert m == pytest.approx(-0.3 * math.log(2.0), abs=1e-6) and n == 50 * 80
    d1[b["y0"], b["x0"]] = np.nan
    assert zm.zoom_log_ratio(d1, ds, b)[1] == 50 * 80 - 1
    ls = [math.log(1.5), math.log(2.0)]
    assert zm.fit_alpha(ls, [-0.25 * x for x in ls]) == pytest.approx(0.25)
    assert zm.fit_alpha(ls, [-0.2 * ls[0], float("nan")]) == pytest.approx(0.2)
    assert math.isnan(zm.fit_alpha(ls, [float("nan")] * 2))
    # least squares through the origin with noise
    ms = [-0.1 * ls[0] + 0.01, -0.1 * ls[1] - 0.02]
    assert zm.fit_alpha(ls, ms) == pytest.approx(-(ls[0] * ms[0] + ls[1] * ms[1]) / (ls[0] ** 2 + ls[1] ** 2))


# 6. B1 split: B1 equals E3 flip_stats bit for bit; pure scale and pure structure separate
def test_b1_split_matches_e3_and_separates():
    e3 = load("run_e3_ddad_inference")
    rng = np.random.default_rng(3)
    d = rng.uniform(2, 80, (60, 90)).astype(np.float32)
    df = (d * np.exp(rng.normal(0.02, 0.05, d.shape))).astype(np.float32)
    d[0, :5] = np.nan
    df[1, :3] = 0
    s = zm.b1_split(d, df)
    ref = e3.flip_stats(d, df)
    assert s["b1"] == ref["flip_absdlog_median"] and s["b1_valid_frac"] == ref["flip_valid_frac"]
    sc = zm.b1_split(d, d * np.float32(1.1))
    assert sc["b1_scale"] == pytest.approx(math.log(1.1), abs=1e-6) and sc["b1_struct"] == pytest.approx(0, abs=1e-6)
    alt = np.where(np.indices(d.shape)[1] % 2 == 0, 1.1, 1 / 1.1).astype(np.float32)
    st = zm.b1_split(np.nan_to_num(d, nan=5.0), np.nan_to_num(d, nan=5.0) * alt)
    assert st["b1_scale"] < 1e-6 and st["b1_struct"] == pytest.approx(math.log(1.1), abs=1e-6)


# 7. between-scene share and the kill rule
def test_between_scene_share_and_kill_rule():
    assert zm.between_scene_share([1, 1, 3, 3], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert zm.between_scene_share([1, 3, 1, 3], ["a", "a", "b", "b"]) == pytest.approx(0.0)
    assert zm.between_scene_share([1, 2, 3, np.nan], ["a", "a", "b", "b"]) == pytest.approx(
        np.var([1.5, 1.5, 3]) / np.var([1, 2, 3]))
    an = load("run_p1b_analysis")
    assert an.kill_rule(0.35, 0.31, 0.3)["crop_route"] == "survives"
    assert an.kill_rule(-0.4, -0.5, 0.3)["crop_route"] == "survives"
    assert an.kill_rule(0.35, -0.5, 0.3)["crop_route"] == "killed"
    assert an.kill_rule(0.29, 0.5, 0.3)["crop_route"] == "killed"
    assert an.kill_rule(float("nan"), 0.5, 0.3)["crop_route"] == "killed"


# 8. inference guard (real paths of this machine): evaluation, R1 and P1 analysis runs, LiDAR refused;
#    stored depth runs and the subset run allowed. Separate process (no evaluation package imported).
def test_inference_guard_lists():
    code = r"""
import sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_p1b_zoom_inference as z
from metric_grounding.utils.config import load_yaml
paths = load_yaml(repo / "configs" / "paths.yaml")
g = z.build_guard(paths, z._load("e3inf", "run_e3_ddad_inference.py"), z._load("r2inf", "run_r2_kitti_inference.py"))
out = repo / paths["outputs_root"]
def blocked(p):
    try:
        g.check(p)
        return False
    except PermissionError:
        return True
root = Path(paths["e3_ddad"]["ddad_root"])
must = [out / "20261215-024406_r1_ddad_decomp_dev" / "decomp_per_frame.csv",
        out / "20261215-155950_r2_kitti_eval_dev" / "decomp_per_frame.csv",
        out / "20261215-225647_p1_sigma_direction_dev" / "summary.json",
        root / "ddad_train_val" / "000000" / "point_cloud" / "x.npz",
        Path(paths["kitti_raw_root"]) / "2011_09_26" / "2011_09_26_drive_0005_sync" / "velodyne_points" / "data" / "x.bin"]
may = [out / "20261213-044248_e3_ddad_unidepth_v2_vitl_none_dev" / "000000" / "0000.npz",
       out / "20261210-171550_clean_fm_unidepth_v2_vitl_none_dev" / "x.npy",
       out / "20261215-122525_r2_kitti_unidepth_v2_vitl_none_flip_only_dev" / "per_frame.csv",
       out / "20990101-000000_p1b_subset_prelim" / "ddad_subset.csv",
       root / "ddad_train_val" / "000000" / "rgb" / "CAMERA_01" / "x.png"]
bad = [str(p) for p in must if not blocked(p)] + [str(p) for p in may if blocked(p)]
print("BAD", bad) if bad else print("OK")
"""
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True)
    assert r.stdout.strip().endswith("OK"), r.stdout + r.stderr
