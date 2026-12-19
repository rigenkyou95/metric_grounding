"""Unit tests of the Zp second batch: method-side window signals (verify/zp_signals.py), probes (eval/zp_probe.py),
evaluation-side window labels (scripts/run_zp_eval.py) and the guard of scripts/run_zp_signals.py."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from metric_grounding.eval import zp_labels as zl
from metric_grounding.eval import zp_probe as zpp
from metric_grounding.eval.verifier_stats import auroc
from metric_grounding.verify import zp_signals as zs

REPO = Path(__file__).resolve().parents[1]


def _script(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ signals

def test_cos_divergence():
    F = np.array([[1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert zs.cos_divergence(F) == pytest.approx(0.0)
    G = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert zs.cos_divergence(G) == pytest.approx(1.0)
    H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])         # cos: 0, 1/sqrt2, 1/sqrt2
    assert zs.cos_divergence(H) == pytest.approx(1.0 - (0 + 2 / math.sqrt(2)) / 3)
    assert math.isnan(zs.cos_divergence(np.zeros((2, 3))))
    assert math.isnan(zs.cos_divergence(np.ones((1, 3))))


def test_conf_stats():
    c = np.stack([np.full((2, 2), 2.0), np.full((2, 2), 4.0)])
    c[0, 0, 0] = np.nan
    s = zs.conf_stats(c)
    assert s["mean"] == pytest.approx((2 * 3 + 4 * 4) / 7)
    assert s["min"] == pytest.approx(2.0)


def test_b_raw_and_logdepth():
    d = np.array([[np.nan, 10.0], [20.0, 5.0]])
    road = np.array([[False, False], [True, False]])
    assert zs.b_raw(d, road) == pytest.approx(float(np.median(np.log([10.0, 5.0]))))
    assert zs.log_depth_median(d) == pytest.approx(math.log(10.0))
    assert math.isnan(zs.b_raw(d, np.ones((2, 2), bool)))
    with pytest.raises(ValueError):
        zs.b_raw(d, np.ones((3, 3), bool))


def test_window_anchor():
    a = zs.window_anchor([1.5, 1.6, np.nan, 1.4, 1.5, None, 1.7, 1.5], H_cal=1.65, min_frames=4)
    assert a["n_c_valid"] == 6 and a["c_fm_w"] == pytest.approx(1.5)
    assert a["s_anchor_w"] == pytest.approx(1.1) and a["s_anchor_ref"] == pytest.approx(1.1)
    b = zs.window_anchor([np.nan, 1.5, 1.6, 1.4, np.nan, np.nan, np.nan, np.nan], 1.65, 4)
    assert math.isnan(b["c_fm_w"]) and math.isnan(b["s_anchor_ref"]) and b["n_c_valid"] == 3


def test_image_stats():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, 5:] = 255
    s = zs.image_stats(img)
    assert s["b2_sat_frac"] == pytest.approx(0.5) and s["b2_lum_mean"] == pytest.approx(127.5)
    assert s["b2_lap_var"] > 0


# ------------------------------------------------------------------------------------------------ probes

def _data(n, d, seed, shift=1.5):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.3
    X = rng.normal(size=(n, d))
    X[:, 0] += shift * y
    return X, y


def test_logistic_matches_known_solution():
    # one feature, separable-ish data with a penalty: gradient of the penalised loss is zero at the solution
    X, y = _data(300, 1, 0)
    beta = zpp.fit_logistic_l2(X, y, 1.0)
    p = zpp.predict(beta, X)
    A = np.column_stack([np.ones(300), X])
    grad = A.T @ (p - y) + np.array([0.0, 1.0]) * beta
    assert np.max(np.abs(grad)) <= 1e-8 * 300


def test_projection_and_probe_transfer():
    X, y = _data(400, 50, 1)
    Xt, yt = _data(300, 50, 2)
    groups = np.repeat([f"s{i:02d}" for i in range(20)], 20)
    folds = zpp.group_folds(groups, 5, 0)
    assert len(set(folds)) == 5
    for f in range(5):                                  # whole groups per fold
        assert len(set(groups[folds == f])) == 4
    cv = zpp.ProbeCV(X, folds, [0.1, 10.0, 1e4], k_max=128)
    assert cv.full.V.shape == (50, 50)
    m = cv.fit(y)
    assert m["lambda"] in (0.1, 10.0, 1e4) and len(m["oof_logloss"]) == 3
    assert auroc(cv.predict(m, Xt), yt) > 0.75
    # projection is fitted on the training rows only
    p = zpp.fit_projection(X[:100], 128)
    assert p.V.shape == (50, 50) and np.allclose(p.mu, X[:100].mean(axis=0))
    assert zpp.fit_projection(X[:10], 128).V.shape == (50, 9)


def test_group_folds_lodo():
    g = np.array(["a", "a", "b", "c", "c"])
    f = zpp.group_folds(g, 0, 0)
    assert list(f) == [0, 0, 1, 2, 2]
    assert list(zpp.group_folds(g, 7, 0)) == [0, 0, 1, 2, 2]


def test_block_permutation():
    g = np.array(["a"] * 3 + ["b"] * 2 + ["c"] * 4)
    y = np.arange(9)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(30):
        p = zpp.block_permutation(g, rng)
        assert sorted(p.tolist()) == list(range(9))
        yp = y[p]
        # the permuted sequence is a concatenation of whole original blocks
        blocks = {0: [0, 1, 2], 3: [3, 4], 5: [5, 6, 7, 8]}
        i = 0
        order = []
        while i < 9:
            b = blocks[int(yp[i])]
            assert yp[i:i + len(b)].tolist() == b
            order.append(int(yp[i]))
            i += len(b)
        seen.add(tuple(order))
    assert len(seen) > 1
    with pytest.raises(ValueError):
        zpp.block_permutation(np.array(["a", "b", "a"]), rng)


# ------------------------------------------------------------------------------------------------ labels

L = {"depth_min_m": 1.0, "depth_max_m": 80.0, "min_valid_pixels": 50, "min_gt_frames": 8, "scale_log_tol": 0.10,
     "struct_tol": 0.10, "struct_tol_sens": 0.15, "pose_min_trans_m": 2.0, "pose_rot_deg": 1.0,
     "pose_trans_deg": 5.0, "pose_rot_deg_sens": 2.0, "pose_trans_deg_sens": 10.0}


def _poses(rot_deg=0.0, step=-0.4):
    Tp = [zl.homogeneous(zl.rot_y(math.radians(rot_deg)), [0, 0, step * j]) for j in range(1, 8)]
    Tg = [zl.homogeneous(np.eye(3), [0, 0, step * j]) for j in range(1, 8)]
    return Tp, Tg


def test_window_label_row():
    ev = _script("run_zp_eval")
    rng = np.random.default_rng(3)
    gts = [rng.uniform(2, 70, (20, 30)).astype(np.float32) for _ in range(8)]
    preds = [g / 1.2 for g in gts]
    Tp, Tg = _poses()
    r = ev.window_label_row(preds, gts, Tp, Tg, L)
    assert r["n_gt_frames"] == 8 and r["s_star"] == pytest.approx(1.2, rel=1e-6)
    assert r["scale_fail"] == 1 and r["struct_fail"] == 0 and r["struct_absrel"] < 1e-6
    assert r["pose_fail"] == 0 and r["n_t_evaluable"] == 3            # |t| = 2.0, 2.4, 2.8 m
    assert r["pred_trans_ratio_oldest"] == pytest.approx(1.0)
    Tp2, _ = _poses(rot_deg=1.5)
    r2 = ev.window_label_row(preds, gts, Tp2, Tg, L)
    assert r2["pose_fail"] == 1 and r2["pose_fail_sens"] == 0
    gts[3] = None                                                     # one frame without GT: no depth labels
    r3 = ev.window_label_row(preds, gts, Tp, Tg, L)
    assert r3["n_gt_frames"] == 7 and math.isnan(r3["s_star"]) and r3["scale_fail"] == ""


def test_sparse_dense_roundtrip():
    ev = _script("run_zp_eval")
    d = np.array([[np.nan, 2.0], [3.0, np.nan]], np.float32)
    np.testing.assert_array_equal(ev.dense(ev.sparse(d)), d)


# ------------------------------------------------------------------------------------------------ guard

GUARD_CODE = r"""
import sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from metric_grounding.data.zp_guard import zp_guard_lists
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.gt_guard import GroundTruthGuard
paths = load_yaml(repo / "configs" / "paths.yaml")
out = repo / paths["outputs_root"]
run_dir = out / "20990101-000000_zp_signals_probe"
run_dir.mkdir()
try:
    keep = [run_dir, out / "20261213-153259_e3_ddad_road_masks_dev_prelim", out / "20261208-212106_clean_seq_inputs_dev"]
    dirs, files = zp_guard_lists(paths, out, keep)
    g = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    def blocked(p):
        try:
            g.check(p); return False
        except PermissionError:
            return True
    kr = Path(paths["kitti_raw_root"])
    dd = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val" / "000000"
    d05 = kr / "2011_09_26" / "2011_09_26_drive_0005_sync"
    must = [Path(paths["e2_0"]["kitti_depth_annotated_zip"]), d05 / "oxts" / "data" / "0000000000.txt",
            d05 / "velodyne_points" / "data" / "0000000000.bin", dd / "point_cloud" / "LIDAR" / "x.npz",
            next(dd.glob("scene_*.json")), Path(paths["zp"]["kitti_imu_to_velo_extra"]["2011_09_26"]),
            out / "20261213-004722_ddad_gt_prelim" / "000000" / "0000.npz",
            out / "20261213-004712_ddad_frames_prelim" / "frames.csv"]
    may = [out / "20261213-153259_e3_ddad_road_masks_dev_prelim" / "000000" / "0000.npz",
           out / "20261208-212106_clean_seq_inputs_dev" / "2011_09_26_drive_0005_sync" / "masks" / "0000000000.npz",
           dd / "rgb" / "CAMERA_01" / "x.png", d05 / "image_02" / "data" / "0000000000.png", run_dir / "x.csv"]
    bad = [str(p) for p in must if not blocked(p)] + ["allowed? " + str(p) for p in may if blocked(p)]
    print("BAD", bad) if bad else print("OK")
finally:
    run_dir.rmdir()
"""


def test_signals_guard_lists():
    r = subprocess.run([sys.executable, "-c", GUARD_CODE, str(REPO)], capture_output=True, text=True)
    assert r.stdout.strip().endswith("OK"), r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ analysis

def _synthetic_dataset(seed, n_groups, per_group, d=40, ddad=False):
    rng = np.random.default_rng(seed)
    n = n_groups * per_group
    g = np.repeat([f"g{i:02d}" for i in range(n_groups)], per_group).astype(object)
    struct = (rng.random(n) < 0.3).astype(float)
    pose = (rng.random(n) < 0.4).astype(float)
    scale = (rng.random(n) < 0.5).astype(float)
    feat = {k: rng.normal(size=(n, d)) for k in ("main", "enc", "mv_7", "mv_11", "scale_token")}
    feat["main"][:, 0] += 6.0 * struct           # dominant direction: survives the PCA
    s_star = np.exp(rng.normal(0, 0.1, n))
    c_l = np.full(n, 1.5)
    T = {"group": g, "t": [str(i) for i in range(n)], "feat": feat,
         "struct_fail": struct, "pose_fail": pose, "scale_fail": scale, "struct_fail_sens": struct,
         "pose_fail_sens": pose, "n_t_evaluable": rng.integers(0, 4, n).astype(float),
         "s_star": s_star, "log_s_star": np.log(s_star), "c_lidar_w": c_l, "H_cal": np.full(n, 1.6),
         "c_fm_w": c_l / s_star * np.exp(rng.normal(0, 0.01, n)), "conf_mean": rng.normal(2, 0.1, n),
         "conf_min": rng.normal(2, 0.1, n), "mvconf_mean": rng.random(n), "mvconf_min": rng.random(n),
         "b_raw": rng.normal(3, 0.2, n), "logdepth_ref": rng.normal(3, 0.2, n), "log_msf": rng.normal(2, 0.1, n),
         "m_cos": 0.1 * struct + rng.normal(0, 0.05, n), "e_cos": rng.normal(0, 0.05, n),
         "cos_mv_7": rng.normal(0, 0.05, n), "cos_mv_11": rng.normal(0, 0.05, n),
         "b2": rng.normal(size=(n, 3))}
    T["c_fm_ref"] = T["c_fm_w"]
    T["s_anchor_w"] = T["H_cal"] / T["c_fm_w"]
    T["s_anchor_ref"] = T["s_anchor_w"]
    if ddad:
        T["is50"] = np.array([int(x[1:]) % 3 == 0 for x in g])
    return T


def test_analysis_on_synthetic_data():
    an = _script("run_zp_analysis")
    A = {"bootstrap": {"resamples": 50, "seed": 1}, "permutation": {"n": 5, "seed": 1},
         "probe": {"pca_dim": 16, "lambdas": [1.0, 100.0], "folds": {"ddad": 5, "kitti": 0}, "fold_seed": 1},
         "zp_a": {"rate_min": 0.1, "rate_max": 0.9}, "zp_b": {"p90_max": 0.05, "geom_bias_max": 0.015},
         "zp_c": {"labels": ["struct_fail", "pose_fail"], "auroc_min": 0.70, "within_min": 0.60,
                  "within_min_groups": 3, "within_min_positives": 20, "margin": 0.05}}
    D = {"ddad": _synthetic_dataset(0, 12, 20, ddad=True), "kitti": _synthetic_dataset(1, 4, 40)}
    ra = an.zpa(D, A)
    assert {r["label"] for r in ra} >= {"struct_fail", "pose_fail", "scale_fail", "e_t_evaluable_window_frac"}
    rb, vb = an.zpb(D, A)
    w = [r for r in rb if r["anchor"] == "window"]
    assert all(r["a_pass"] == 1 and r["b_pass"] == 1 for r in w) and vb["pass"]
    log = __import__("logging").getLogger("t")
    auc, checks, null, vc = an.zpc(D, A, log)
    assert len(null) == 2 * 2 * 5
    s = {(c["label"], c["monitor"], c["direction"]): c for c in checks}
    assert s[("struct_fail", "M_probe", "ddad->kitti")]["auroc"] > 0.8        # planted signal transfers
    assert s[("pose_fail", "M_probe", "ddad->kitti")]["auroc"] < 0.7          # no signal for pose
    assert "struct_fail:M_probe" in vc["passing"] or "struct_fail:M_cos" in vc["passing"]
    assert not any(p.startswith("pose_fail") for p in vc["passing"])
    z = an.zc3(D, A)
    assert {r["monitor"] for r in z} >= {"probe_main", "probe_scale_token", "abs_log_msf_dev"}


# ------------------------------------------------------------------------------------------------ review fixes

def test_logistic_near_separable_small_lambda():
    rng = np.random.default_rng(5)
    n, d = 200, 300
    y = rng.random(n) < 0.3
    X = rng.normal(size=(n, d)) * rng.uniform(0.1, 30.0, d)       # unwhitened scales
    X[:, 0] += 25.0 * y                                             # (near) separable
    Z = zpp.fit_projection(X, 128)(X)
    beta = zpp.fit_logistic_l2(Z, y, 0.01)
    p = zpp.predict(beta, Z)
    A = np.column_stack([np.ones(n), Z])
    grad = A.T @ (p - y) + np.r_[0.0, np.full(Z.shape[1], 0.01)] * beta
    assert np.all(np.isfinite(beta)) and np.max(np.abs(grad)) <= 1e-8 * n
    # the whole CV path on these data, including a perfectly separable label (is50-like), does not raise
    groups = np.repeat([f"s{i:02d}" for i in range(10)], 20)
    cv = zpp.ProbeCV(X, zpp.group_folds(groups, 5, 0), [0.01, 1.0], 128)
    sep = np.array([int(g[1:]) % 2 == 0 for g in groups])
    for lab in (y, sep):
        m = cv.fit(lab)
        assert np.all(np.isfinite(m["beta"])) and not m["constant"]
    with pytest.raises(ValueError):
        zpp.fit_logistic_l2(Z, np.zeros(n, bool), 1.0)


def test_probe_fit_single_class_is_constant():
    X, _ = _data(60, 5, 7)
    cv = zpp.ProbeCV(X, zpp.group_folds(np.repeat(list("abcdef"), 10), 0, 0), [1.0], 128)
    m = cv.fit(np.ones(60, bool))
    assert m["constant"] and math.isnan(m["lambda"])
    assert np.allclose(cv.predict(m, X), 1 - 1e-6)


def test_auroc_block_within_positives_counts_pair_groups_only():
    an = _script("run_zp_analysis")
    A = {"bootstrap": {"resamples": 20, "seed": 0}}
    score = np.array([0.9, 0.1, 0.8, 0.7, 0.6, 0.2, 0.5])
    y = np.array([1, 0, 1, 1, 1, 0, 1], bool)
    g = np.array(["a", "a", "b", "b", "c", "c", "d"], dtype=object)   # b, d: positives only
    b = an.auroc_block(score, y, g, A)
    assert b["positives"] == 5 and b["within_positives"] == 2 and b["within_groups"] == 2


def test_json_safe():
    an = _script("run_zp_analysis")
    s = an.json_safe({"a": float("nan"), "b": [np.float64(1.5), np.inf, np.int64(3)], "c": np.bool_(True),
                      "d": {"e": -np.inf}})
    assert s == {"a": None, "b": [1.5, None, 3], "c": True, "d": {"e": None}}
    import json
    json.dumps(s, allow_nan=False)


def _tiny_signals_job(tmp_path):
    """A synthetic KITTI-like job on disk: 14 frames, 4 windows of 8 views, road plane depth at c = 1.5 m."""
    import cv2
    from metric_grounding.geometry import zp_crop as zc
    group = "2011_09_26_drive_0001_sync"
    W, H, ow, oh = 160, 64, 80, 24
    g = zc.crop_geometry(W, H, ow, oh)
    intr = {"fx": 80.0, "fy": 80.0, "cx": 80.0, "cy": 24.0}
    ki = zc.crop_intrinsics(intr, g)
    rng = np.random.default_rng(11)
    frames = [f"{i:010d}" for i in range(14)]
    masks, imgs, inf = tmp_path / "seq", tmp_path / "img", tmp_path / "infer"
    (masks / group / "masks").mkdir(parents=True)
    imgs.mkdir()
    (inf / "windows" / group).mkdir(parents=True)
    road = np.zeros((H, W), np.uint8)
    road[34:, 20:140] = 1
    images = {}
    for fr in frames:
        np.savez(masks / group / "masks" / f"{fr}.npz", road=road)
        images[fr] = str(imgs / f"{fr}.png")
        cv2.imwrite(images[fr], rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    v = np.arange(oh)[:, None] + 0.0
    windows = []
    for k, t in enumerate((7, 9, 11, 13)):
        fl = [frames[t - j] for j in range(8)]
        dz = np.where(v > ki["cy"] + 1, 1.5 * ki["fy"] / np.maximum(v - ki["cy"], 1e-3), 60.0)
        depth = np.broadcast_to(dz, (8, oh, ow)).astype(np.float32) * rng.uniform(0.97, 1.03, (8, 1, 1)).astype(np.float32)
        np.savez(inf / "windows" / group / f"{frames[t]}.npz", frames=np.array(fl), depth_z=depth.astype(np.float16),
                 conf=rng.uniform(1, 5, (8, oh, ow)).astype(np.float16),
                 mv_conf=rng.uniform(0, 1, (8, oh, ow)).astype(np.float16), scale=np.float32(8.0),
                 **{f: rng.normal(size=(8, 16)).astype(np.float16) for f in
                    ("f_mv_final", "f_encoder", "f_mv_7", "f_mv_11")})
        windows.append({"t": frames[t], "frames": fl, "time_index": k, "orig_w": W, "orig_h": H, "rw": g.rw,
                        "rh": g.rh, "ox": g.ox, "oy": g.oy, "out_w": ow, "out_h": oh})
    S = {"f1": {"min_road_pixels": 200, "lmeds_samples": 200, "lmeds_seed": 0, "stride": {"kitti": 1}},
         "anchor_min_frames": 4}
    return {"dataset": "kitti", "group": group, "windows": windows, "signals": S, "infer_run": str(inf),
            "masks": str(masks), "intr": {fr: intr for fr in frames}, "H_cal": {fr: 1.65 for fr in frames},
            "images": images}


def test_signals_chunking_is_bitwise_equivalent(tmp_path):
    sg = _script("run_zp_signals")
    job = _tiny_signals_job(tmp_path)
    _, v0, w0, h0, _, _ = sg.work(job)
    assert sum(math.isfinite(r["c_fm_w"]) for r in w0) == 4 and abs(w0[0]["c_fm_w"] - 1.5) < 0.1
    for chunk in (1, 3):
        parts = sg.split_jobs([job], chunk)
        assert [len(p["windows"]) for p in parts] == ([1, 1, 1, 1] if chunk == 1 else [3, 1])
        v1, w1 = [], []
        for p in parts:
            _, vr, wr, _, _, _ = sg.work(p)
            v1 += vr
            w1 += wr
        assert repr(w1) == repr(w0) and repr(v1) == repr(v0)
    assert sg.split_jobs([job], 0) == [job]
