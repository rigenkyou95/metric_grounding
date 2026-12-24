"""Residual side of M0 (plan docs/m/m0_plan.md v2): method functions, rows, gates, GT guard and a full run of the three
entry points on SYNTHETIC scenes. No real frame is read here."""

import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "tests")]

import m0_guard_worker as gw  # noqa: E402
import run_m0_eval as re_  # noqa: E402
import run_m0_probe as rb  # noqa: E402
import run_m0_profiles as rp  # noqa: E402
from metric_grounding.data.alpha0_guard import alpha0_guard_lists  # noqa: E402
from metric_grounding.eval import m0_fit as mf  # noqa: E402
from metric_grounding.eval import m0_labels as ml  # noqa: E402
from metric_grounding.eval import m0_rows as mr  # noqa: E402
from metric_grounding.eval import polar_eval as pe  # noqa: E402
from metric_grounding.geometry import polar_profile as pp  # noqa: E402
from metric_grounding.utils import pinned_runs as pr  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.verify import m0_method as mm  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

SEC, INF, NAN = pp.Sector(), float("inf"), float("nan")
K = {"fx": 450.0, "fy": 450.0, "cx": 195.5, "cy": 40.0}
SHAPE, H = (112, 392), 1.65
CFG = load_yaml(REPO / rp.CONFIG)


# ---------------------------------------------------------------------------- small functions

def test_sample_frames_is_the_label_side_rule():
    assert all(mm.sample_frames(n, c) == ml.pick_frames(n, c) for n in (1, 19, 20, 21, 77, 100, 101, 4544) for c in (3, 20, 100))


def test_npz_member_maps_the_stored_array(tmp_path):
    a, b = np.arange(24, dtype=np.float16).reshape(2, 3, 4), np.arange(5)
    np.savez(tmp_path / "x.npz", depth_z=a, other=b)
    m = mm.npz_member(tmp_path / "x.npz", "depth_z")
    assert isinstance(m, np.memmap) and m.dtype == np.float16 and np.array_equal(m, a)
    assert np.array_equal(mm.npz_member(tmp_path / "x.npz", "other"), b)
    np.savez_compressed(tmp_path / "y.npz", depth_z=a)
    with pytest.raises(ValueError):
        mm.npz_member(tmp_path / "y.npz", "depth_z")


def scene_depth(boxes, wall=60.0):
    """Flat road plus upright boxes (range, first bin, last bin), 1.5 m high at constant range."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    x, y = (u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"]
    d = np.where(y > H / wall, H / np.maximum(y, 1e-9), wall)
    b = pp.bin_index(np.degrees(np.arctan(x)), SEC)
    for r, b0, b1 in boxes:
        z = r / np.hypot(x, 1.0)
        m = (b >= b0) & (b <= b1) & (y * z <= H) & (y * z >= H - 1.5)
        d = np.where(m, np.minimum(d, z), d)
    return d


def plane_info(scale=1.0, valid=True):
    return {"n": np.array([0.0, 1.0, 0.0]), "c": H / scale if valid else H, "h_cal": H, "valid": valid}


def test_frame_bins_rows_confidence_and_gradient():
    d = scene_depth([(12.0, 10, 14)]) / 1.2
    conf = np.full(SHAPE, 2.0, np.float16)
    conf[:, :150] = np.inf                                                    # fp16 overflow in the cache
    f = mm.frame_bins(d, conf, K, plane_info(1.2), SEC, pp.Sector(h_min_m=0.3), pp.PixelSupport())
    hit = np.arange(10, 15)
    assert f["h_ratio"] == pytest.approx(1.2) and f["f1_valid"] == 1
    assert np.allclose(f["r_road"][hit], 12.0, atol=0.01) and np.allclose(f["r_raw"][hit], 10.0, atol=0.01)
    assert np.allclose(f["r_road_h03"][hit], 12.0, atol=0.01) and np.isinf(np.delete(f["r_road"], hit)).all()
    assert np.isfinite(f["conf"]).all() and f["conf"][43] == 2.0 and f["conf"][0] == mm.CONF_MAX
    assert (f["grad"][hit] < np.median(np.delete(f["grad"], hit))).all()      # a wall is flat, the road is not
    g = mm.frame_bins(d, conf, K, plane_info(valid=False), SEC, SEC, pp.PixelSupport())
    assert g["h_ratio"] == 1.0 and g["f1_valid"] == 0 and np.allclose(g["r_road"][hit], g["r_raw"][hit])
    P = {k: np.stack([f[k], f[k]]) for k in ("r_road", "conf", "grad", "h_ratio", "f1_valid")}
    G = mm.geo_features(P, SEC)
    assert G.shape == (2, 44, len(mm.GEO_FEATURES)) and G[0, 9, 2] == pytest.approx(math.log(12.0), abs=1e-3)
    assert G[0, 9, 3:6].tolist() == [1, 1, 0] and G[0, 0, 1] == G[0, 0, 0] and G[0, 0, 8] == pytest.approx(math.log(1.2))


def test_cluster_ratio_reads_the_scaled_depth_along_the_ray():
    d = scene_depth([(12.0, 10, 14)]) / 1.2
    t = np.radians(SEC.centres_deg[[12, 12, 30]])
    X = np.stack([9.6 * np.sin(t), np.full(3, 0.6), 9.6 * np.cos(t)], 1)       # LiDAR at 9.6 m, FM box at 12 m
    q = re_.cluster_ratio(d, K, 1.2, np.array([12, 12, 40]), np.vstack([X[:2], [50.0, 0.0, 1.0]]), 44)
    assert q[12] == pytest.approx(math.log(1.25), abs=1e-3) and np.isnan(np.delete(q, 12)).all()


def test_v2_regression_is_exact_and_sees_the_last_bit(tmp_path, monkeypatch):
    from metric_grounding.eval import m0_sources as ms
    from metric_grounding.geometry.zp_crop import CropGeometry
    B, n = load_yaml(REPO / CFG["base_config"]), np.array([0.0, 1.0, 0.0])
    d = scene_depth([(12.0, 10, 34)]).astype(np.float32)
    geo = CropGeometry(SHAPE[1], SHAPE[0], SHAPE[1], SHAPE[0], 0, 0, SHAPE[1], SHAPE[0])
    (tmp_path / "maps").mkdir()
    np.savez(tmp_path / "maps" / "g.npz", depth_z=d[None], conf=d[None], intr_in=np.array([list(K.values())]),
             frame=np.array(["7"]), geo=np.array([geo.w, geo.h, geo.rw, geo.rh, geo.ox, geo.oy, geo.out_w, geo.out_h]))
    X, v, u = xc.backproject(d, K)
    cor = xc.Corridor(half_width_m=float(B["geometry"]["half_width_m"]), **B["geometry"]["corridor"])
    want = xc.near_from_points(X, v, u, H - X[:, 1], cor, xc.Support(**B["geometry"]["support"]), d.size)["d_hat"]

    class Source:
        hashes = {"f": "h"}

        def __init__(self, *a):
            pass

        def sweep_index(self, fr):
            return 0

        def sweep(self, fr, j):
            g = np.mgrid[-0.8:0.81:0.2, 0.2:1.41:0.2].reshape(2, -1).T
            return np.column_stack([g[:, 0], g[:, 1], np.full(len(g), 15.0)])

    monkeypatch.setattr(ms, "SceneSource", Source)
    old = {"plane_nx": "0.0", "plane_ny": "1.0", "plane_nz": "0.0", "plane_c": repr(H), "h_cal": repr(H * 1.1),
           "f1_valid": "1", "d_hat_road": repr(want * (H * 1.1 / H)), "d_star_w10": "15.0"}
    fr = {"frame": "7", "group": "g", "K": K, "fallback": (n, H)}
    job = {"v2": {"frames": [fr], "stored": {"7": old}}, "base": B, "cache": str(tmp_path), "group": "g", "rig": "kitti",
           "paths": {}, "cfg": CFG}
    out, hashes = re_.regression_1d(job)
    assert out[0]["exact"] == 1 and out[0]["d_star"] == 15.0 and out[0]["d_hat_road"] > 12 and hashes == {"f": "h"}
    for k, bad in (("d_hat_road", repr(np.nextafter(float(old["d_hat_road"]), 99))), ("d_star_w10", "nan")):
        job["v2"]["stored"]["7"] = old | {k: bad}
        assert re_.regression_1d(job)[0][0]["exact"] == 0
    assert re_.same(NAN, NAN) and not re_.same(NAN, 1.0)


def test_frame_scale_and_segment_width():
    a = np.array([[12.0, 24.0, INF, 5.0], [INF, INF, 3.0, 4.0]])
    b = np.array([[10.0, 20.0, 9.0, NAN], [4.0, 5.0, NAN, NAN]])
    assert mr.frame_scale(a, b) == pytest.approx([1 / 1.2, 1.0])
    st = np.array([1, 1, 0, 1, 2, 1])
    assert mr.segment_width(np.array([5.0, 5.5, NAN, 7.0, 7.0, 9.0]), st).tolist() == [2, 2, 0, 1, 0, 1]


def test_relative_reduction():
    r = mr.relative_reduction(np.array([0.2, 0.4, NAN]), np.array([0.1, 0.2, 0.3]), 500, 0)
    assert r == pytest.approx([0.5, 0.5, 0.5])
    assert all(math.isnan(x) for x in mr.relative_reduction(np.zeros(3), np.zeros(3), 10, 0))


def test_cap_per_bin():
    row = np.repeat(np.arange(50), np.arange(50) % 9)
    i = mf.cap_per_bin(row, 4, 1)
    assert np.array_equal(np.bincount(row[i], minlength=50), np.minimum(np.arange(50) % 9, 4))
    assert np.array_equal(i, mf.cap_per_bin(row, 4, 1)) and not np.array_equal(i, mf.cap_per_bin(row, 4, 2))


# ---------------------------------------------------------------------------- rows

def toy_scene(name="s", F=30, seed=0, front=0.0):
    rng = np.random.default_rng(seed)
    st = rng.choice([ml.NONE, ml.CLEAN, ml.SUSPECT], (F, 44), p=[0.3, 0.65, 0.05]).astype(np.int8)
    r = np.where(st == ml.NONE, NAN, rng.uniform(3, 40, (F, 44)))
    L = {"frame": np.array([f"{i:04d}" for i in range(F)]), "status": st, "r_first": r, "front": np.full((F, 44), front),
         "r_next": np.where(st == ml.SUSPECT, np.where(rng.random((F, 44)) < 0.5, r + 3, NAN), r),
         "r_obs": np.full((F, 44), 40.0)}
    L |= {k + "_h03": v for k, v in L.items() if k not in ("frame", "front")}
    rows = [{"frame": f, "status": "ok", "plane_source": "lidar", "scoreable": "1", "kappa": "0.0", "path_valid": "1",
             "path_suspect": "0", "s_path": "20.0" if i % 2 else "nan", "overtop_hit": "1", "overtop_cells": "4",
             **{f"s_fan_{k:+.2f}": "15.0" for k in CFG["path"]["fan_kappa"]}} for i, f in enumerate(L["frame"])]
    P = {"frame": L["frame"], "r_road": np.where(rng.random((F, 44)) < 0.1, INF, np.nan_to_num(r, nan=30.0)
                                                 * rng.lognormal(0, 0.2, (F, 44))), "conf": rng.uniform(1, 9, (F, 44))}
    return L, rows, P


def test_build_scene_variants_and_pool_rule():
    L, rows, P = toy_scene()
    S = {v: mr.build_scene("s", L, rows, P, CFG["pool"], v) for v in mr.VARIANTS}
    sus = L["status"] == ml.SUSPECT
    assert (S["primary"].st == L["status"]).all() and np.isnan(S["primary"].r[sus]).all() and not S["primary"].scored[sus].any()
    assert (S["suspect_true"].st[sus] == ml.CLEAN).all() and np.array_equal(S["suspect_true"].r[sus], L["r_first"][sus])
    got, nx = S["suspect_next"], L["r_next"]
    assert np.array_equal(got.st[sus] == ml.CLEAN, np.isfinite(nx[sus])) and (got.st[sus] != ml.SUSPECT).all()
    assert np.allclose(S["primary"].w.sum(1), 1)
    assert mr.build_scene("s", *[{k: v[:19] for k, v in L.items()}, rows[:19], {k: v[:19] for k, v in P.items()}], CFG["pool"]) is None
    with pytest.raises(ValueError):
        mr.build_scene("s", L, rows, P | {"frame": P["frame"][::-1]}, CFG["pool"])
    with pytest.raises(ValueError):
        mr.build_scene("s", L, [r | {"scoreable": "0"} for r in rows], P, CFG["pool"])


def test_rows_reject_the_fixed_share_and_match_the_frame_functions():
    S = [mr.build_scene(f"s{i}", *toy_scene(seed=i), CFG["pool"]) for i in range(4)]
    road = mr.make_row(S, [s.P["r_road"] for s in S], SEC)
    rej = mr.with_reject(S, road, [1 / s.P["conf"] for s in S], 0.10)
    n = sum(int(s.scored.sum()) for s in S)
    assert sum(int(x.sum()) for x in rej.reject) == n // 10 and not any((x & ~s.scored).any() for x, s in zip(rej.reject, S))
    lam = pe.pool_lambda(rej.bins(S, SEC), 0.1)
    s, u, d, j = S[1], rej.und[1], rej.dil[1], rej.reject[1]
    M = mr.scene_metrics(s, u, d, j, lam, SEC, CFG["method_path"], CFG["path"]["fan_kappa"])
    assert M["loss"] == pytest.approx(rej.bins(S, SEC)[1].loss(lam)) and M["u_area"] == pytest.approx(mr.scene_u(s, d, j, lam, SEC))
    want, fan = [], {k: [] for k in CFG["path"]["fan_kappa"]}
    for f in range(len(u)):
        bound = pp.safe_range(u[f], lam, SEC, j[f])
        if f % 2:
            want.append(pp.cleared_on_path(bound, 0.0, SEC) > 20.0)
        for k in fan:
            fan[k].append(pp.cleared_on_path(bound, k, SEC) > 15.0)
    assert M["l_path"] == pytest.approx(np.mean(want)) and M["l_fan"] == pytest.approx(np.mean([np.mean(v) for v in fan.values()]))
    full = mr.scene_metrics(s, u, d, np.ones(d.shape, bool), 0.0, SEC, CFG["method_path"], CFG["path"]["fan_kappa"])
    assert full["u_area"] == 0 and full["loss"] == 0 and full["l_path"] == 0 and full["undecided_unsure"] == pytest.approx(1)


def test_fan_arcs_weigh_the_same_however_often_they_meet_an_obstacle():
    """The straight arc meets an obstacle in 2 frames and passes it in both; the +0.04 arc meets one in 30 frames and
    stops in time; the other arcs meet none."""
    L, rows, P = toy_scene()
    for i, r in enumerate(rows):
        r |= {f"s_fan_{k:+.2f}": "nan" for k in CFG["path"]["fan_kappa"]}
        r |= {"s_fan_+0.04": "39.9"} | ({"s_fan_+0.00": "10.0"} if i < 2 else {})
    s = mr.build_scene("s", L, rows, P, CFG["pool"])
    r = np.full((len(s.idx), 44), 30.0)
    f = lambda x: mr.scene_metrics(x, r, r, None, 0.0, SEC, CFG["method_path"], CFG["path"]["fan_kappa"])["l_fan"]  # noqa: E731
    assert f(s) == pytest.approx(0.5)                                          # pooled over frames it would be 2 / 32
    s.lab["s_fan_+0.04"][:] = NAN
    assert f(s) == pytest.approx(1.0)
    s.lab["s_fan_+0.00"][:] = NAN
    assert math.isnan(f(s))


def curves(S, row, grid):
    return (np.stack([pe.loss_curve(b, grid) for b in row.bins(S, SEC)]),
            np.stack([pe.usable_curve(d, j, s.r, s.st, s.ro, SEC, grid) for s, d, j in zip(S, row.dil, row.reject)]))


def test_cached_curves_equal_the_direct_loss_and_area():
    S = [mr.build_scene(f"s{i}", *toy_scene(seed=i), CFG["pool"]) for i in range(3)]
    road = mr.make_row(S, [s.P["r_road"] for s in S], SEC)
    rej = mr.with_reject(S, road, [1 / s.P["conf"] for s in S], 0.10)
    exact = pe.pool_lambda(road.bins(S, SEC), 0.1)
    grid = pe.lambda_grid(SEC, 0.002, [exact])
    assert grid[0] == 0 and exact in grid and grid[-1] >= math.log(40 / 3) and np.diff(grid).max() < 0.002 + 1e-12
    for row in (road, rej):
        L, U = curves(S, row, grid)
        assert (L[:, -1] == 0).all() and (np.diff(L, axis=1) <= 1e-12).all()
        for g in [0, 1, 2, int(np.searchsorted(grid, exact)), 200, 700, len(grid) - 1]:
            for i, b in enumerate(row.bins(S, SEC)):
                assert L[i, g] == pytest.approx(b.loss(grid[g]), abs=1e-12)
                assert U[i, g] == pytest.approx(mr.scene_u(S[i], row.dil[i], row.reject[i], grid[g], SEC), abs=1e-10)


def test_resamples_are_recalibrated_as_a_direct_computation():
    S = [mr.build_scene(f"s{i}", *toy_scene(seed=i), CFG["pool"]) for i in range(12)]
    road = mr.make_row(S, [s.P["r_road"] for s in S], SEC)
    B, grid, c = road.bins(S, SEC), pe.lambda_grid(SEC, 0.002), pe.scene_resamples(12, 25, 3)
    i = np.random.default_rng(3).integers(0, 12, (25, 12))
    assert (c.sum(1) == 12).all()
    lam, u = pe.recalibrated(c, *curves(S, road, grid), grid, 0.1, block=7)
    for n in range(25):                                                        # exact lambda of the drawn scenes
        x = pe.pool_lambda([B[j] for j in i[n]], 0.1)
        assert x - 1e-12 <= lam[n] < x + 0.002 + 1e-12
        assert u[n] == pytest.approx(np.mean([mr.scene_u(S[j], road.dil[j], None, lam[n], SEC) for j in i[n]]), abs=1e-10)
    assert len(np.unique(lam)) > 5


def test_recalibrated_interval_contains_the_threshold_noise_that_a_fixed_lambda_misses():
    """At fixed lambdas the gain is almost the same in every scene, so its interval is narrow. But only 4 of 30 scenes
    carry a violation (loss 4 / 30 > alpha = 0.1), so lambda of the base row depends on which scenes are drawn."""
    F, S, und = 20, [], []
    for i in range(30):
        st = np.zeros((F, 44), np.int8)
        st[:, 20:24] = ml.CLEAN
        r = np.where(st == ml.CLEAN, 10.0, NAN)
        S.append(mr.Scene(f"s{i:02d}", np.arange(F), r, st, np.full((F, 44), 40.0),
                          np.stack([pe.frame_weights(a, b) for a, b in zip(r, st)]), np.zeros((F, 44)), {}, {}))
        und.append(np.where(st == ml.CLEAN, 13.0 if i < 4 else 10.0, INF))
    viol = mr.make_row(S, und, SEC)
    good = mr.make_row(S, [np.where(s.st == ml.CLEAN, 10.0, INF) for s in S], SEC)
    rows = {"road": viol, "good": good, "same": viol}
    lam = {k: pe.pool_lambda(r.bins(S, SEC), 0.1) for k, r in rows.items()}
    U = {k: np.array([mr.scene_u(s, d, None, lam[k], SEC) for s, d in zip(S, r.dil)]) for k, r in rows.items()}
    g = mr.gain_intervals(S, rows, lam, U, "road", SEC, 0.1, 0.002, 2000, 0)
    assert lam["road"] == pytest.approx(math.log(1.3)) and lam["good"] == 0
    x = g["good"]
    assert x["gain_u"] == pytest.approx((U["good"] - U["road"]).mean()) and x["gain_u"] > 0.3
    assert x["gain_u_fixed_hi"] - x["gain_u_fixed_lo"] < 0.02                  # looks certain
    assert x["gain_u_lo"] < 0.01 and x["gain_u_hi"] > 0.3                      # often <= 3 bad scenes are drawn: no gain
    assert g["road"]["lambda_lo"] == 0 and g["road"]["lambda_hi"] == pytest.approx(math.log(1.3), abs=0.002)
    assert all(g["same"][k] == 0 for k in ("gain_u", "gain_u_lo", "gain_u_hi", "gain_u_fixed_lo", "gain_u_fixed_hi"))


def test_oracle_abstention_uses_the_margin_and_helps():
    S = [mr.build_scene(f"s{i}", *toy_scene(seed=i), CFG["pool"]) for i in range(4)]
    R = re_.build_rows(S, CFG, SEC)
    lam, U = re_.usability(S, R, CFG, SEC)
    assert lam["oracle_abstain_10"] < lam["road"] and U["oracle_abstain_10"].mean() > U["road"].mean()


def test_crc_row_matches_a_direct_loop():
    S = [mr.build_scene(f"s{i}", *toy_scene(seed=i), CFG["pool"]) for i in range(24)]
    road = mr.make_row(S, [s.P["r_road"] for s in S], SEC)
    sp = mr.crc_splits(24, 20, 3, 7)
    assert all(len(set(x)) == 20 for x in sp) and all(np.array_equal(a, b) for a, b in zip(sp, mr.crc_splits(24, 20, 3, 7)))
    C, B = mr.crc_row(S, road, sp, 0.1, SEC), road.bins(S, SEC)
    lam = pe.crc_lambda([B[i] for i in sp[0]], 0.1)
    te = [i for i in range(24) if i not in set(sp[0])]
    assert C["lam"][0] == lam and C["loss"][0] == pytest.approx(np.mean([B[i].loss(lam) for i in te]))
    assert C["u_area"][0] == pytest.approx(np.mean([mr.scene_u(S[i], road.dil[i], None, lam, SEC) for i in te]))
    bad = mr.crc_row(S, road, [np.arange(5)], 0.1, SEC)                        # k too small for alpha
    assert math.isnan(bad["lam"][0]) and bad["u_area"][0] == 0 and bad["loss"][0] == 0


def test_attribution_treats_nan_front_as_not_occluded_and_counts_it():
    L, rows, P = toy_scene()
    L["front"][:10], L["front"][10:20] = NAN, 0.5
    s = mr.build_scene("s", L, rows, P, CFG["pool"])
    row, far = mr.make_row([s], [np.full((30, 44), INF)], SEC), mr.make_row([s], [np.full((30, 44), INF)], SEC)
    rec = mr.attribution([s], row, far, far, [np.full((30, 44), math.log(1.3))], 0.05, SEC, 0.05)
    c = {k: {r["class"] for r in rec if lo <= r["frame"] < lo + 10} for k, lo in (("nan", 0), ("front", 10), ("clear", 20))}
    assert c == {"nan": {"radial"}, "front": {"occlusion"}, "clear": {"radial"}}
    n = mr.front_counts([s], rec)
    assert n["front_undefined_clean"] == int((s.st[:10] == ml.CLEAN).sum()) > 0
    assert n["front_undefined_violating"] == sum(r["frame"] < 10 for r in rec) > 0 and n["violating_bins"] == len(rec)
    sh = mr.class_shares(rec)
    assert sum(sh[k] for k in mr.CLASSES) == pytest.approx(1)
    assert sum(r["weight"] for r in rec) == pytest.approx(row.bins([s], SEC)[0].loss(0.05))


# ---------------------------------------------------------------------------- gates

def good():
    d = {"pool": 35, "v2_ok": True, "gain_oracle": [0.12, 0.1, 0.14], "gain_T": [0.05, 0.02, 0.08], "T_vs_iic": 0.03,
         "T_vs_G": 0.02, "crc_gain_T": 0.03, "d_path": 0.0, "d_fan": 0.01, "visible_share": 0.7, "geo_error": 0.15,
         "cell_reduction_T": [0.3, 0.2, 0.4], "cell_reduction_T_accurate": [0.1, 0.05, 0.2]}
    return {r: d | {"drop": {k: d[k] for k in ("gain_oracle", "gain_T")}} for r in ("kitti", "ddad", "av2")}


def test_gates_pass_and_each_condition_can_stop():
    G = CFG["gates"]
    assert mr.gates(good(), G)["decision"] == "pass"

    def one(rigs, **kw):
        S = good()
        for r in rigs:
            S[r] = S[r] | kw
        return mr.gates(S, G)

    third = one(["ddad"], gain_oracle=[0.03, 0, 0], gain_T=[-0.01, -0.02, 0], visible_share=0.1, geo_error=0.0, T_vs_G=0.0)
    assert third["decision"] == "pass"                                         # two rigs suffice, third above its floor
    two = ["ddad", "av2"]
    for gate, rigs, kw in (("G1", ["ddad"], {"gain_oracle": [0.029, 0, 0]}), ("G1", two, {"gain_oracle": [0.09, 0, 0]}),
                           ("G2", two, {"visible_share": 0.49}), ("G3", two, {"geo_error": 0.09}),
                           ("G3", two, {"cell_reduction_T": [0.19, 0.1, 0.3]}), ("G4", two, {"gain_T": [0.05, 0.0, 0.1]}),
                           ("G4", ["ddad"], {"gain_T": [-0.011, -0.1, 0]}), ("G4", two, {"gain_oracle": [0.2, 0, 0]}),
                           ("G5", ["av2"], {"T_vs_G": 0.009}), ("G5", ["av2"], {"T_vs_iic": 0.019}),
                           ("G5", ["av2"], {"crc_gain_T": 0.0}), ("G5", ["av2"], {"d_fan": 0.021})):
        x = one(rigs, **kw)
        assert x[gate] is False and x["decision"] == "stop", (gate, kw)
    assert one(["av2"], pool=29)["decision"] == one(["av2"], v2_ok=False)["decision"] == "no_conclusion"
    flip = one(two, drop={"gain_oracle": [0.05, 0, 0], "gain_T": [0.05, 0.02, 0.08]})
    assert flip["G1"] and flip["flipped_by_suspicious_scenes"] and flip["decision"] == "stop"
    deg = one(["kitti"], cell_reduction_T_accurate=[NAN, NAN, NAN])
    assert deg["two_unknowns_degenerate"] == {"kitti": True, "ddad": False, "av2": False} and deg["decision"] == "pass"


# ---------------------------------------------------------------------------- GT guard

def test_guard_blocks_labels_lidar_poses_and_other_runs(tmp_path):
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    out = tmp_path / "outputs"
    for d in ("run", "cache", "labels", "other_profiles"):
        (out / d).mkdir(parents=True)
        (out / d / "x.npz").write_bytes(b"x")
    dirs, files = alpha0_guard_lists(paths, out, [out / "run", out / "cache"])
    meta, data = Path(paths["av2_sensor_train_meta"]), Path(paths["av2_sensor_train_alpha0"])
    lg = sorted(p for p in data.iterdir() if p.is_dir())[0]
    drive = Path(paths["kitti_raw_root"]) / "2011_09_26" / "2011_09_26_drive_0005_sync"
    scene = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val" / "000000"
    want = {out / "run" / "x.npz": "opened", out / "cache" / "x.npz": "opened", out / "labels" / "x.npz": "blocked",
            out / "other_profiles" / "x.npz": "blocked", drive / "velodyne_points" / "data" / "0000000000.bin": "blocked",
            drive / "oxts" / "data" / "0000000000.txt": "blocked", lg / "sensors" / "lidar" / "x.feather": "blocked",
            meta / lg.name / "annotations.feather": "blocked", meta / lg.name / "city_SE3_egovehicle.feather": "blocked",
            sorted((scene / "point_cloud").glob("*/*"))[0]: "blocked"}
    with ProcessPoolExecutor(1, initializer=rp.init_guard, initargs=(dirs, files)) as ex:
        assert ex.submit(gw.state).result() == ([], False)                 # the worker imports no evaluation code
        got = {p: ex.submit(gw.try_open, p).result() for p in want}
        blocked, _ = ex.submit(gw.state).result()
        assert got == want and len(blocked) == sum(v == "blocked" for v in want.values())
        assert ex.submit(gw.import_eval).result()[1] is True                     # and importing it is reported


@pytest.mark.parametrize("mod,argv", [(rp, ["--rig", "kitti"]), (rb, ["--target", "kitti", "--profiles", "a", "b", "c"]),
                                      (re_, ["--profiles", "a", "b", "c", "--probes", "a", "b", "c"])])
def test_entries_stop_without_the_preregistration(mod, argv, monkeypatch, tmp_path):
    def refuse(*a, **k):
        raise RuntimeError("not committed")
    monkeypatch.setattr(mod, "check_preregistration", refuse)
    with pytest.raises(RuntimeError, match="not committed"):
        mod.main(argv, tmp_path)
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------- full synthetic run

RIGS, N_SCENES, N_FRAMES, CH = ("kitti", "ddad", "av2"), 7, 24, 6


def write_run(d, stage_files, extra=None, config=None):
    d.mkdir(parents=True, exist_ok=True)
    stage_files(d)
    dump_yaml(config or {}, d / "config.yaml")
    (d / "manifest.json").write_text(json.dumps({"status": "completed", "git": {"dirty": False}, "extra": extra or {}}))
    return {"run": f"outputs/{d.name}", "manifest_sha256": sha256_file(d / "manifest.json")}


def write_rows(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_scene(rng, scale):
    """Truth boxes, FM boxes and all stored arrays of one scene. In every frame one of the two boxes, left or
    right at random, is 35 % too far in the FM; only a token channel marks it
    (the FM ranges of good and bad boxes follow the same distribution)."""
    D, tok, prof, rows, pts = [], [], {}, [], []
    for f in range(N_FRAMES):
        far = int(rng.integers(1, 3))
        b1, b2 = int(rng.integers(3, 14)), int(rng.integers(26, 36))
        r1, r2 = rng.uniform(8, 20, 2)
        fm, true = [(r1, b1, b1 + 4), (r2, b2, b2 + 4)], [
            (r1 / (1.35 if far == 1 else 1.0), b1, b1 + 4), (r2 / (1.35 if far == 2 else 1.0), b2, b2 + 4)]
        t = scene_depth(true)
        D.append(scene_depth(fm) / scale)
        T = rng.normal(size=(SHAPE[0] // 14, SHAPE[1] // 14, CH)) * 0.1
        bad = b1 if far == 1 else b2
        u = K["cx"] + K["fx"] * np.tan(np.radians(SEC.centres_deg[bad:bad + 5]))
        T[:, np.unique((u // 14).astype(int)), 0] += 2.0
        tok.append(T)
        X, vv, _ = xc.backproject(t, K)
        h = H - X[:, 1]
        r = pp.profile_from_points(X, vv, h, K["fx"], K["fy"], SEC, pp.PixelSupport())[0]
        st = np.where(np.isfinite(r), 1, 0).astype(np.int8)
        r = np.where(np.isfinite(r), r, NAN)
        ro = np.full(44, 39.0)
        front = np.where(st == 1, 0.0, NAN)
        if f == 0:
            front[b2] = NAN
        for k, v in (("r_first", r), ("r_next", r), ("r_obs", ro), ("status", st), ("r_first_h03", r), ("r_next_h03", r),
                     ("r_obs_h03", ro), ("status_h03", st), ("front", front)):
            prof.setdefault(k, []).append(v)
        for b in np.flatnonzero(st):
            a = math.radians(SEC.centres_deg[b])
            pts.append([f, b, r[b] * math.sin(a), H - 1.0, r[b] * math.cos(a)])
        rows.append({"frame": f"{f:04d}", "status": "ok", "plane_source": "lidar", "plane_c": H, "n_x": 0.0, "n_y": 1.0,
                     "n_z": 0.0, "scoreable": 1, "path_valid": 1, "path_suspect": 0, "kappa": 0.0, "overtop_hit": 0,
                     "overtop_cells": 10, "s_path": 18.0 if f % 3 else "nan",
                     **{f"s_fan_{k:+.2f}": "nan" for k in CFG["path"]["fan_kappa"]}})
    return D, tok, {k: np.stack(v) for k, v in prof.items()} | {"points": np.array(pts, np.float32)}, rows


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A small repository with label, cache and feature runs of three rigs, and the results of all entry points."""
    root = tmp_path_factory.mktemp("m0")
    out, M, rng = root / "outputs", json.loads(json.dumps(CFG)), np.random.default_rng(0)
    (root / "configs" / "experiments").mkdir(parents=True)
    paths = load_yaml(REPO / "configs" / "paths.yaml") | {"outputs_root": "outputs"}
    dump_yaml(paths, root / "configs" / "paths.yaml")
    M["risk"] |= {"k": 4, "splits": 3, "bootstrap": 200, "alpha": 0.2}
    M["probe"] |= {"fit_frames_per_scene": 12, "pca_dim": 4, "C": [0.1, 1.0]}
    M["v2"]["frames_per_scene"] = 0
    I = {k: {} for k in ("labels", "cache", "features", "alpha0_labels")}
    for i, rig in enumerate(RIGS):
        names = [f"{rig}{s}" for s in range(N_SCENES - 1)] + (["000029x"] if rig == "ddad" else [f"{rig}9"])
        scale, S = 1.0 + 0.1 * i, {}
        for g in names:
            S[g] = make_scene(rng, scale)
        key = np.array([f"{f:04d}" for f in range(N_FRAMES)])

        def cache(d):
            for x in ("maps", "tokens"):
                (d / x).mkdir()
            for g, (D, T, _, _) in S.items():
                np.savez(d / "maps" / f"{g}.npz", depth_z=np.array(D, np.float16), frame=key, geo=np.zeros(8, int),
                         conf=np.full((N_FRAMES, *SHAPE), 2.0, np.float16), intr_in=np.tile(list(K.values()), (N_FRAMES, 1)))
                np.save(d / "tokens" / f"{g}.npy", np.array(T, np.float16))

        def feats(d):
            write_rows(d / "features_per_frame.csv", [
                {"group": g, "frame": f, "plane_nx": 0.0, "plane_ny": 1.0, "plane_nz": 0.0, "plane_c": H / scale,
                 "h_cal": H, "f1_valid": 1} for g in S for f in key])
            c = (out / f"c_{rig}").resolve() / "maps"
            (d / "input_sha256.json").write_text(json.dumps({str(p): sha256_file(p) for p in c.glob("*.npz")}))

        def labels(d):
            (d / "profiles").mkdir()
            for g, (_, _, L, _) in S.items():
                np.savez(d / "profiles" / f"{g}.npz", frame=key, **L)
            write_rows(d / "labels_per_frame.csv", [{"rig": rig, "group": g, **r} for g in S for r in S[g][3]])

        def old(d):
            write_rows(d / "labels_per_frame.csv", [{"group": "x"}])

        I["cache"][rig] = write_run(out / f"c_{rig}", cache)
        I["features"][rig] = write_run(out / f"f_{rig}", feats) | {"csv_sha256": sha256_file(out / f"f_{rig}" / "features_per_frame.csv")}
        I["labels"][rig] = write_run(out / f"l_{rig}", labels, config={"config": {k: M[k] for k in M["label_keys"]}}) | {
            "csv_sha256": sha256_file(out / f"l_{rig}" / "labels_per_frame.csv"),
            "profiles_digest": pr.tree_digest(out / f"l_{rig}" / "profiles")[0]}
        I["alpha0_labels"][rig] = write_run(out / f"o_{rig}", old) | {"csv_sha256": sha256_file(out / f"o_{rig}" / "labels_per_frame.csv")}
    M["inputs"] = I
    dump_yaml(M, root / rp.CONFIG)
    dump_yaml(load_yaml(REPO / M["base_config"]), root / M["base_config"])
    mp = pytest.MonkeyPatch()
    for m in (rp, rb, re_):
        mp.setattr(m, "check_preregistration", lambda repo, doc, cfg: sha256_file(cfg))
    real = pr.build_manifest
    mp.setattr(pr, "build_manifest", lambda **k: real(**k) | {"git": {"commit": "x", "dirty": False}})
    last = lambda n: sorted(out.glob(f"*_{n}"))[-1]                                                    # noqa: E731
    P = []
    for rig in RIGS:
        rp.main(["--rig", rig, "--workers", "2"], root)
        P.append(str(last(f"m0_profiles_{rig}").relative_to(root)))
    B = []
    for rig in RIGS:
        rb.main(["--target", rig, "--profiles", *P, "--workers", "2"], root)
        B.append(str(last(f"m0_probe_{rig}").relative_to(root)))
    re_.main(["--profiles", *P, "--probes", *B, "--workers", "3"], root)
    yield {"root": root, "P": P, "B": B, "eval": last("m0_eval"), "M": M, "last": last}
    mp.undo()


def table(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_full_run_outputs_and_probe_gain(world):
    d = json.loads((world["eval"] / "decision.json").read_text())
    assert d["gates"]["decision"] == "no_conclusion" and not d["gates"]["V1_pool"] and not d["gates"]["V2_regression"]
    rows = {(r["rig"], r["row"]): r for r in table(world["eval"] / "rows.csv")}
    assert len(rows) == 3 * 8
    for rig in RIGS:
        f = lambda k, c="u_area": float(rows[rig, k][c])                       # noqa: E731,B023
        assert f("road", "loss") <= 0.2 + 1e-9 and f("oracle_abstain_10") > f("road") and f("probe_T") > f("probe_G") + 0.1
        assert f("oracle_scale_frame", "lambda") >= 0 and int(rows[rig, "road"]["scenes"]) == N_SCENES
        n = d["per_rig"][rig]["front_share_nan"]
        assert n["front_undefined_clean"] >= N_SCENES and n["clean_bins"] > 0  # one NaN bin per scene, reported
    sh = {(r["rig"], r["stratum"]): r for r in table(world["eval"] / "attribution_shares.csv")}
    assert all(float(sh[r, "all"]["radial"]) == pytest.approx(1.0) for r in RIGS)      # a 35 % overestimate is class 3
    sens = {(r["rig"], r["variant"], r["row"]): r for r in table(world["eval"] / "sensitivity.csv")}
    assert int(sens["ddad", "without_suspicious", "road"]["scenes"]) == N_SCENES - 1
    assert float(sens["kitti", "suspect_true", "probe_T"]["u_area"]) == pytest.approx(float(rows["kitti", "probe_T"]["u_area"]))
    assert {r["k"] for r in table(world["eval"] / "crc.csv")} == {"4", "0"}
    m = json.loads((world["eval"] / "manifest.json").read_text())
    assert m["status"] == "completed" and set(m["extra"]["front_share_nan"]) == set(RIGS)


def test_method_and_scoring_stages_report_a_clean_guard(world):
    for d in world["P"] + world["B"]:
        m = json.loads((world["root"] / d / "manifest.json").read_text())
        assert m["extra"]["gt_guard"] == {"blocked": [], "eval_imported": False}


def test_probe_ignores_the_target_rig_bitwise(world, monkeypatch):
    """Target ddad again after its labels were made unreadable and its tokens and profiles changed: same models."""
    root, out = world["root"], world["root"] / "outputs"
    a = world["root"] / world["B"][1]
    used = json.loads((a / "input_sha256.json").read_text())
    assert any("l_kitti" in p for p in used) and not any("l_ddad" in p for p in used)
    prof = root / world["P"][1]
    back = {p: p.read_bytes() for d in (out / "l_ddad", out / "c_ddad" / "tokens", prof / "profiles", prof / "strips")
            for p in d.rglob("*") if p.is_file()} | {prof / "manifest.json": (prof / "manifest.json").read_bytes()}
    try:
        for p in back:
            if "l_ddad" in str(p):
                p.write_bytes(b"unreadable")
        for p in (out / "c_ddad" / "tokens").glob("*.npy"):
            np.save(p, np.load(p) * 7 + 1)
        for p in (prof / "profiles").glob("*.npz"):
            np.savez(p, **{k: v * 1.3 if k == "r_road" else v for k, v in rb.load_npz(p).items()})
        m = json.loads((prof / "manifest.json").read_text())
        m["extra"]["profiles_digest"] = pr.tree_digest(prof / "profiles")[0]
        (prof / "manifest.json").write_text(json.dumps(m))
        import time
        time.sleep(1.1)
        rb.main(["--target", "ddad", "--profiles", *world["P"], "--workers", "2"], root)
        b = world["last"]("m0_probe_ddad")
    finally:
        for p, x in back.items():
            p.write_bytes(x)
    assert a != b
    for g in ("G", "T"):
        x, y = rb.load_npz(a / "models" / f"{g}.npz"), rb.load_npz(b / "models" / f"{g}.npz")
        assert set(x) == set(y) and all(np.array_equal(x[k], y[k]) for k in x)
    s = "ddad0.npz"
    assert not np.array_equal(rb.load_npz(a / "scores" / s)["p_T"], rb.load_npz(b / "scores" / s)["p_T"])


def test_changed_or_dirty_inputs_are_refused(world, tmp_path):
    root, sha = world["root"], sha256_file(world["root"] / rp.CONFIG)
    d = root / world["P"][0]
    pr.stage_run(d, "m0_profiles", sha, {}, ("profiles", "strips"))
    with pytest.raises(SystemExit, match="not a m0_probe run"):
        pr.stage_run(d, "m0_probe", sha, {}, ())
    with pytest.raises(SystemExit, match="of this config"):
        pr.stage_run(d, "m0_profiles", "0" * 64, {}, ())
    import shutil
    c = tmp_path / "copy"
    shutil.copytree(d, c)
    p = sorted((c / "strips").glob("*.npy"))[0]
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="recorded digest"):
        pr.stage_run(c, "m0_profiles", sha, {}, ("strips",))
    m = json.loads((c / "manifest.json").read_text())
    (c / "manifest.json").write_text(json.dumps(m | {"git": {"dirty": True}}))
    with pytest.raises(SystemExit, match="dirty"):
        pr.stage_run(c, "m0_profiles", sha, {}, ())
    with pytest.raises(SystemExit, match="pinned"):
        pr.pinned_run(root, world["M"]["inputs"]["labels"]["kitti"] | {"manifest_sha256": "0" * 64}, {})
    M = json.loads(json.dumps(world["M"]))
    M["filter"]["f3_n"] = 3
    with pytest.raises(SystemExit, match="label settings changed"):
        rb.label_run(root, M, "kitti", {})


def test_frozen_config_keeps_the_label_settings_and_names_existing_runs():
    for spec in CFG["inputs"]["labels"].values():
        d = REPO / spec["run"]
        if not d.is_dir():
            pytest.skip("label runs are not on this machine")
        old = load_yaml(d / "config.yaml")["config"]
        assert all(old[k] == CFG[k] for k in CFG["label_keys"])
        assert sha256_file(d / "manifest.json") == spec["manifest_sha256"]
