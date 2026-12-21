"""Unit tests of the alpha'-0 geometry, features, labels, guarantees and heads (plan docs/alpha/alpha0_plan.md v2.1)."""

import math

import numpy as np
import pytest

from metric_grounding.alpha0 import baselines as bl
from metric_grounding.alpha0 import features as ft
from metric_grounding.data import av2_sensor as av
from metric_grounding.eval import alpha0_labels as al
from metric_grounding.eval import scene_cov as cov
from metric_grounding.eval import scene_crc as crc
from metric_grounding.geometry import av2_sync as sy
from metric_grounding.verify import x0_corridor as xc


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


# ------------------------------------------------------------------ AV2 reader / sync


def test_check_train_refuses_val_and_test():
    with pytest.raises(PermissionError):
        av.check_train("E:/x/val/log/sensors")
    with pytest.raises(PermissionError):
        av.check_train("E:/x/Test/log")
    assert av.check_train("E:/x/train/log").name == "log"


def test_quat_matrix_is_rotation():
    R = av.quat_wxyz_to_matrix([0.500838, -0.498681, 0.498675, -0.501799])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_ground_plane_camera_forward_camera():
    # camera axes: z_cam = x_ego (forward), x_cam = -y_ego (right), y_cam = -z_ego (down); camera 1.4 m above origin
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T = av.se3(R, [1.6, 0.0, 1.4])
    n, c = av.ground_plane_camera(T, -0.35)
    assert np.allclose(n, [0.0, 1.0, 0.0])
    assert np.isclose(c, 1.75)
    X = np.array([[0.0, 1.75, 10.0], [2.0, 0.75, 5.0]])
    assert np.allclose(xc.heights_above_plane(X, n, c), [0.0, 1.0])


def test_interp_pose_nodes_midpoint_and_range():
    ts = np.array([0, 100, 200], dtype=np.int64)
    q = np.stack([yaw_quat(0.0), yaw_quat(0.2), yaw_quat(0.4)])
    t = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    T = sy.interp_pose(ts, q, t, 150)
    assert np.allclose(T[:3, 3], [1.5, 0, 0])
    assert np.allclose(T[:3, :3], av.quat_wxyz_to_matrix(yaw_quat(0.3)))
    assert np.allclose(sy.interp_pose(ts, q, t, 100)[:3, 3], [1.0, 0, 0])
    with pytest.raises(ValueError):
        sy.interp_pose(ts, q, t, 250)
    with pytest.raises(ValueError):
        sy.interp_pose(ts, q, t, 50, max_gap_ns=10)


def test_match_nearest_and_guard():
    tc = np.array([0, 50, 100, 150], dtype=np.int64) * 1_000_000
    tl = np.array([20, 74, 300], dtype=np.int64) * 1_000_000
    idx, dt, ok = sy.match_nearest(tl, tc, 50_000_000)
    assert idx.tolist() == [0, 1, 3]
    assert (dt // 1_000_000).tolist() == [-20, -24, -150]
    assert ok.tolist() == [True, True, False]


def _ego_pose(t_s, v=10.0, yaw_rate=0.0):
    """Pose of an ego moving at speed v along a circle (yaw_rate) or straight line, city <- ego."""
    yaw = yaw_rate * t_s
    if yaw_rate == 0:
        pos = np.array([v * t_s, 0.0, 0.0])
    else:
        r = v / yaw_rate
        pos = np.array([r * math.sin(yaw), r * (1 - math.cos(yaw)), 0.0])
    return yaw, pos


@pytest.mark.parametrize("yaw_rate", [0.0, 0.5])
def test_lidar_to_camera_motion_compensation(yaw_rate):
    times = np.arange(0, 11) * 0.02                    # poses every 20 ms
    ts = (times * 1e9).astype(np.int64)
    q = np.stack([yaw_quat(_ego_pose(t, yaw_rate=yaw_rate)[0]) for t in times])
    tr = np.stack([_ego_pose(t, yaw_rate=yaw_rate)[1] for t in times])
    P = np.array([[20.0, 1.0, 0.5], [8.0, -2.0, 1.0]])   # static city points
    tL, tC = 0.05, 0.08
    yl, pl = _ego_pose(tL, yaw_rate=yaw_rate)
    yc, pc = _ego_pose(tC, yaw_rate=yaw_rate)
    Rl, Rc = av.quat_wxyz_to_matrix(yaw_quat(yl)), av.quat_wxyz_to_matrix(yaw_quat(yc))
    X_l = (P - pl) @ Rl                                  # ego frame at t_L: R^T (P - pos)
    Tc = av.se3(np.eye(3), [0.0, 0.0, 0.0])
    got = sy.lidar_to_camera(X_l, sy.interp_pose(ts, q, tr, int(tL * 1e9)), sy.interp_pose(ts, q, tr, int(tC * 1e9)), Tc)
    want = (P - pc) @ Rc
    tol = 1e-9 if yaw_rate == 0 else 2e-3                # linear translation interpolation on a circle
    assert np.allclose(got, want, atol=tol)


def test_undistort_identity_without_distortion():
    pytest.importorskip("cv2")
    calib = {"fx": 100.0, "fy": 100.0, "cx": 31.5, "cy": 23.5, "k1": 0.0, "k2": 0.0, "k3": 0.0, "width": 64,
             "height": 48}
    img = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
    assert np.array_equal(av.undistort(img, av.undistort_maps(calib)), img)


def test_vkitti_depth_png(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from metric_grounding.data import vkitti2 as vk
    d = np.array([[100, 65535], [2500, 0]], dtype=np.uint16)
    p = tmp_path / "d.png"
    cv2.imwrite(str(p), d)
    z = vk.load_depth(p)
    assert np.isnan(z[0, 1]) and np.isclose(z[0, 0], 1.0) and np.isclose(z[1, 0], 25.0)


# ------------------------------------------------------------------ features


def test_profile_edges_and_bands():
    e = ft.profile_edges(3.0, 40.0, 0.5)
    assert len(e) == 75 and e[0] == 3.0 and e[-1] == 40.0
    X = np.array([[0.0, 0, 3.2], [0.5, 0, 3.4], [-1.5, 0, 10.1], [1.5, 0, 40.0], [3.0, 0, 5.0], [0.0, 0, 5.0]])
    h = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.1])
    p = ft.band_profiles(X, h, 1.0, (1.0, 2.0), 0.5, 2.0, e, 2.0)
    assert p["main"][0] == 1.0 and p["main"].sum() == 1.0          # two points / a_min 2; road point excluded
    assert p["left"][14] == 0.5 and p["right"][-1] == 0.5


def test_qfr_and_eds():
    u = np.array([0.1, 0.2, 0.9, 0.8])
    assert np.isclose(ft.qfr(u, 0.5, 0.01), 0.85)
    assert np.isclose(ft.qfr(u, 0.0, 0.25), 0.9)
    U = np.full((10, 10), 0.5)
    assert ft.eds_smr(U, np.ones((10, 10), bool), 0.2) == 0.0
    U[:, 5:] = 1.0
    v = ft.eds_smr(U, np.ones((10, 10), bool), 0.2)
    assert 0 < v < 1


def test_token_geometry_flat_road():
    intr = {"fx": 100.0, "fy": 100.0, "cx": 13.5, "cy": 6.5}
    v = np.arange(28)[:, None] * np.ones((1, 28))
    with np.errstate(divide="ignore"):
        depth = np.where(v > 6.5, 1.5 * 100.0 / (v - 6.5), np.nan)   # level camera 1.5 m above the road
    plane = (np.array([0.0, 1.0, 0.0]), 1.5)
    tg = ft.token_geometry(depth, np.ones_like(depth) * 2, intr, plane, 14, 1.0, 3.0, 60.0, 0.5, 2.0)
    assert tg.shape == (2, 2, len(ft.TOKGEO))
    assert np.allclose(tg[1, :, ft.TOKGEO.index("h_mean")], 0.0, atol=1e-9)
    assert tg[1, 0, ft.TOKGEO.index("valid")] == 1.0


# ------------------------------------------------------------------ labels


def test_occupancy_profile_lidar_rule():
    e = ft.profile_edges(3.0, 40.0, 0.5)
    sup = xc.Support()
    z = np.r_[np.full(5, 10.2), np.full(4, 20.1)]
    rows, cols = np.arange(9), np.arange(9)
    p = al.occupancy_profile(z, rows, cols, e, sup, "lidar")
    assert p[14] == 1 and p[34] == 0 and p.sum() == 1


# ------------------------------------------------------------------ guarantees


def _scene(name, s, obstacle_extra=0):
    s = np.asarray(s, float)
    n = s.size + obstacle_extra
    obs = np.r_[np.ones(s.size, bool), np.zeros(obstacle_extra, bool)]
    y = np.r_[np.zeros(s.size), np.full(obstacle_extra, math.log(40.0))]
    a = np.r_[s, np.zeros(obstacle_extra)]
    return cov.SceneRow(name, obs, y, a, np.ones(n), a.copy())


def test_crc_matches_scene_crc_for_unit_scale():
    rng = np.random.default_rng(0)
    old, new = [], []
    for i in range(25):
        s = rng.normal(0.0, 0.3, size=8)
        old.append(crc.Scene(f"s{i}", s, s, s))
        new.append(cov.SceneRow(f"s{i}", np.ones(8, bool), np.zeros(8), s, np.ones(8), s))
    assert np.isclose(cov.calibrate_crc(new, 0.1, np.inf), crc.calibrate(old, 0.1, np.inf))


def test_everywhere_defined_bound_is_always_feasible():
    scenes = [_scene(f"s{i}", [5.0, 7.0, 9.0]) for i in range(20)]
    lam = cov.calibrate_crc(scenes, 0.1, np.inf)
    assert np.isfinite(lam) and lam >= 9.0 - 1e-12
    assert all(cov.scene_loss(sc, lam, np.inf) == 0.0 for sc in scenes)
    missed = [cov.SceneRow(f"m{i}", np.ones(2, bool), np.zeros(2), np.array([np.inf, 0.1]), np.ones(2),
                           np.array([np.nan, 0.1])) for i in range(20)]
    assert np.isnan(cov.calibrate_crc(missed, 0.1, np.inf))


def test_scene_lambda_and_coverage():
    sc = _scene("a", [0.5, 0.4, 0.3, 0.2, 0.1, -0.1, -0.2, -0.3, -0.4, -0.5])
    assert np.isclose(cov.scene_lambda(sc, 0.10, np.inf), 0.4)     # one violation allowed
    assert cov.scene_lambda(sc, 0.5, np.inf) == 0.0
    scenes = [_scene(f"s{i}", [0.1 * i]) for i in range(20)]
    # ceil(21 * 0.9) = 19th smallest of lambda_s = 0, 0.1, ..., 1.9
    assert np.isclose(cov.calibrate_cov(scenes, 0.1, 0.0, np.inf), 1.8)
    assert np.isnan(cov.calibrate_cov(scenes[:5], 0.1, 0.0, np.inf))


def test_evaluate_rejected_empty_frames_count_as_zero():
    obs = np.array([True, False, False])
    y = np.array([math.log(10.0), math.log(40.0), math.log(40.0)])
    a = np.array([math.log(8.0), math.log(60.0), math.log(30.0)])
    b = np.array([0.0, 1.0, 0.0])
    sc = cov.SceneRow("x", obs, y, a, np.ones(3), b)
    out = cov.evaluate([sc], 0.0, 0.5, 0.1, 40.0, [20.0, 10.0])
    assert out["risk"] == 0.0 and np.isclose(out["conservativeness_median"], math.log(10 / 8))
    assert np.isclose(out["empty_median_d_safe"], 15.0)             # values 0 (rejected) and 30
    assert out["false_alarm_20"] == 0.5 and out["reject_rate_all"] == pytest.approx(1 / 3)


# ------------------------------------------------------------------ baselines and heads


def test_auroc_and_excess():
    assert bl.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    assert np.allclose(bl.one_sided_excess([1.0, 2.0], [1.5, 1.0]), [0.0, 1.0])


def test_gbdt_matrix_empty_frame():
    r = {"empty": "1", "d_hat_road": "nan", "d_hat_w10": "nan", "window_px": "0", "window_conf_med": "nan",
         "roi_conf_med": "0.3", "h_ratio": "nan", "f1_valid": "0"}
    X = bl.gbdt_matrix([r], 40.0)
    assert np.isclose(X[0, 0], math.log(40.0)) and X[0, 2] == 1 and np.isnan(X[0, 4])


def test_pinball_and_u():
    torch = pytest.importorskip("torch")
    from metric_grounding.alpha0.head import Alpha0Head, pinball, pooled_tokens, u_from_quantiles
    y = torch.tensor([1.0, 1.0])
    assert torch.isclose(pinball(torch.tensor([0.0, 2.0]), y, 0.1), torch.tensor((0.1 + 0.9) / 2))
    u = u_from_quantiles(torch.tensor([1.0]), torch.tensor([3.0]), 0.01)       # crossed quantiles stay positive
    assert float(u) > 0.01
    m = Alpha0Head(16, 8, 10, 74, d=32, queries=2, cross_layers=1, heads=4, b_hidden=16, fusion_hidden=32)
    out = m(torch.randn(3, 5, 16), torch.randn(3, 5, 8), torch.randn(3, 10))
    assert out["q50"].shape == (3,) and out["occ_logit"].shape == (3, 74) and bool((out["u"] > 0).all())
    p = pooled_tokens(torch.ones(1, 4, 2), torch.zeros(1, 4, 8), 5, 6)
    assert torch.allclose(p, torch.ones(1, 2))


# ------------------------------------------------------------------ revision 1: training balance, splits, rows


def test_split_units_keeps_vkitti_variants_together():
    from metric_grounding.alpha0 import training as trn
    groups = [f"Scene{s:02d}_{v}" for s in (1, 2, 6, 18, 20) for v in ("clone", "fog", "rain")]
    tr, va = trn.split_units("vkitti2", groups, 0.15, 20261208)
    assert len(va) == 3 and len(tr) == 12 and not (tr & va)
    h1, h2 = trn.split_units("vkitti2", tr, 0.5, 20261209)
    assert len(h1) == 6 and len(h2) == 6
    for side in (tr, va, h1, h2):
        for g in side:
            sc_ = g.split("_")[0]
            assert {f"{sc_}_{v}" for v in ("clone", "fog", "rain")} <= side
    tr2, va2 = trn.split_units("ddad", [f"{i:06d}" for i in range(20)], 0.15, 1)
    assert len(va2) == 3 and len(tr2) == 17


def test_balanced_epoch_equal_frames_per_rig():
    from metric_grounding.alpha0 import training as trn
    rng = np.random.default_rng(0)
    idx = {"big": np.arange(1000), "small": np.arange(70)}
    grp = {"big": np.arange(1000) // 100, "small": np.arange(70) // 10}
    streams = {r: trn.RigStream(idx[r], grp[r], rng) for r in idx}
    steps = trn.balanced_epoch(streams, {"big": 1000, "small": 70}, 64)
    assert len(steps) == 16
    assert all([r for r, _ in st] == ["big", "small"] and all(len(i) == 64 for _, i in st) for st in steps)
    big = np.concatenate([i for st in steps for r, i in st if r == "big"])
    small = np.concatenate([i for st in steps for r, i in st if r == "small"])
    assert big.size == small.size == 1024
    assert np.array_equal(np.sort(big[:1000]), np.arange(1000))        # one full pass of the large rig
    assert np.array_equal(np.sort(small[:70]), np.arange(70))          # each pass of the small rig is complete
    assert np.array_equal(np.sort(small[70:140]), np.arange(70)) and streams["small"].passes >= 14
    # frames of one group are contiguous within a pass
    first = small[:70] // 10
    assert all(np.all(np.diff(np.flatnonzero(first == g)) == 1) for g in range(7))


def test_balanced_updates_weight_rigs_equally():
    torch = pytest.importorskip("torch")
    from metric_grounding.alpha0 import training as trn
    rng = np.random.default_rng(1)
    target = {"big": np.zeros(2000), "small": np.full(50, 10.0)}
    n = {r: v.size for r, v in target.items()}
    streams = {r: trn.RigStream(np.arange(v.size), np.arange(v.size) // 25, rng) for r, v in target.items()}
    theta = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([theta], lr=0.05)
    for _ in range(5):
        for st in trn.balanced_epoch(streams, n, 64):
            opt.zero_grad()
            trn.balanced_backward([((theta - torch.from_numpy(target[r][i]).float()) ** 2).mean() for r, i in st])
            opt.step()
    assert abs(float(theta) - 5.0) < 0.05          # equal rig weight; frame weighting would give ~0.24
    # one step: the gradient is the plain mean of the per-rig gradients, whatever the rigs' sizes
    theta2 = torch.tensor([1.0], requires_grad=True)
    trn.balanced_backward([((theta2 - 0.0) ** 2).mean(), ((theta2 - 10.0) ** 2).mean()])
    assert np.isclose(float(theta2.grad), 0.5 * (2 * 1.0 + 2 * (1.0 - 10.0)))


def test_equal_rig_validation_mean():
    from metric_grounding.alpha0 import training as trn
    v = trn.equal_rig_mean({"big": 1000 * 1.0, "small": 10 * 3.0}, {"big": 1000, "small": 10})
    assert np.isclose(v, 2.0)
    assert np.isnan(trn.equal_rig_mean({}, {}))


def test_conservativeness_excludes_missed_frames():
    obs = np.array([True, True])
    y = np.log([10.0, 20.0])
    a = np.array([math.log(8.0), np.inf])                      # second frame: raw d_hat missed (a = +inf)
    sc_ = cov.SceneRow("m", obs, y, a, np.ones(2), np.array([math.log(8.0), np.nan]))
    out = cov.evaluate([sc_], 0.0, np.inf, 0.1, 40.0, [20.0])
    assert np.isclose(out["conservativeness_median"], math.log(10 / 8))
    assert np.isclose(out["risk"], 0.5) and np.isclose(out["cond_violation"], 0.5)


def _joined(group, i, dh, dstar, q50, u, r_hat, empty_fm=False):
    return {"rig": "ddad", "group": group, "frame": f"{i:04d}", "index": str(i),
            "d_hat_w10": "nan" if empty_fm else str(dh), "d_hat_road": "nan" if empty_fm else str(dh),
            "d_hat_w15": str(dh), "h_ratio": "1.0", "f1_valid": "1", "qfr": "0.5", "eds": "0.1",
            "lab_d_star_w10": str(dstar), "lab_d_star_w15": str(dstar),
            "p_q50": str(q50), "p_u": str(u), "p_r_hat": str(r_hat), "p_u_gbdt": "0.2"}


def test_rows_describe_and_zero_shot():
    from metric_grounding.eval import alpha0_rows as ar
    frames = [_joined("s0", 0, 8.0, 10.0, math.log(9.0), 0.5, 0.1),
              _joined("s0", 1, 30.0, 25.0, math.log(20.0), 0.5, 0.9),
              _joined("s0", 2, 5.0, 100.0, math.log(30.0), 0.5, 0.2, empty_fm=True),     # GT empty, FM empty
              _joined("s1", 0, 12.0, 15.0, math.log(14.0), 0.5, 0.3, empty_fm=True)]     # GT obstacle, FM empty
    scenes, meta = ar.scenes_for(frames, "raw", "qfr", 40.0)
    assert [s.name for s in scenes] == ["ddad/s0", "ddad/s1"]
    assert np.isposinf(scenes[1].a[0]) and np.isnan(scenes[1].b[0])
    assert meta["ddad/s0"]["fm_empty"].tolist() == [False, False, True]
    sm, mm = ar.scenes_for(frames, "main", "qfr", 40.0)
    d = ar.describe(sm, mm, 0.0, np.inf, 40.0, [3.0, 10.0, 20.0, 40.0])
    assert d["n_3_10"] == 0 and d["n_10_20"] == 2 and d["n_20_40"] == 1          # d* 10 lies in [10, 20)
    assert np.isclose(d["cons_20_40"], math.log(25 / 20))
    assert d["fm_empty_n"] == 2 and np.isclose(d["fm_empty_gt_obstacle_share"], 0.5)
    assert np.isclose(d["fm_empty_gt_empty_d_safe_p50"], 30.0)
    assert d["fm_empty_gt_obstacle_violation_rate"] == 0.0                       # 14 < 15
    zs = ar.zero_shot_calibration(sm, 0.5, 0.5, [0.0, 0.5])
    assert [(z["form"], z["r"]) for z in zs] == [("crc", 0.0), ("cov", 0.0), ("crc", 0.5), ("cov", 0.5)]
    assert np.isclose(zs[0]["lambda_train"], cov.calibrate_crc(sm, 0.5, np.inf)) and np.isinf(zs[0]["t_train"])
    assert np.isclose(zs[2]["t_train"], np.quantile([0.1, 0.9, 0.2, 0.3], 0.5))


def test_ablate_branch_b_scale_ablations():
    from metric_grounding.alpha0 import features as ft
    from metric_grounding.alpha0 import training as trn
    i_ldr, i_ld, i_lhr = (ft.B_SCALARS.index(k) for k in ("log_d_hat_road", "log_d_hat", "log_h_ratio"))
    b = np.zeros((2, 233), np.float32)
    b[:, i_ld], b[:, i_ldr], b[:, i_lhr] = 2.0, 2.3, 0.3
    h = np.array([1.65, 1.75])
    nh = trn.ablate_branch_b(b, "no_h_ratio", h, i_ldr, i_ld, i_lhr)
    hc = trn.ablate_branch_b(b, "h_cal_only", h, i_ldr, i_ld, i_lhr)
    assert np.all(nh[:, i_ldr] == 2.0) and np.all(nh[:, i_lhr] == 0.0)
    assert np.all(hc[:, i_ldr] == 2.0) and np.allclose(hc[:, i_lhr], np.log(h))
    assert np.array_equal(trn.ablate_branch_b(b, "no_branch_a", h, i_ldr, i_ld, i_lhr), b) and b[0, i_ldr] == np.float32(2.3)
