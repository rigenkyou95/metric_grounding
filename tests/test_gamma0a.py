"""Unit tests for gamma-0a (plan docs/gamma/gamma0a_plan.md v2, Section 7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metric_grounding.data import av2_meta
from metric_grounding.eval import gamma0a_ttc as g

NS = 1_000_000_000
# camera C -> ego E: cam +Z = ego +x, cam +X = ego -y, cam +Y = ego -z; camera 1.5 m above the ego origin
R_EC = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_EC = np.array([0.0, 0.0, 1.5])
COR = {"half_width_m": 1.5, "z_min_m": 3.0, "z_max_m": 60.0, "h_min_m": 0.5, "h_max_m": 2.0}
INTR = (1000.0, 1000.0, 775.0, 1024.0, 1550, 2048)


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def box(x, y, z, l, w, h, yaw=0.0):
    corners = g.cuboid_corners(np.array([[x, y, z]]), yaw_quat(yaw)[None], np.array([[l, w, h]]))[0]
    return corners, g.ego_to_cam(corners, R_EC, T_EC)


# 1. quaternions / SE3
def test_quat_and_roundtrip():
    R = g.quat_to_rot(yaw_quat(math.pi / 2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
    assert np.allclose(g.quat_to_rot(np.array([2.0, 0, 0, 0])), np.eye(3))  # normalised
    p_e = np.array([[3.0, -2.0, 0.7], [10.0, 1.0, 1.2]])
    p_c = g.ego_to_cam(p_e, R_EC, T_EC)
    assert np.allclose(p_c @ R_EC.T + T_EC, p_e, atol=1e-12)
    assert np.allclose(g.ego_to_cam(np.array([10.0, 0, 1.5]), R_EC, T_EC), [0, 0, 10.0])


def test_abs_yaw_deg():
    q = np.stack([yaw_quat(math.radians(a)) for a in (0.0, 30.0, -170.0, 180.0)])
    assert np.allclose(g.abs_yaw_deg(q), [0.0, 30.0, 170.0, 180.0], atol=1e-9)


# 2. pose interpolation
def test_interpolate_poses():
    ts = np.array([0, NS], np.int64)
    q = np.stack([yaw_quat(0.0), yaw_quat(math.pi / 2)])
    t = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    R, tt, ok = g.interpolate_poses(ts, q, t, np.array([NS // 2, 0, NS, -1, NS + 1], np.int64))
    assert ok.tolist() == [True, True, True, False, False]
    assert np.allclose(R[0], rz(math.pi / 4), atol=1e-12)
    assert np.allclose(tt[0], [5.0, 0, 0])
    assert np.allclose(R[2], rz(math.pi / 2), atol=1e-12)
    assert np.all(np.isnan(tt[3])) and np.all(np.isnan(R[4]))


# 3. pinhole projection
def test_in_image():
    fx, fy, cx, cy, W, H = INTR
    assert g.in_image(np.array([0.0, 0.0, 10.0]), *INTR)
    u0 = np.array([(0 - cx) * 10 / fx, 0.0, 10.0])          # u == 0 -> inside
    uW = np.array([(W - cx) * 10 / fx, 0.0, 10.0])          # u == W -> outside
    assert g.in_image(u0, *INTR) and not g.in_image(uW, *INTR)
    assert not g.in_image(np.array([0.0, 0.0, 0.0]), *INTR)
    assert not g.in_image(np.array([0.0, 0.0, -5.0]), *INTR)


# 4. corridor clipping
def test_corridor_basic_graze_outside_long_and_height():
    ce, cc = box(20, 0, 0.75, 4, 2, 1.5)
    r = g.object_in_corridor(ce, cc, COR, 0.0, R_EC, T_EC, INTR)
    assert r is not None and abs(r["d"] - 18.0) < 1e-9 and r["visible"]
    assert abs(r["h_lo"] - 0.5) < 1e-12 and abs(r["h_hi"] - 1.5) < 1e-12
    ce, cc = box(20, -2.5, 0.75, 4, 2, 1.5)                  # ego y in [-3.5, -1.5] -> X_C in [1.5, 3.5]
    r = g.object_in_corridor(ce, cc, COR, 0.0, R_EC, T_EC, INTR)
    assert r is not None and abs(r["d"] - 18.0) < 1e-9     # touching |X| = 1.5 counts (closed)
    ce, cc = box(20, -3.0, 0.75, 4, 2, 1.5)
    assert g.object_in_corridor(ce, cc, COR, 0.0, R_EC, T_EC, INTR) is None
    ce, cc = box(4.0, 0, 0.75, 6, 2, 1.5)                    # spans Z_C in [1, 7]
    r = g.object_in_corridor(ce, cc, COR, 0.0, R_EC, T_EC, INTR)
    assert r is not None and abs(r["d"] - 3.0) < 1e-9
    ce, cc = box(20, 0, 2.6, 4, 2, 0.8)                      # h in [2.2, 3.0]
    assert g.object_in_corridor(ce, cc, COR, 0.0, R_EC, T_EC, INTR) is None
    ce, cc = box(20, 0, 0.95, 4, 2, 1.5)                     # z_g shifts the ground: h in [0.0, 1.5] with z_g=0.2
    r = g.object_in_corridor(ce, cc, COR, 0.2, R_EC, T_EC, INTR)
    assert abs(r["h_lo"] - 0.5) < 1e-12 and abs(r["h_hi"] - 1.5) < 1e-12


def test_clip_polygon_rect():
    sq = np.array([[0.0, 0], [4, 0], [4, 4], [0, 4]])
    c = g.clip_polygon_rect(sq, 1, 2, -10, 10)
    assert np.isclose(c[:, 0].min(), 1) and np.isclose(c[:, 0].max(), 2) and np.isclose(c[:, 1].min(), 0)
    assert len(g.clip_polygon_rect(sq, 5, 6, 0, 1)) == 0
    assert np.allclose(g.polygon_centroid(sq), [2, 2])


# 5. height-aware visibility
def test_visibility_uses_height_band():
    intr = (1777.0, 1777.0, 775.0, 800.0, 1550, 1600)
    ce, cc = box(4.0, 0, 0.75, 2, 2, 1.5)                    # near face at Z_C = 3
    ground = g.cam_point_at_height(0.0, 3.0, 0.0, R_EC, T_EC)
    assert not g.in_image(ground, *intr)                      # the wheel contact is below the image
    r = g.object_in_corridor(ce, cc, COR, 0.0, R_EC, T_EC, intr)
    assert r is not None and r["visible"]
    assert np.allclose(g.cam_point_at_height(0.3, 7.0, 1.5, R_EC, T_EC), [0.3, 0.0, 7.0])


# 6. segmentation
def test_segment_ids():
    ts = (np.array([0.0, 0.1, 0.2, 0.4, 0.55, 0.7, 0.74]) * NS).astype(np.int64)
    assert g.segment_ids(ts, 0.05, 0.15).tolist() == [0, 0, 0, 1, 1, 1, 2]


# 7. local linear regression
def test_local_linear_slope():
    ts = (np.arange(12) * 0.1 * NS).astype(np.int64)
    t = ts * 1e-9
    seg = np.zeros(12, np.int64)
    assert np.allclose(g.local_linear_slope(ts, 3 * t + 1, seg, 5), 3.0, atol=1e-9)
    v0, a = 12.0, 3.0                                       # uniform deceleration
    y = v0 * t - 0.5 * a * t ** 2
    s = g.local_linear_slope(ts, y, seg, 5)
    for i in range(2, 10):                                  # centred windows: exact derivative at the centre
        assert abs(s[i] - (v0 - a * t[i])) < 1e-9
    for i in (0, 1, 10, 11):                                # shifted windows: derivative at the window centre
        c = min(max(i, 2), 9)
        assert abs(s[i] - (v0 - a * t[c])) < 1e-9
        assert abs(s[i] - (v0 - a * t[i])) <= a * 0.2 + 1e-9
    seg2 = np.array([0] * 6 + [1] * 6)
    y2 = np.where(seg2 == 0, 2 * t, 100 - 5 * t)
    s2 = g.local_linear_slope(ts, y2, seg2, 5)
    assert np.allclose(s2[:6], 2.0) and np.allclose(s2[6:], -5.0)  # never crosses the break
    s3 = g.local_linear_slope(ts[:4], t[:4], seg[:4], 5)
    assert np.all(np.isnan(s3))                               # segment shorter than the window
    assert g.local_linear_slope(ts, np.stack([t, -t], 1), seg, 3).shape == (12, 2)


# 8. turning counter-example: world-frame regression vs ego-frame regression
def test_turning_in_place_static_object():
    ts = (np.arange(11) * 0.1 * NS).astype(np.int64)
    w = 0.5                                                 # rad/s yaw rate, ego origin fixed in W
    p_w_obj = np.array([20.0, 0.0, 0.75])
    R_we = np.stack([rz(w * k * 0.1) for k in range(11)])
    p_e = np.einsum("nji,j->ni", R_we, p_w_obj)            # R_we^T p_w
    c_w = np.einsum("nij,j->ni", R_we, T_EC)
    r_w = np.einsum("nij,nj->ni", R_we, p_e) - c_w
    seg = np.zeros(11, np.int64)
    v_w = g.local_linear_slope(ts, r_w, seg, 5)
    a_w = np.einsum("nij,j->ni", R_we, R_EC[:, 2])
    ttc_w = g.ttc(np.full(11, 19.0), g.closing_speed(v_w, a_w))
    assert np.all(np.abs(v_w) < 1e-9)
    assert np.all(~np.isfinite(ttc_w[2:9]) | (ttc_w[2:9] > 1e6))
    v_e = g.local_linear_slope(ts, p_e - T_EC, seg, 5)
    ttc_e = g.ttc(np.full(11, 19.0), g.closing_speed(v_e, np.broadcast_to(R_EC[:, 2], (11, 3))))
    assert np.isfinite(ttc_e[5]) and ttc_e[5] < 100        # the ego-frame row fakes an approach


# 9. straight approach: TTC = d / v exactly
def test_straight_approach_static_and_moving():
    ts = (np.arange(11) * 0.1 * NS).astype(np.int64)
    t = ts * 1e-9
    ego_x = 10.0 * t
    for v_obj in (0.0, -4.0):
        obj_x = 50.0 + v_obj * t
        p_w = np.stack([obj_x, np.zeros(11), np.full(11, 0.75)], 1)
        c_w = np.stack([ego_x, np.zeros(11), np.full(11, 1.5)], 1)
        v_rel = g.local_linear_slope(ts, p_w - c_w, np.zeros(11, np.int64), 5)
        v_c = g.closing_speed(v_rel, np.tile([1.0, 0, 0], (11, 1)))
        d = obj_x - 2.0 - ego_x                                 # nearest face 2 m before the centre
        T = g.ttc(d, v_c)
        assert np.allclose(T, d / (10.0 - v_obj), atol=1e-9)
    assert g.ttc(np.array([5.0]), np.array([-1.0]))[0] == np.inf
    assert np.isnan(g.ttc(np.array([5.0]), np.array([np.nan]))[0])
    assert np.all(np.isnan(g.ttc(np.array([-2.0, 0.0]), np.array([10.0, 10.0]))))  # reference point behind camera


# 10. events
def test_extract_events():
    ts = (np.arange(10) * 0.1 * NS).astype(np.int64)
    q = np.zeros(10, bool)
    q[0:6] = True                                            # 0.0 .. 0.5 s -> duration 0.5 (inclusive)
    assert g.extract_events(ts, q, 0.25, 0.5) == [(0, 5)]
    q[5] = False                                             # 0.0 .. 0.4 s
    assert g.extract_events(ts, q, 0.25, 0.5) == []
    q = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0], bool)       # one missing frame: gap 0.2 s joins
    assert g.extract_events(ts, q, 0.25, 0.5) == [(0, 5)]
    assert g.extract_events(ts, q, 0.15, 0.5) == []
    q = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 1], bool)       # gap 0.3 s splits
    assert g.extract_events(ts, q, 0.25, 0.4) == [(5, 9)]
    assert g.bin_label(1.0, [2, 5]) == "<2" and g.bin_label(2.0, [2, 5]) == "2-5" and g.bin_label(5, [2, 5]) == ">=5"


# 11. input guard
def test_guard_refuses_val_test_sensors(tmp_path):
    for bad in ("val", "test", "sensors", "VAL"):
        with pytest.raises(PermissionError):
            av2_meta.check_allowed(tmp_path / bad / "x")
    assert av2_meta.check_allowed(tmp_path / "av2_sensor_train_meta" / "log") is not None
    (tmp_path / "val").mkdir()
    with pytest.raises(PermissionError):
        av2_meta.list_logs(tmp_path / "val")


def test_load_log_synthetic(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    d = tmp_path / "meta" / "log1"
    (d / "calibration").mkdir(parents=True)
    pd.DataFrame({"timestamp_ns": [1, 2], "track_uuid": ["a", "a"], "category": ["BUS", "BUS"],
                  "length_m": [1.0, 1.0], "width_m": [1.0, 1.0], "height_m": [1.0, 1.0], "qw": [1.0, 1.0],
                  "qx": [0.0, 0.0], "qy": [0.0, 0.0], "qz": [0.0, 0.0], "tx_m": [5.0, 5.0], "ty_m": [0.0, 0.0],
                  "tz_m": [0.5, 0.5], "num_interior_pts": [9, 9]}).to_feather(d / "annotations.feather")
    pd.DataFrame({"timestamp_ns": [2, 0], "qw": [1.0, 1.0], "qx": [0.0, 0.0], "qy": [0.0, 0.0], "qz": [0.0, 0.0],
                  "tx_m": [1.0, 0.0], "ty_m": [0.0, 0.0], "tz_m": [0.0, 0.0]}).to_feather(
        d / "city_SE3_egovehicle.feather")
    pd.DataFrame({"sensor_name": ["ring_front_center", "up_lidar"], "qw": [1.0, 1.0], "qx": [0.0, 0.0],
                  "qy": [0.0, 0.0], "qz": [0.0, 0.0], "tx_m": [1.6, 1.3], "ty_m": [0.0, 0.0],
                  "tz_m": [1.4, 1.6]}).to_feather(d / "calibration" / "egovehicle_SE3_sensor.feather")
    pd.DataFrame({"sensor_name": ["ring_front_center"], "fx_px": [1777.0], "fy_px": [1777.0], "cx_px": [775.0],
                  "cy_px": [1024.0], "k1": [0.0], "k2": [0.0], "k3": [0.0], "height_px": [2048],
                  "width_px": [1550]}).to_feather(d / "calibration" / "intrinsics.feather")
    m = av2_meta.load_log(tmp_path / "meta", "log1")
    assert m.pose_ts.tolist() == [0, 2]                      # sorted
    assert m.width == 1550 and m.height == 2048 and np.allclose(m.cam_t, [1.6, 0, 1.4])
    assert av2_meta.list_logs(tmp_path / "meta") == ["log1"]
