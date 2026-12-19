"""Unit tests of the Zp crop geometry (geometry/zp_crop.py) and labels (eval/zp_labels.py)."""

import math

import numpy as np
import pytest

from metric_grounding.data.kitti_calib import KittiCalib
from metric_grounding.data.oxts import FIELD_INDEX, OXTS_FIELDS
from metric_grounding.eval import x0_eval as xe
from metric_grounding.eval import zp_labels as zl
from metric_grounding.geometry import zp_crop as zc


# ------------------------------------------------------------------------------------------------ crop

@pytest.mark.parametrize("w,h,ow,oh", [(1936, 1216, 518, 336), (1242, 375, 518, 168), (1224, 370, 518, 168),
                                       (1241, 376, 518, 168)])
def test_crop_geometry_covers_and_centres(w, h, ow, oh):
    g = zc.crop_geometry(w, h, ow, oh)
    assert g.rw >= ow and g.rh >= oh
    assert abs(g.sx - g.sy) < 0.01                      # near-uniform resize
    assert 0 <= g.ox <= g.rw - ow and 0 <= g.oy <= g.rh - oh
    assert abs((g.rw - ow) - 2 * g.ox) <= 1 and abs((g.rh - oh) - 2 * g.oy) <= 1


def test_crop_intrinsics_project_consistently():
    g = zc.crop_geometry(1936, 1216, 518, 336)
    K = {"fx": 2181.5, "fy": 2181.5, "cx": 928.0, "cy": 615.0}
    Kc = zc.crop_intrinsics(K, g)
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-10, 10, 50), rng.uniform(-2, 3, 50), rng.uniform(5, 60, 50)]
    u = K["fx"] * X[:, 0] / X[:, 2] + K["cx"]
    v = K["fy"] * X[:, 1] / X[:, 2] + K["cy"]
    uc, vc = g.to_crop(u, v)
    np.testing.assert_allclose(uc, Kc["fx"] * X[:, 0] / X[:, 2] + Kc["cx"], atol=1e-9)
    np.testing.assert_allclose(vc, Kc["fy"] * X[:, 1] / X[:, 2] + Kc["cy"], atol=1e-9)


def test_to_canvas_roundtrip_and_nan_outside():
    g = zc.crop_geometry(200, 100, 64, 48)
    # a map that is affine in the original coordinates is reproduced exactly inside the crop
    vv, uu = np.mgrid[0:g.out_h, 0:g.out_w].astype(np.float64)
    u_orig = (uu + g.ox + 0.5) / g.sx - 0.5
    v_orig = (vv + g.oy + 0.5) / g.sy - 0.5
    small = (3.0 + 0.01 * u_orig + 0.02 * v_orig).astype(np.float64)
    canvas = zc.to_canvas(small, g)
    assert canvas.shape == (100, 200)
    V, U = np.mgrid[0:100, 0:200]
    ok = np.isfinite(canvas)
    np.testing.assert_allclose(canvas[ok], (3.0 + 0.01 * U + 0.02 * V)[ok], atol=1e-4)
    u_lo, v_lo, u_hi, v_hi = g.box()
    assert np.all(~ok[:, :int(math.floor(u_lo)) - 1])   # columns left of the crop box are NaN
    assert np.all(~ok[:, int(math.ceil(u_hi)) + 1:])
    assert ok[50, 100]


def test_to_canvas_nan_corners_propagate():
    g = zc.crop_geometry(64, 48, 64, 48)
    small = np.ones((48, 64))
    small[10, 10] = np.nan
    c = zc.to_canvas(small, g)
    assert np.isnan(c[10, 10]) and np.isfinite(c[30, 30])


def test_crop_image_shape():
    g = zc.crop_geometry(1242, 375, 518, 168)
    img = np.zeros((375, 1242, 3), np.uint8)
    assert zc.crop_image(img, g).shape == (168, 518, 3)


# ------------------------------------------------------------------------------------------------ poses

def _oxts(lat, lon, alt, roll, pitch, yaw):
    p = np.zeros((len(lat), len(OXTS_FIELDS)))
    for k, v in (("lat", lat), ("lon", lon), ("alt", alt), ("roll", roll), ("pitch", pitch), ("yaw", yaw)):
        p[:, FIELD_INDEX[k]] = v
    return p


def _calib():
    # rectified-like KITTI calibration (09_26 cam_to_cam / velo_to_cam values, rounded)
    P = np.array([[721.5377, 0, 609.5593, 44.85728], [0, 721.5377, 172.854, 0.2163791], [0, 0, 1, 0.002745884]])
    R_rect = np.array([[0.9999239, 0.00983776, -0.007445048], [-0.009869795, 0.9999421, -0.004278459],
                       [0.007402527, 0.004351614, 0.9999631]])
    R_v = np.array([[7.533745e-03, -9.999714e-01, -6.166020e-04], [1.480249e-02, 7.280733e-04, -9.998902e-01],
                    [9.998621e-01, 7.523790e-03, 1.480755e-02]])
    T_v = np.array([-4.069766e-03, -7.631618e-02, -2.717806e-01])
    return KittiCalib(P_rect_02=P, R_rect_00=R_rect, R_velo_to_cam=R_v, T_velo_to_cam=T_v)


T_VELO_IMU = zl.homogeneous(np.array([[9.999976e-01, 7.553071e-04, -2.035826e-03],
                                      [-7.854027e-04, 9.998898e-01, -1.482298e-02],
                                      [2.024406e-03, 1.482454e-02, 9.998881e-01]]),
                            [-8.086759e-01, 3.195559e-01, -7.997231e-01])


def test_cam2_from_imu_matches_velo_projection():
    calib = _calib()
    T = zl.kitti_cam2_from_imu(calib, T_VELO_IMU)
    rng = np.random.default_rng(1)
    X_imu = rng.normal(size=(20, 3)) * 10
    X_velo = X_imu @ T_VELO_IMU[:3, :3].T + T_VELO_IMU[:3, 3]
    ref = xe.kitti_velo_to_cam2(X_velo, calib)
    got = X_imu @ T[:3, :3].T + T[:3, 3]
    np.testing.assert_allclose(got, ref, atol=1e-9)


def test_forward_motion_older_frame_at_negative_z():
    """Vehicle drives north-east along its x (IMU forward) axis; latest frame as reference."""
    calib = _calib()
    yaw = math.radians(30.0)
    # 10 m along the heading: east = 10 cos(yaw), north = 10 sin(yaw) (devkit Mercator at the equator ~ metres)
    lat0, lon0 = 0.0, 0.0
    r = 6378137.0
    dlon = math.degrees(10 * math.cos(yaw) / r)
    dlat = math.degrees(10 * math.sin(yaw) / r)
    pk = _oxts([lat0, lat0 + dlat], [lon0, lon0 + dlon], [0, 0], [0, 0], [0, 0], [yaw, yaw])
    T = zl.kitti_world_cam2(pk, calib, T_VELO_IMU)
    rel = zl.relative_pose(T[1], T[0])          # older frame 0 in the frame of the latest frame 1
    t = rel[:3, 3]
    assert t[2] < -9.5 and abs(t[0]) < 0.5 and abs(t[1]) < 0.5
    assert zl.rotation_error_deg(rel[:3, :3], np.eye(3)) < 1e-6


def test_oxts_roundtrip_relative_pose():
    rng = np.random.default_rng(2)
    n = 5
    pk = _oxts(48.98 + rng.normal(0, 1e-4, n), 8.39 + rng.normal(0, 1e-4, n), 110 + rng.normal(0, 0.2, n),
               rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), rng.uniform(-3, 3, n))
    T = zl.kitti_world_cam2(pk, _calib(), T_VELO_IMU)
    for i in range(n):
        for j in range(n):
            a, b = zl.relative_pose(T[i], T[j]), zl.relative_pose(T[j], T[i])
            np.testing.assert_allclose(a @ b, np.eye(4), atol=1e-6)
    # composition order: T_ref_j = T_ref_k T_k_j
    np.testing.assert_allclose(zl.relative_pose(T[0], T[2]), zl.relative_pose(T[0], T[1]) @ zl.relative_pose(T[1], T[2]),
                               atol=1e-6)


def test_oxts_devkit_rotation_order():
    pk = _oxts([0.0], [0.0], [0.0], [0.1], [0.2], [0.3])
    R = zl.oxts_world_imu(pk)[0, :3, :3]
    np.testing.assert_allclose(R, zl.rot_z(0.3) @ zl.rot_y(0.2) @ zl.rot_x(0.1), atol=1e-12)


def test_pose_errors():
    R = zl.rot_y(math.radians(2.0))
    assert zl.rotation_error_deg(R, np.eye(3)) == pytest.approx(2.0, abs=1e-9)
    assert zl.translation_direction_error_deg([1, 0, 0], [0, 0, 5], 2.0) == pytest.approx(90.0)
    assert math.isnan(zl.translation_direction_error_deg([1, 0, 0], [0, 0, 1.9], 2.0))
    assert zl.translation_direction_error_deg([0, 0, -1], [0, 0, -3], 2.0) == pytest.approx(0.0, abs=1e-6)
    pred = [zl.homogeneous(np.eye(3), [0, 0, -1.0]), zl.homogeneous(R, [0, 0.1, -2.0])]
    gt = [zl.homogeneous(np.eye(3), [0, 0, -1.5]), zl.homogeneous(np.eye(3), [0, 0, -3.0])]
    e = zl.window_pose_errors(pred, gt, 2.0)
    assert e["e_R_max_deg"] == pytest.approx(2.0, abs=1e-9)
    assert e["n_t_evaluable"] == 1
    assert e["e_t_max_deg"] == pytest.approx(math.degrees(math.atan2(0.1, 2.0)), abs=1e-9)


def test_pose_error_collapse_and_nonfinite():
    # vehicle moved but predicted translation collapsed to zero: evaluable, 180 degrees (failure)
    assert zl.translation_direction_error_deg([0, 0, 0], [0, 0, -3.0], 2.0) == 180.0
    assert zl.translation_direction_error_deg([np.nan, 0, 0], [0, 0, -3.0], 2.0) == 180.0
    # vehicle did not move enough, or GT not finite: not evaluable
    assert math.isnan(zl.translation_direction_error_deg([0, 0, 0], [0, 0, -1.0], 2.0))
    assert math.isnan(zl.translation_direction_error_deg([0, 0, -1], [np.nan, 0, -3.0], 2.0))
    assert math.isnan(zl.rotation_error_deg(np.full((3, 3), np.nan), np.eye(3)))
    pred = [zl.homogeneous(np.eye(3), [0, 0, 0.0]), zl.homogeneous(np.eye(3), [0, 0, -1.0])]
    gt = [zl.homogeneous(np.eye(3), [0, 0, -2.5]), zl.homogeneous(np.eye(3), [0, 0, -1.0])]
    e = zl.window_pose_errors(pred, gt, 2.0)
    assert e["n_t_evaluable"] == 1 and e["e_t_max_deg"] == 180.0
    bad = [np.full((4, 4), np.nan), pred[1]]
    assert zl.window_pose_errors(bad, gt, 2.0)["e_R_max_deg"] == 180.0
    with pytest.raises(ValueError):
        zl.window_pose_errors(pred, [np.full((4, 4), np.nan), gt[1]], 2.0)


def test_quaternion_matrix():
    a = 0.7
    q = (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)
    np.testing.assert_allclose(zl.quat_wxyz_to_matrix(q), zl.rot_y(a), atol=1e-12)


# ------------------------------------------------------------------------------------------------ depth labels

def test_window_scale_and_structure():
    rng = np.random.default_rng(3)
    gts = [rng.uniform(2, 70, (40, 60)) for _ in range(3)]
    preds = [g / 1.25 for g in gts]
    gts[0][:5] = np.nan
    s = zl.window_scale(preds, gts)
    assert s == pytest.approx(1.25, rel=1e-9)
    st = zl.window_structure_absrel(preds, gts, s)
    assert st["abs_rel"] == pytest.approx(0.0, abs=1e-12) and st["n_frames"] == 3
    # one frame off by 10 % in scale: window AbsRel counts the inconsistency
    preds2 = [preds[0], preds[1], preds[2] * 1.1]
    s2 = zl.window_scale(preds2, gts)
    st2 = zl.window_structure_absrel(preds2, gts, s2)
    assert st2["abs_rel"] > 0.02


def test_window_scale_min_pixels():
    g = np.full((5, 5), 10.0)
    assert math.isnan(zl.window_scale([g], [g], min_pixels=50))


def test_window_median_and_anchor_terms():
    assert zl.window_median([1.0, 2.0, float("nan"), 3.0, 4.0], 4) == pytest.approx(2.5)
    assert math.isnan(zl.window_median([1.0, 2.0, 3.0], 4))
    t = zl.anchor_terms(H_cal=1.5, c_fm=1.2, c_lidar=1.44, s_star=1.1)
    assert t["log_anchor_err"] == pytest.approx(t["log_dataset_const"] - t["log_geom_bias"], abs=1e-12)
    assert math.isnan(zl.anchor_terms(1.5, float("nan"), 1.4, 1.0)["log_geom_bias"])


def test_fm_road_height_crop_canvas_chain():
    """Per-frame c_FM through the Zp chain: depth at crop resolution (crop intrinsics) -> to_canvas (original size,
    NaN outside the crop box) -> fm_road_plane with the original road mask and original intrinsics."""
    from metric_grounding.verify import x0_corridor as xc

    W, H = 400, 200
    intr = {"fx": 300.0, "fy": 300.0, "cx": 199.5, "cy": 90.0}
    g = zc.crop_geometry(W, H, 128, 80)                   # s = 0.4: 160 x 80, 16 columns cut on each side
    assert g.ox == 16 and g.oy == 0
    kc = zc.crop_intrinsics(intr, g)
    n, c = xc.plane_from_pitch_roll(math.radians(2.0), math.radians(0.5), 1.5)
    vv, uu = np.mgrid[0:g.out_h, 0:g.out_w]
    small = xc.ray_plane_depth(uu.ravel().astype(float), vv.ravel().astype(float), kc, n, c).reshape(g.out_h, g.out_w)
    canvas = zc.to_canvas(small, g)
    assert canvas.shape == (H, W)
    assert np.all(np.isnan(canvas[:, :35])) and np.all(np.isnan(canvas[:, -35:]))     # outside the crop box
    V, U = np.mgrid[0:H, 0:W]
    z_true = xc.ray_plane_depth(U.ravel().astype(float), V.ravel().astype(float), intr, n, c).reshape(H, W)
    road = np.isfinite(z_true) & (V > 110)                # original-resolution road mask, also outside the crop
    inside = road & np.isfinite(canvas)
    assert inside.sum() < road.sum()
    np.testing.assert_allclose(canvas[inside], z_true[inside], rtol=0.02)   # bilinear of Z on a plane: small bias
    res = xc.fm_road_plane(canvas, road, intr, 500, 200, 0, "syn/0", 1)
    assert res["valid"] == 1 and res["n_pixels"] == int(road.sum())
    assert res["c"] == pytest.approx(1.5, rel=5e-3)
    assert float(np.degrees(np.arccos(abs(float(np.dot(res["n"], n)))))) < 0.3
