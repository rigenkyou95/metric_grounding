"""Unit tests for X0 (plan docs/x0/x0_precheck_plan.md v3, Section 8)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metric_grounding.data.ddad import camera_geometry  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.geometry.plane import depth_on_plane, plane_vector, rays_from_pixels  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

H_CAM = 1.65
FX = FY = 700.0
IMG_H, IMG_W = 400, 400
FLAT = (np.array([0.0, 1.0, 0.0]), H_CAM)


def ground_row(cy, z):
    return cy + FY * H_CAM / z


def scene(z_obs, cy, cols=(180, 220), top_h=1.5, z_paint=None, road_below=True):
    """Flat road (pitch 0) and a fronto-parallel obstacle at z_obs standing on it (h = 0 .. top_h).
    ``z_paint``: depth written into the obstacle pixels (FM error); the road gets its true depth.
    Returns depth, road mask and intrinsics."""
    intr = {"fx": FX, "fy": FY, "cx": IMG_W / 2.0, "cy": cy}
    v = np.arange(IMG_H, dtype=np.float64)[:, None] * np.ones((1, IMG_W))
    depth = np.full((IMG_H, IMG_W), 1000.0)
    below = v > cy + 1e-9
    road_z = np.where(below, FY * H_CAM / np.maximum(v - cy, 1e-9), np.inf)
    road = below & (road_z <= 200.0)
    depth[road] = road_z[road]
    vg = ground_row(cy, z_obs)                         # pixel edge of the contact
    vt = cy + FY * (H_CAM - top_h) / z_obs
    rows = (v > vt) & (v < vg)
    cmask = np.zeros_like(rows)
    cmask[:, cols[0]:cols[1]] = True
    obs = rows & cmask
    depth[obs] = z_obs if z_paint is None else z_paint
    road = road & ~obs
    if not road_below:
        road[:, cols[0]:cols[1]] = False
    return depth, road, intr


def near_and_contact(depth, road, intr, fm_plane=FLAT, indep=FLAT, k=3, rule="v4"):
    cor, sup = xc.Corridor(), xc.Support()
    near = xc.fm_near(depth, intr, fm_plane, cor, sup)
    scan = xc.contact_scan(near["rows"], near["cols"], depth, road, near["d_hat"], intr["fy"], k, rule=rule)
    sig = xc.contact_signal(scan, near["d_hat"], intr, indep, fm_plane)
    return near, scan, sig


# ------------------------------------------------------------------------------------------- corridor

def test_corridor_bounds_inclusive():
    cor = xc.Corridor()
    X = np.array([[1.5, 0, 3.0], [-1.5, 0, 60.0], [1.5001, 0, 10], [0, 0, 2.999], [0, 0, 60.001], [0, 0, 10]])
    h = np.array([0.5, 2.0, 1.0, 1.0, 1.0, 0.4999])
    assert xc.in_corridor(X, h, cor).tolist() == [True, True, False, False, False, False]


def test_heights_with_roll():
    n, c = xc.plane_from_pitch_roll(0.0, math.radians(5.0), 1.6)
    X = np.array([[1.0, 2.0, 10.0]])
    assert abs(xc.heights_above_plane(X, n, c)[0] - (1.6 - n @ X[0])) < 1e-12
    on_plane = n * 1.6                         # the foot point of the camera
    assert abs(xc.heights_above_plane(on_plane[None], n, c)[0]) < 1e-12


def test_ddad_calibration_normal_matches_extrinsic():
    # n from camera_geometry's pitch / roll equals the vehicle ground normal in the camera frame (DDAD-size angles)
    from scipy.spatial.transform import Rotation as Rot
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    for p, r in [(0.53, -0.34), (1.0, 0.8), (-0.5, -1.0)]:
        R = Rot.from_euler("y", math.radians(p)).as_matrix() @ Rot.from_euler("x", math.radians(r)).as_matrix() @ base
        T = np.eye(4)
        T[:3, :3] = R
        T[2, 3] = 1.5
        g = camera_geometry(T)
        n, c = xc.plane_from_pitch_roll(math.radians(g["pitch_deg"]), math.radians(g["roll_deg"]), g["height_m"])
        assert np.max(np.abs(n - R.T @ np.array([0, 0, -1.0]))) < 1e-5 and c == 1.5


# ------------------------------------------------------------------------------------------- near distance

def test_block_support():
    sup = xc.Support()
    r, c = np.array([0, 50, 100]), np.array([0, 50, 100])
    assert xc.block_support(r, c, sup) == 0                  # isolated flying pixels
    line_r = np.arange(0, 200)
    assert xc.block_support(line_r, np.full(200, 33), sup) >= 3   # 1-px vertical line: 4 px per block ...
    thin = np.arange(0, 200, 2)                               # ... but a sparse one is not
    assert xc.block_support(thin, np.full(thin.size, 33), sup) == 0
    rr, cc = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    assert xc.block_support(rr.ravel(), cc.ravel(), sup) == 9


def test_robust_near_ignores_flying_pixels_and_sparse_edges():
    cor, sup = xc.Corridor(), xc.Support()
    rr, cc = np.meshgrid(np.arange(100, 120), np.arange(100, 130), indexing="ij")
    z = [np.full(rr.size, 20.2)]
    rows, cols = [rr.ravel()], [cc.ravel()]
    z.append(np.array([8.0, 8.1, 8.2]))                       # flying pixels
    rows.append(np.array([10, 40, 70]))
    cols.append(np.array([10, 40, 70]))
    e = np.arange(0, 300, 3)                                  # sparse edge smear at 15 m (1 px every 3 rows)
    z.append(np.full(e.size, 15.0))
    rows.append(e)
    cols.append(np.full(e.size, 300))
    z, rows, cols = np.concatenate(z), np.concatenate(rows), np.concatenate(cols)
    d, mem = xc.robust_near(z, rows, cols, cor, sup, "fm", 400 * 400)
    assert d == pytest.approx(20.2) and mem.sum() == rr.size
    d1, _ = xc.robust_near(z, rows, cols, xc.Corridor(bin_m=1.0), sup, "fm", 400 * 400)
    assert d1 == pytest.approx(20.2)
    d0, m0 = xc.robust_near(z[-e.size:], rows[-e.size:], cols[-e.size:], cor, sup, "fm", 400 * 400)
    assert math.isnan(d0) and not m0.any()


def test_robust_near_lidar_support():
    cor, sup = xc.Corridor(), xc.Support()
    z = np.array([10.0, 10.1, 10.2, 10.3, 25.0, 25.1, 25.2, 25.3, 25.4])
    rows = np.array([1, 2, 3, 4, 1, 2, 3, 4, 5])
    cols = np.zeros(9, dtype=int)
    d, mem = xc.robust_near(z, rows, cols, cor, sup, "lidar")
    assert d == pytest.approx(25.2) and mem.sum() == 5          # 4 points at 10 m are not enough
    rows_dup = np.array([1, 2, 3, 4, 1, 1, 1, 1, 1])             # 5 points but 1 distinct pixel at 25 m
    d2, _ = xc.robust_near(z, rows_dup, cols, cor, sup, "lidar")
    assert math.isnan(d2)


# ------------------------------------------------------------------------------------------- contact

@pytest.mark.parametrize("z_true", [10.0, 35.0])
def test_contact_recovers_true_distance(z_true):
    cy = 300.5 - FY * H_CAM / z_true                          # the contact lies on the pixel edge 300.5
    depth, road, intr = scene(z_true, cy)
    near, scan, sig = near_and_contact(depth, road, intr)
    assert near["d_hat"] == pytest.approx(z_true, abs=1e-12)
    assert scan["counts"]["contact"] == len(scan["u"]) >= 5
    assert sig["v_contact"] == pytest.approx(300.5, abs=1e-12)
    assert abs(sig["d_contact"] / z_true - 1.0) < 1e-9
    assert abs(sig["S_int"]) < 1e-9 and abs(sig["S_c"]) < 1e-9 and abs(sig["S_plane"]) < 1e-9


def test_contact_positive_s_int_not_abstained():
    z_true, z_fm = 20.0, 26.0
    cy = 300.5 - FY * H_CAM / z_true
    depth, road, intr = scene(z_true, cy, cols=(190, 215), z_paint=z_fm)   # 1.25 m wide in truth
    near, scan, sig = near_and_contact(depth, road, intr)
    assert near["d_hat"] == pytest.approx(z_fm)
    assert scan["counts"]["contact"] >= 5
    assert sig["S_c"] == pytest.approx(math.log(1.3), abs=1e-9)
    assert sig["S_int"] == pytest.approx(math.log(1.3), abs=1e-9)
    assert abs(sig["S_plane"]) < 1e-9


def test_contact_occluded_v3_control_only():
    z_true = 20.0
    cy = 300.5 - FY * H_CAM / z_true
    depth, road, intr = scene(z_true, cy)
    depth[301:320, 200:220] = 18.5                            # nearer non-road pixels below (h < 0.5 m: not in corridor)
    road[301:320, 200:220] = False
    _, scan3, _ = near_and_contact(depth, road, intr, rule="v3")
    assert scan3["counts"]["occluded"] == 20 and scan3["counts"]["contact"] == 20
    _, scan4, _ = near_and_contact(depth, road, intr)          # v4: non-road pixels are skipped
    assert scan4["counts"]["occluded"] == 0 and scan4["counts"]["contact"] == 40
    g_in, g_out = scan4["gap"][scan4["u"] >= 200], scan4["gap"][scan4["u"] < 200]
    assert np.all(g_in == g_out[0] + 19) and np.all(g_out == g_out[0])   # 19 extra non-road rows skipped
    assert np.all(scan4["v_c"][scan4["u"] >= 200] == 319.5)


def test_contact_mask_margin_ramp():
    """Smoke-run case (KITTI 0005/0000000010): the road mask starts some rows below the obstacle and the FM depth
    in the gap ramps down to the road. v3 stops at tau_occ (occluded); v4 skips to the mask edge."""
    z_true, z_fm = 20.0, 24.0
    cy = 300.5 - FY * H_CAM / z_true
    depth, road, intr = scene(z_true, cy, cols=(180, 220), z_paint=z_fm)
    road[301:315, 180:220] = False                            # 14-row mask margin below the car
    ramp = np.linspace(z_fm, depth[315, 200], 16)[1:-1]       # FM depth ramps from the car to the road
    depth[301:315, 180:220] = ramp[:, None]
    _, s3, sig3 = near_and_contact(depth, road, intr, rule="v3")
    assert s3["counts"]["occluded"] == 40 and math.isnan(sig3["S_c"])
    _, s4, sig4 = near_and_contact(depth, road, intr)
    assert s4["counts"]["contact"] == 40 and np.all(s4["gap"] == s4["gap"][0]) and s4["gap"][0] > 14
    assert np.all(s4["v_c"] == 314.5)
    d_edge = FY * H_CAM / (314.5 - cy)                        # independent plane at the mask edge
    assert sig4["S_c"] == pytest.approx(math.log(z_fm / d_edge), abs=1e-9) and sig4["S_c"] > math.log(z_fm / z_true)


def test_contact_no_road_below():
    z_true = 20.0
    cy = 300.5 - FY * H_CAM / z_true
    depth2, road2, intr = scene(z_true, cy, road_below=False)
    depth2[301:, 180:220] = 20.0                              # no road below: the obstacle "continues"
    for rule in ("v4", "v3"):
        _, scan2, sig2 = near_and_contact(depth2, road2, intr, rule=rule)
        assert scan2["counts"]["contact"] == 0
        assert scan2["counts"]["scan_limit"] + scan2["counts"]["image_bottom"] == len(scan2["u"])
        assert math.isnan(sig2["S_c"])
    assert scan2["dv_max"] == math.ceil(FY * 1.5 / 20.0) + 3      # the h_skip guard bounds the scan


def test_contact_road_run_short_and_min_columns():
    z_true = 20.0
    cy = 300.5 - FY * H_CAM / z_true
    depth, road, intr = scene(z_true, cy)
    road[302:, 180:220] = False                               # only one road row, then non-road
    depth[302:, 180:220] = 15.0                               # h < 0.5 m: stays out of the corridor
    _, scan, sig = near_and_contact(depth, road, intr)
    assert scan["counts"]["road_run_short"] == 40 and math.isnan(sig["S_c"])
    depth3, road3, _ = scene(z_true, cy, cols=(198, 202))     # 4 columns only
    cor, sup = xc.Corridor(), xc.Support(a_min_fraction=1e-6, min_blocks=1)
    near = xc.fm_near(depth3, intr, FLAT, cor, sup)
    scan3 = xc.contact_scan(near["rows"], near["cols"], depth3, road3, near["d_hat"], FY, 3)
    sig3 = xc.contact_signal(scan3, near["d_hat"], intr, FLAT, FLAT)
    assert scan3["counts"]["contact"] == 4 and sig3["n_contact_columns"] == 4 and math.isnan(sig3["S_c"])


# ------------------------------------------------------------------------------------------- d_contact

def test_ray_plane_depth_matches_formulas():
    intr = {"fx": 720.0, "fy": 721.0, "cx": 610.0, "cy": 172.0}
    u = np.array([300.0, 610.0, 900.0])
    v = np.array([250.0, 300.0, 360.0])
    for phi in (0.0, math.radians(1.0), math.radians(-0.7)):
        n, c = xc.plane_from_pitch_roll(phi, 0.0, H_CAM)
        z = xc.ray_plane_depth(u, v, intr, n, c)
        alpha = np.arctan((v - intr["cy"]) / intr["fy"])
        z_geo = H_CAM * np.cos(alpha) / np.sin(phi + alpha)
        assert np.max(np.abs(z / z_geo - 1)) < 1e-12
    phi, psi = math.radians(0.8), math.radians(2.0)
    n, c = xc.plane_from_pitch_roll(phi, psi, H_CAM)
    z = xc.ray_plane_depth(u, v, intr, n, c)
    ref = depth_on_plane(plane_vector(phi, psi, H_CAM), rays_from_pixels(u, v, **intr))
    assert np.max(np.abs(z / ref - 1)) < 1e-12
    near_horizon = xc.ray_plane_depth(np.array([610.0]), np.array([172.0 + 721.0 * math.tan(math.radians(0.4))]),
                                      intr, *xc.plane_from_pitch_roll(0.0, 0.0, H_CAM))
    assert math.isnan(near_horizon[0])


# ------------------------------------------------------------------------------------------- expansion

def test_fit_affine_irls_outliers():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 100, size=(200, 2))
    A = np.array([[1 / 1.1, 0.01], [-0.02, 1 / 1.1]])
    q = p @ A.T + np.array([3.0, -2.0])
    q[:20] += rng.uniform(20, 40, size=(20, 2))               # 10 % outliers
    A_hat, _ = xc.fit_affine_irls(p, q)
    e = 1 / math.sqrt(np.linalg.det(A_hat))
    assert abs(e / (1 / math.sqrt(np.linalg.det(A))) - 1) < 0.01


def test_expansion_signal_sign():
    Hh, Ww, s = 120, 160, 1.1
    c = np.array([80.0, 60.0])
    vv, uu = np.mgrid[0:Hh, 0:Ww].astype(np.float64)
    q_u, q_v = c[0] + (uu - c[0]) / s, c[1] + (vv - c[1]) / s
    flow_ts = np.stack([q_u - uu, q_v - vv], -1)               # t -> t-1: object larger at t
    flow_st = np.stack([(c[0] + s * (uu - c[0])) - uu, (c[1] + s * (vv - c[1])) - vv], -1)
    depth_s = np.full((Hh, Ww), 22.0)                         # true Z_{t-1} = 22, Z_t = 20
    depth_t = np.full((Hh, Ww), 22.0)                         # FM overestimates frame t by 10 %
    rows, cols = np.mgrid[40:80, 60:100]
    out = xc.expansion_signal(rows.ravel(), cols.ravel(), flow_ts, flow_st, depth_t, depth_s)
    assert out["log_e_hat"] == pytest.approx(math.log(1.1), abs=1e-9)
    assert out["S_exp"] == pytest.approx(math.log(1.1), abs=1e-9)
    delta_t = math.log(22.0 / 20.0) - math.log(22.0 / 22.0)   # Delta_t of plan 7
    assert out["S_exp"] * delta_t > 0


# ------------------------------------------------------------------------------------------- statistics

def test_within_group_auroc_hand():
    score = [0.9, 0.1, 0.5, 0.5, 0.3, 0.8, 0.2]
    label = [1, 0, 1, 0, 0, 1, 1]
    group = ["a", "a", "a", "a", "b", "c", "c"]
    r = xc.within_group_auroc(score, label, group)
    # group a: pos {0.9, 0.5}, neg {0.1, 0.5}: 0.9 > both (2), 0.5 > 0.1 (1) and ties 0.5 (0.5) -> 3.5 / 4
    # group b: no positive; group c: no negative
    assert r["auroc"] == pytest.approx(3.5 / 4) and r["pairs"] == 4 and r["groups"] == 1 and r["positives"] == 4


def test_classify_overestimate_lateral():
    cor = xc.Corridor()
    X_gt = np.array([[x, H_CAM - 1.0, 20.0] for x in np.linspace(1.2, 1.4, 10)])
    res = xe.classify_overestimate(X_gt * 1.3, FLAT, cor)      # scale 1.3: |X| 1.56-1.82 m
    assert res["class"] == "lateral_out" and res["f_in"] == 0.0
    res2 = xe.classify_overestimate(X_gt * np.array([1.0, 1.0, 1.3]), FLAT, cor)
    assert res2["class"] == "in_corridor_far"
    X_v = np.array([[0.0, H_CAM - 0.55, 20.0]] * 10)           # h 0.55 m; scaled by 1.3 -> h = 0.935 - 0.495 < 0.5
    assert xe.classify_overestimate(X_v * 1.3, FLAT, cor)["class"] == "vertical_out"
    assert xe.classify_overestimate(X_v[:3], FLAT, cor)["class"] == "other"


def test_conformal_missed_frames_count_as_violations():
    cal = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16,
           0.17, 0.18, math.inf]
    q = xe.conformal_q(cal, 0.10)                             # rank ceil(21 * 0.9) = 19 -> 0.18
    assert q == pytest.approx(0.18)
    res = xe.conformal_eval(cal, [0.0, 0.2, math.inf], 0.10)
    assert res["violation"] == pytest.approx(2 / 3)
    assert math.isinf(xe.conformal_q(cal, 0.01))
    res_inf = xe.conformal_eval(cal, [0.0, math.inf], 0.01)
    assert res_inf["violation"] == pytest.approx(0.5) and math.isnan(res_inf["conservativeness"])


def test_verdicts():
    assert xe.a_verdict({"ddad": 0.03, "kitti": 0.12}) == "pass"
    assert xe.a_verdict({"ddad": 0.03, "kitti": 0.04}) == "fail"
    assert xe.a_verdict({"ddad": 0.03, "kitti": 0.07}) == "partial"
    ok = {"auroc": 0.70, "auroc_s1": 0.60, "positives": 40, "groups": 5}
    close = {"auroc": 0.70, "auroc_s1": 0.68, "positives": 40, "groups": 5}
    low = {"auroc": 0.60, "auroc_s1": 0.50, "positives": 40, "groups": 5}
    few = {"auroc": 0.80, "auroc_s1": 0.50, "positives": 10, "groups": 5}
    assert xe.b_verdict({"d": ok, "k": ok}) == "pass"
    assert xe.b_verdict({"d": ok, "k": close}) == "partial"
    assert xe.b_verdict({"d": ok, "k": low}) == "fail"
    assert xe.b_verdict({"d": ok, "k": few}) == "undetermined"
    assert xe.b_verdict({"d": low, "k": few}) == "fail"


# ------------------------------------------------------------------------------------------- decomposition

def test_decomposition_and_s_plane_equals_minus_log_f1_s():
    z_true, s_fm = 20.0, 0.8                                   # FM plane: same normal, c = H / s_fm -> f1_s = s_fm
    cy = 300.5 - FY * H_CAM / z_true
    depth, road, intr = scene(z_true, cy, z_paint=23.0)
    fm_plane = (np.array([0.0, 1.0, 0.0]), H_CAM / s_fm)
    cor, sup = xc.Corridor(), xc.Support()
    near = xc.fm_near(depth, intr, FLAT, cor, sup)           # corridor on the true plane (the FM plane is a row only)
    scan = xc.contact_scan(near["rows"], near["cols"], depth, road, near["d_hat"], FY, 3)
    sig = xc.contact_signal(scan, near["d_hat"], intr, FLAT, fm_plane)
    assert abs(sig["S_c"] - (sig["S_int"] + sig["S_plane"])) < 1e-12
    f1_s = H_CAM / fm_plane[1]
    assert sig["S_plane"] == pytest.approx(-math.log(f1_s), abs=1e-12)
    assert sig["S_c"] == pytest.approx(math.log(23.0 / 20.0), abs=1e-9)


def test_fm_road_plane_recovers_scaled_plane():
    cy = 180.0
    depth, road, intr = scene(20.0, cy)
    res = xc.fm_road_plane(depth * 1.25, road, intr, 2000, 300, 0, "t/0", 3)
    assert res["valid"] == 1
    assert np.max(np.abs(res["n"] - np.array([0.0, 1.0, 0.0]))) < 1e-9
    assert res["c"] == pytest.approx(1.25 * H_CAM, rel=1e-9)


# ------------------------------------------------------------------------------------------- evaluation side

def test_kitti_velo_to_cam2_matches_projection():
    from metric_grounding.data.kitti_calib import KittiCalib
    rng = np.random.default_rng(1)
    R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    calib = KittiCalib(P_rect_02=np.array([[721.5, 0, 609.6, 44.86], [0, 721.5, 172.9, 0.216], [0, 0, 1, 0.00274]]),
                       R_rect_00=np.array([[0.9999, 0.0098, -0.0074], [-0.0099, 0.9999, -0.0043], [0.0074, 0.0044, 1.0]]),
                       R_velo_to_cam=R, T_velo_to_cam=np.array([-0.004, -0.076, -0.272]))
    velo = np.hstack([rng.uniform([5, -10, -2], [60, 10, 2], size=(50, 3)), np.ones((50, 1))])
    X2 = xe.kitti_velo_to_cam2(velo, calib)
    uvw = (calib.P_rect_02 @ calib.R_rect_00_h @ calib.Tr_velo_to_cam_h @ velo.T).T
    K = calib.P_rect_02[:, :3]
    proj = (K @ X2.T).T
    np.testing.assert_allclose(proj[:, :2] / proj[:, 2:], uvw[:, :2] / uvw[:, 2:], rtol=0, atol=1e-9)
    np.testing.assert_allclose(X2[:, 2], uvw[:, 2], rtol=0, atol=1e-12)


def test_lidar_near_and_plane():
    intr = {"fx": FX, "fy": FY, "cx": 200.0, "cy": 200.0}
    rng = np.random.default_rng(2)
    road = np.stack([rng.uniform(-4, 4, 400), np.full(400, H_CAM), rng.uniform(3, 40, 400)], 1)
    car = np.stack([rng.uniform(-0.8, 0.8, 60), H_CAM - rng.uniform(0.6, 1.4, 60), np.full(60, 18.3)], 1)
    outside = np.array([[0.0, 0.0, -5.0], [50.0, 0.0, 10.0]])     # behind, out of the image
    X = np.vstack([road, car, outside])
    pl = xe.lidar_road_plane(X, FLAT, 0, "s/0", samples=200)
    assert pl["source"] == "lidar" and abs(pl["c"] - H_CAM) < 1e-9
    res = xe.lidar_near(X, intr, (IMG_H, IMG_W), (pl["n"], pl["c"]), xc.Corridor(), xc.Support())
    assert res["d_star"] == pytest.approx(18.3) and res["n_window"] == 60
    u = FX * X[:, 0] / X[:, 2] + 200.0
    v = FY * X[:, 1] / X[:, 2] + 200.0
    fov = (X[:, 2] > 0) & (np.round(u) >= 0) & (np.round(u) < IMG_W) & (np.round(v) >= 0) & (np.round(v) < IMG_H)
    assert res["n_fov"] == int(fov.sum()) and not fov[-2:].any() and fov[400:460].all()
    few = xe.lidar_road_plane(car, FLAT, 0, "s/1")
    assert few["source"] == "calib_fallback"


def test_frame_labels():
    assert xe.frame_labels(22.5, 20.0)["danger"] is True                 # log 1.125 = 0.118
    lab = xe.frame_labels(21.5, 20.0)
    assert lab["status"] == "eval" and not lab["danger"] and not lab["danger_2m"]
    assert xe.frame_labels(23.0, 20.0)["danger_2m"] is True and xe.frame_labels(23.0, 20.0)["danger_015"] is False
    m = xe.frame_labels(float("nan"), 30.0)
    assert m["status"] == "missed" and m["danger"] and math.isinf(m["score"])
    assert xe.frame_labels(30.0, float("nan"))["phantom"] is True
    assert xe.frame_labels(45.0, 41.0)["phantom"] is False and xe.frame_labels(45.0, 41.0)["status"] == "gt_empty"


def test_needs_split_includes_missed():
    assert xe.needs_split("missed", 1) and xe.needs_split("eval", 1)
    assert not xe.needs_split("eval", 0) and not xe.needs_split("gt_empty", 0)


def test_foe_group():
    assert xe.foe_group(600, 200, 600, 173, 1242, 375, [0, 100, 200, 400]) == "[0,100)"
    assert xe.foe_group(100, 200, 600, 173, 1242, 375, [0, 100, 200, 400]) == "[400,inf)"
    assert xe.foe_group(100, 200, 3000, 173, 1242, 375, [0, 100, 200, 400]) == "foe_undefined"
    assert xe.foe_group(100, 200, float("nan"), 173, 1242, 375, [0, 100, 200, 400]) == "foe_undefined"


def test_fm_road_plane_matches_f1_scale():
    from metric_grounding.geometry.fm_road_scale import estimate_fm_plane_scale
    depth, road, intr = scene(20.0, 180.0)
    rng = np.random.default_rng(3)
    noisy = depth * np.exp(rng.normal(0, 0.02, depth.shape)) * 1.1
    a = xc.fm_road_plane(noisy, road, intr, 2000, 200, 0, "d/7", 3)
    b = estimate_fm_plane_scale(noisy, road, intr, H_CAM, 2000, 200, 0, "d/7", stride=3)
    assert a["valid"] == b["valid"] == 1 and a["c"] == b["c"] and a["n_pixels"] == b["n_pixels"]
