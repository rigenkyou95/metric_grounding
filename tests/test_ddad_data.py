"""Tests for the DDAD data layer: poses, camera geometry, DGP-compatible LiDAR projection."""

import math

import numpy as np

from metric_grounding.data.ddad import camera_geometry, pose_matrix, project_lidar_dgp, quat_to_matrix


def _rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def test_quaternion():
    assert np.allclose(quat_to_matrix(1, 0, 0, 0), np.eye(3))
    c = math.cos(math.pi / 4)
    assert np.allclose(quat_to_matrix(c, 0, 0, c), [[0, -1, 0], [1, 0, 0], [0, 0, 1]])   # 90 deg about z
    assert np.allclose(quat_to_matrix(2 * c, 0, 0, 2 * c), [[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # normalised
    T = pose_matrix({"rotation": {"qw": 1, "qx": 0, "qy": 0, "qz": 0}, "translation": {"x": 1, "y": 2, "z": 3}})
    assert np.allclose(T[:3, 3], [1, 2, 3])


def _cam_to_vehicle(pitch_down_deg, height):
    # level camera: optical z -> vehicle x, camera x -> vehicle -y, camera y -> vehicle -z
    R0 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    # pitch down = rotate about the vehicle -y axis... equivalently about camera x by -pitch
    R = R0 @ _rot_x(-pitch_down_deg)
    T = np.eye(4)
    T[:3, :3] = R
    T[2, 3] = height
    return T


def test_camera_geometry_signs():
    g = camera_geometry(_cam_to_vehicle(0.0, 1.5))
    assert abs(g["pitch_deg"]) < 1e-9 and abs(g["roll_deg"]) < 1e-9 and g["height_m"] == 1.5
    g = camera_geometry(_cam_to_vehicle(2.0, 1.6))
    assert abs(g["pitch_deg"] - 2.0) < 1e-9          # optical axis 2 deg below horizontal
    T = _cam_to_vehicle(2.0, 1.6)
    z = T[:3, :3][:, 2]
    assert z[2] < 0                                    # it points downwards in the vehicle frame


def test_projection_matches_dgp_rules():
    intr = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 40.0, "skew": 0.0}
    eye = np.eye(4)
    pts = np.array([
        [0.0, 0.0, 10.0],      # centre -> (50, 40)
        [0.0, 0.0, 5.0],       # same pixel, later in order -> wins (DGP: last write)
        [-0.0049, 0.0, 1.0],   # u = 49.51 -> 49
        [-0.5049, 0.0, 1.0],   # u = -0.49 -> int() = 0 -> kept (DGP truncation quirk)
        [-0.51, 0.0, 1.0],     # u = -1.0 -> -1 -> dropped
        [0.0, 0.0, -3.0],      # behind the camera
        [0.6, 0.0, 1.0],       # u = 110 -> outside
    ])
    d = project_lidar_dgp(pts, eye, eye, intr, 80, 100)
    assert d.dtype == np.float32
    assert d[40, 50] == np.float32(5.0)
    assert d[40, 49] == np.float32(1.0)
    assert d[40, 0] == np.float32(1.0)
    assert (d > 0).sum() == 3


def test_projection_uses_poses():
    intr = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 40.0}
    T_wl = np.eye(4)
    T_wl[2, 3] = 2.0                 # LiDAR 2 m behind... along camera z in this toy world
    T_wc = np.eye(4)
    d = project_lidar_dgp(np.array([[0.0, 0.0, 3.0]]), T_wl, T_wc, intr, 80, 100)
    assert d[40, 50] == np.float32(5.0)


def test_sparse_roundtrip_and_compare():
    from metric_grounding.eval.ddad_gt import compare_with_official, e3d1_pass, from_sparse, to_sparse
    d = np.zeros((4, 5), np.float32)
    d[1, 2], d[3, 4] = 10.0, 20.5
    assert np.array_equal(from_sparse(to_sparse(d)), d)
    png = np.zeros((4, 5), np.uint16)
    png[1, 2], png[3, 4] = round(10.0 * 256), round(20.5 * 256)
    st = compare_with_official(d, png)
    assert st["jaccard"] == 1.0 and st["max_abs_diff_m"] == 0.0 and e3d1_pass(st)
    png[0, 0] = 256                                   # one extra official pixel of 20
    st = compare_with_official(d, png)
    assert st["validity_agree_frac"] == 19 / 20 and not e3d1_pass(st)
