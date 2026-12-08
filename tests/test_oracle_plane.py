"""Unit tests for eval/oracle_plane.py (O2 per-frame LiDAR road plane)."""

import math
import unittest

import numpy as np

from metric_grounding.data.kitti_calib import KittiCalib
from metric_grounding.eval.oracle_plane import (PlaneFitConfig, cam2_offset, fit_road_plane,
                                                frame_seed, oracle_frame_plane, select_roi,
                                                velodyne_to_cam2)
from metric_grounding.geometry.plane import normal_from_pitch_roll

R_VC = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
F, CX, CY, W, H_IMG = 720.0, 620.0, 187.0, 1242, 375


def _calib(tx=-0.06 * F, tz=0.003):
    P = np.array([[F, 0, CX, tx], [0, F, CY, 0], [0, 0, 1, tz]], dtype=np.float64)
    return KittiCalib(P_rect_02=P, R_rect_00=np.eye(3), R_velo_to_cam=R_VC.copy(),
                      T_velo_to_cam=np.zeros(3))


def _road_points(pitch_deg, roll_deg, height, n=3000, noise=0.0, seed=1):
    """Points on n^T X = H in the cam2 frame, Z in [6, 45], X in [-6, 6]."""
    rng = np.random.default_rng(seed)
    nvec = normal_from_pitch_roll(math.radians(pitch_deg), math.radians(roll_deg))
    X = rng.uniform(-6, 6, n)
    Z = rng.uniform(6, 45, n)
    Y = (height - nvec[0] * X - nvec[2] * Z) / nvec[1]
    pts = np.column_stack([X, Y, Z])
    return pts + noise * rng.standard_normal(pts.shape) * nvec[None, :]


def _to_velo(cam2, calib):
    cam0 = cam2 - cam2_offset(calib)[None, :]
    velo = cam0 @ R_VC  # inverse rotation (R_rect = I, T = 0)
    out = np.zeros((len(cam2), 4), dtype=np.float32)
    out[:, :3] = velo
    return out


class TestTransform(unittest.TestCase):
    def test_cam2_frame_matches_projection(self):
        calib = _calib()
        rng = np.random.default_rng(0)
        velo = np.zeros((50, 4))
        velo[:, 0] = rng.uniform(5, 40, 50)
        velo[:, 1] = rng.uniform(-5, 5, 50)
        velo[:, 2] = rng.uniform(-2, 1, 50)
        X2 = velodyne_to_cam2(velo, calib)
        cam0 = velo[:, :3] @ R_VC.T
        proj = (calib.P_rect_02 @ np.column_stack([cam0, np.ones(50)]).T).T
        np.testing.assert_allclose(F * X2[:, 0] / X2[:, 2] + CX, proj[:, 0] / proj[:, 2],
                                   atol=1e-9)
        np.testing.assert_allclose(F * X2[:, 1] / X2[:, 2] + CY, proj[:, 1] / proj[:, 2],
                                   atol=1e-9)
        np.testing.assert_allclose(X2[:, 2], proj[:, 2], atol=1e-12)


class TestFit(unittest.TestCase):
    def test_exact_recovery_with_outliers(self):
        cfg = PlaneFitConfig()
        pts = _road_points(1.2, -0.7, 1.72)
        rng = np.random.default_rng(5)
        wall = np.column_stack([np.full(800, 3.5), rng.uniform(-1, 0.8, 800),
                                rng.uniform(8, 40, 800)])
        car = np.column_stack([rng.uniform(-2, 2, 600), rng.uniform(0.2, 1.2, 600),
                               rng.uniform(15, 18, 600)])
        X = np.vstack([pts, wall, car])
        res = fit_road_plane(X, cfg, np.random.default_rng(0))
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["pitch_deg"], 1.2, places=8)
        self.assertAlmostEqual(res["roll_deg"], -0.7, places=8)
        self.assertAlmostEqual(res["H"], 1.72, places=9)
        self.assertEqual(res["n_inliers"], len(pts))

    def test_noisy_recovery_and_formal_std(self):
        cfg = PlaneFitConfig()
        errs = []
        stds = []
        for seed in range(20):
            pts = _road_points(0.5, 0.3, 1.65, n=2000, noise=0.02, seed=seed)
            res = fit_road_plane(pts, cfg, np.random.default_rng(seed))
            self.assertEqual(res["status"], "ok")
            errs.append(res["pitch_deg"] - 0.5)
            stds.append(res["std_pitch_deg"])
        # formal std matches the empirical spread within a factor 2
        ratio = np.std(errs) / np.mean(stds)
        self.assertTrue(0.5 < ratio < 2.0, ratio)
        self.assertLess(abs(np.mean(errs)), 3 * np.mean(stds))

    def test_too_few_points(self):
        res = fit_road_plane(_road_points(0, 0, 1.65, n=50), PlaneFitConfig(),
                             np.random.default_rng(0))
        self.assertEqual(res["status"], "too_few_roi_points")

    def test_inadmissible_planes_rejected(self):
        # a plane at H = 3 m is outside [h_min, h_max]
        res = fit_road_plane(_road_points(0, 0, 3.0), PlaneFitConfig(),
                             np.random.default_rng(0))
        self.assertEqual(res["status"], "no_admissible_hypothesis")

    def test_frame_seed_is_order_independent(self):
        a = frame_seed(0, "d/0000000001").integers(0, 1 << 30, 5)
        b = frame_seed(0, "d/0000000001").integers(0, 1 << 30, 5)
        c = frame_seed(0, "d/0000000002").integers(0, 1 << 30, 5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))


class TestRoi(unittest.TestCase):
    def test_roi_limits_and_mask(self):
        calib = _calib()
        cfg = PlaneFitConfig()
        X = np.array([[0.0, 1.6, 10.0],    # in
                      [0.0, 1.6, 5.0],     # too near
                      [5.0, 1.6, 20.0],    # outside corridor
                      [0.0, 1.6, -10.0],   # behind
                      [0.0, -30.0, 10.0],  # above the image
                      [3.9, 1.6, 39.0]])   # in
        roi = select_roi(X, calib, (H_IMG, W), cfg)
        np.testing.assert_array_equal(roi, [True, False, False, False, False, True])
        mask = np.zeros((H_IMG, W), dtype=np.uint8)
        u = int(round(F * 3.9 / 39.0 + CX))
        v = int(round(F * 1.6 / 39.0 + CY))
        mask[v, u] = 1
        roi_m = select_roi(X, calib, (H_IMG, W), cfg, road_mask=mask)
        np.testing.assert_array_equal(roi_m, [False, False, False, False, False, True])

    def test_end_to_end_from_velodyne(self):
        calib = _calib()
        cam2 = _road_points(0.8, 0.2, 1.70, n=5000)
        res = oracle_frame_plane(_to_velo(cam2, calib), calib, (H_IMG, W), PlaneFitConfig(),
                                 "d/0000000000")
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["pitch_deg"], 0.8, places=5)
        self.assertAlmostEqual(res["roll_deg"], 0.2, places=5)
        self.assertAlmostEqual(res["H"], 1.70, places=5)


if __name__ == "__main__":
    unittest.main()
