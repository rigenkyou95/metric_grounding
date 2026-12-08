import math
import unittest

import numpy as np

from metric_grounding.eval.bootstrap import (cluster_bootstrap, cluster_indices, mean_ci,
                                             ols_slope)
from metric_grounding.geometry.plane import (depth_on_plane, normal_from_pitch_roll,
                                             plane_vector, rays_from_pixels)
from metric_grounding.geometry.plane_estimates import (estimate_m2, estimate_m2_mcc,
                                                       frame_seed, lmeds_plane,
                                                       nominal_band_rows)

FX, FY, CX, CY = 721.5377, 721.5377, 609.5593, 172.854
INTR = {"fx": FX, "fy": FY, "cx": CX, "cy": CY}
H = 1.65
SHAPE = (375, 1242)


def synthetic_frame(a, b, phi, psi, height=H):
    """Raw map ``a / Z + b`` on a road trapezoid below the horizon; mask of road pixels."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    rays = rays_from_pixels(u, v, FX, FY, CX, CY)
    z = depth_on_plane(plane_vector(phi, psi, height), rays)
    road = (v >= 190) & (np.abs(u - CX) < 0.9 * (v - 150)) & np.isfinite(z) & (z < 80)
    raw = np.full(SHAPE, 0.5, dtype=np.float32)
    raw[road] = (a / z[road] + b).astype(np.float32)
    return raw, road.astype(np.uint8)


class TestM2(unittest.TestCase):
    def test_recovers_plane_with_b0(self):
        a, phi, psi = 48.0, math.radians(1.1), math.radians(0.6)
        raw, road = synthetic_frame(a, 0.0, phi, psi)
        r = estimate_m2(raw, road, INTR, H, min_road_pixels=2000)
        self.assertEqual(r["valid"], 1)
        # float32 raw limits the precision
        self.assertAlmostEqual(r["a"], a, delta=1e-4 * a)
        self.assertAlmostEqual(r["pitch_rad"], phi, delta=math.radians(1e-3))
        self.assertAlmostEqual(r["roll_rad"], psi, delta=math.radians(1e-3))

    def test_pitch_bias_is_the_p1_confound(self):
        a, b, phi = 48.0, -0.15, math.radians(0.8)
        raw, road = synthetic_frame(a, b, phi, 0.0)
        r = estimate_m2(raw, road, INTR, H, min_road_pixels=2000)
        eta = H * b / a
        pred = math.asin(math.sin(phi) + eta * math.cos(phi) ** 2) - phi
        self.assertAlmostEqual(r["pitch_rad"] - phi, pred, delta=math.radians(0.01))
        self.assertLess(r["pitch_rad"] - phi, 0)  # b < 0 -> pitch biased low

    def test_height_scales_a_only(self):
        a, phi = 48.0, math.radians(0.5)
        raw, road = synthetic_frame(a, 0.0, phi, 0.0, height=1.70)
        r = estimate_m2(raw, road, INTR, H, min_road_pixels=2000)
        # assumed 1.65 instead of 1.70: a is scaled by 1.65 / 1.70, angles unchanged
        self.assertAlmostEqual(r["a"], a * H / 1.70, delta=1e-4 * a)
        self.assertAlmostEqual(r["pitch_rad"], phi, delta=math.radians(1e-3))

    def test_too_few_pixels(self):
        raw, road = synthetic_frame(48.0, 0.0, 0.0, 0.0)
        r = estimate_m2(raw, road, INTR, H, min_road_pixels=10 ** 7)
        self.assertEqual(r["valid"], 0)
        self.assertEqual(r["reason"], "too_few_road_pixels")

    def test_band_rows(self):
        rows = nominal_band_rows(FY, CY, H, 8.0, 40.0, SHAPE[0])
        v = np.nonzero(rows)[0]
        self.assertGreaterEqual(v[0], CY + H * FY / 40.0)
        self.assertLessEqual(v[-1], CY + H * FY / 8.0)
        z_first = H * FY / (v[0] - CY)
        z_last = H * FY / (v[-1] - CY)
        self.assertLessEqual(z_first, 40.0)
        self.assertGreaterEqual(z_last, 8.0)
        self.assertGreater(H * FY / (v[0] - 1 - CY), 40.0)
        self.assertLess(H * FY / (v[-1] + 1 - CY), 8.0)


class TestMcC(unittest.TestCase):
    def test_lmeds_recovers_plane_with_outliers(self):
        rng = np.random.default_rng(1)
        n_true = normal_from_pitch_roll(math.radians(1.5), math.radians(-0.7))
        c_true = 0.03
        # points on the plane n^T X = c, plus 30 % outliers above it
        P = rng.uniform([-0.2, 0, 0.1], [0.2, 0.1, 1.0], size=(3000, 3))
        P -= (P @ n_true - c_true)[:, None] * n_true[None, :]
        P += rng.normal(0, 1e-5, P.shape)
        out = rng.random(3000) < 0.3
        P[out] -= 0.01 * n_true[None, :] * rng.uniform(1, 5, (out.sum(), 1))
        res = lmeds_plane(P, rng, samples=500)
        self.assertEqual(res["valid"], 1)
        self.assertGreater(float(res["n"] @ n_true), math.cos(math.radians(0.01)))
        self.assertAlmostEqual(res["c"], c_true, delta=1e-4 * c_true * 10)

    def test_m2_mcc_scale_and_angles_b0(self):
        a, phi, psi = 48.0, math.radians(1.0), math.radians(0.4)
        raw, road = synthetic_frame(a, 0.0, phi, psi)
        r = estimate_m2_mcc(raw, road, INTR, H, min_road_pixels=2000, raw_clip_min=1e-6,
                            samples=200, seed=0, frame_id="d/0")
        self.assertEqual(r["valid"], 1)
        # D_rel = Z / a, so the plane distance in relative units is H / a and s = a
        self.assertAlmostEqual(r["s"], a, delta=1e-3 * a)
        self.assertAlmostEqual(r["pitch_rad"], phi, delta=math.radians(0.01))
        self.assertAlmostEqual(r["roll_rad"], psi, delta=math.radians(0.01))

    def test_m2_mcc_deterministic_per_frame(self):
        rng = np.random.default_rng(3)
        raw, road = synthetic_frame(48.0, -0.1, 0.01, 0.0)
        raw = raw + rng.normal(0, 0.05, raw.shape).astype(np.float32)
        kw = dict(min_road_pixels=2000, raw_clip_min=1e-6, samples=100, seed=0)
        r1 = estimate_m2_mcc(raw, road, INTR, H, frame_id="d/0", **kw)
        r2 = estimate_m2_mcc(raw, road, INTR, H, frame_id="d/0", **kw)
        r3 = estimate_m2_mcc(raw, road, INTR, H, frame_id="d/1", **kw)
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1["lmeds_med_sq"], r3["lmeds_med_sq"])
        self.assertNotEqual(frame_seed(0, "a").integers(1 << 30),
                            frame_seed(0, "b").integers(1 << 30))


class TestBootstrap(unittest.TestCase):
    def test_cluster_indices(self):
        names, idx = cluster_indices(["b", "a", "b", "c", "a"])
        self.assertEqual(names, ["b", "a", "c"])
        self.assertEqual([list(i) for i in idx], [[0, 2], [1, 4], [3]])

    def test_mean_ci_constant_and_seeded(self):
        r = mean_ci([2.0] * 6, ["a", "a", "b", "b", "c", "c"], 200, 7)
        self.assertEqual((r["estimate"], r["lo"], r["hi"]), (2.0, 2.0, 2.0))
        v = [1.0, 2.0, 3.0, 4.0, 5.0, 9.0]
        cl = ["a", "a", "b", "b", "c", "c"]
        self.assertEqual(mean_ci(v, cl, 300, 7), mean_ci(v, cl, 300, 7))
        r = mean_ci(v, cl, 2000, 7)
        self.assertLessEqual(r["lo"], r["estimate"])
        self.assertGreaterEqual(r["hi"], r["estimate"])
        # cluster means are 1.5, 3.5, 7: the mean of a replicate lies within their range
        self.assertGreaterEqual(r["lo"], 1.5)
        self.assertLessEqual(r["hi"], 7.0)

    def test_resamples_whole_clusters(self):
        seen = []
        cl = ["a", "a", "a", "b"]

        def stat(i):
            seen.append(sorted(i.tolist()))
            return 0.0
        cluster_bootstrap(cl, stat, 50, 0)
        for s in seen:
            self.assertEqual(s.count(0), s.count(1))
            self.assertEqual(s.count(0), s.count(2))
            self.assertEqual(len(s), 3 * s.count(0) + s.count(3))

    def test_ols_slope(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(ols_slope(x, 2 * x + 1), 2.0, places=12)
        self.assertTrue(math.isnan(ols_slope(np.ones(3), np.arange(3.0))))


if __name__ == "__main__":
    unittest.main()
