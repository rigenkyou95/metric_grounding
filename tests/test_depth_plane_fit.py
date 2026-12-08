import math
import unittest

import numpy as np

from metric_grounding.geometry.depth_plane_fit import (decompose_b0, decompose_b0_jacobian,
                                                       fit_raw_plane, raw_plane_coefficients,
                                                       road_samples, shift_bias_b0,
                                                       solve_ab_given_n,
                                                       solve_ab_given_pitch_roll)
from metric_grounding.geometry.plane import (depth_on_plane, normal_from_pitch_roll,
                                             plane_vector, rays_from_pixels)

FX, FY, CX, CY = 721.5377, 721.5377, 609.5593, 172.854
H = 1.65


def road_grid(phi, psi):
    v, u = np.mgrid[200:375:3, 100:1150:7]
    rays = rays_from_pixels(u.ravel(), v.ravel(), FX, FY, CX, CY)
    z = depth_on_plane(plane_vector(phi, psi, H), rays)
    ok = np.isfinite(z) & (z < 80)
    return rays[ok], z[ok]


class TestFit(unittest.TestCase):
    def test_noise_free_recovery_b0(self):
        a, phi, psi = 51.0, math.radians(1.3), math.radians(-0.4)
        rays, z = road_grid(phi, psi)
        fit = fit_raw_plane(rays, a / z)
        dec = decompose_b0(fit.c, H)
        self.assertAlmostEqual(dec["a"], a, delta=1e-8 * a)
        self.assertAlmostEqual(dec["pitch_rad"], phi, delta=1e-10)
        self.assertAlmostEqual(dec["roll_rad"], psi, delta=1e-10)
        self.assertTrue(dec["valid"])

    def test_noise_free_recovery_with_known_normal(self):
        a, b, phi, psi = 51.0, 0.08, math.radians(0.9), math.radians(0.3)
        rays, z = road_grid(phi, psi)
        fit = fit_raw_plane(rays, a / z + b)
        np.testing.assert_allclose(fit.c, raw_plane_coefficients(a, b, phi, psi, H),
                                   rtol=1e-10, atol=1e-12)
        sol = solve_ab_given_n(fit.c, normal_from_pitch_roll(phi, psi), H)
        self.assertAlmostEqual(sol["a"], a, delta=1e-8)
        self.assertAlmostEqual(sol["b"], b, delta=1e-9)

    def test_robust_to_outliers(self):
        rng = np.random.default_rng(0)
        a, b, phi = 51.0, 0.05, math.radians(1.0)
        rays, z = road_grid(phi, 0.0)
        raw = a / z + b + rng.normal(0, 0.02, z.size)
        bad = rng.random(z.size) < 0.15
        raw[bad] += rng.uniform(0.5, 3.0, bad.sum())
        fit = fit_raw_plane(rays, raw)
        # one-sided contamination biases a Huber fit slightly; the pitch it implies
        # (b known) must stay within 0.02 deg, the plain least-squares fit is far off
        sol = solve_ab_given_n(fit.c, normal_from_pitch_roll(phi, 0.0), H)
        self.assertAlmostEqual(sol["a"], a, delta=0.02 * a)
        dec = decompose_b0(fit.c - np.array([0, 0, b]), H)
        self.assertLess(abs(math.degrees(dec["pitch_rad"] - phi)), 0.02)
        c_ls, *_ = np.linalg.lstsq(rays, raw, rcond=None)
        dec_ls = decompose_b0(c_ls - np.array([0, 0, b]), H)
        self.assertGreater(abs(math.degrees(dec_ls["pitch_rad"] - phi)), 0.1)

    def test_covariance_matches_monte_carlo(self):
        rng = np.random.default_rng(1)
        a, b, phi = 51.0, 0.05, math.radians(1.0)
        rays, z = road_grid(phi, 0.0)
        rays, z = rays[::4], z[::4]
        cs, covs = [], []
        for _ in range(300):
            f = fit_raw_plane(rays, a / z + b + rng.normal(0, 0.05, z.size))
            cs.append(f.c)
            covs.append(f.cov)
        emp = np.std(np.array(cs), axis=0)
        pred = np.sqrt(np.diag(np.mean(covs, axis=0)))
        np.testing.assert_allclose(emp, pred, rtol=0.15)

    def test_p1_bias_formula(self):
        a, H_ = 51.0, H
        for b in (-0.0015 * 51, 0.05, -0.1):
            for phi in np.radians([0.0, 1.0, 2.0]):
                r = shift_bias_b0(a, b, phi, 0.0, H_)
                self.assertAlmostEqual(r["exact_dsin_pitch"], r["first_order_dsin_pitch"],
                                       delta=abs(r["eps"]) ** 2 * 2 + 1e-15)
                self.assertAlmostEqual(r["exact_roll_rad"], 0.0, places=14)
        # plan Section 2.2: b/a = -0.0015 1/m gives about -0.14 deg
        r = shift_bias_b0(51.0, -0.0015 * 51.0, 0.0, 0.0, H)
        self.assertAlmostEqual(math.degrees(r["exact_pitch_rad"]), -0.1418, delta=5e-4)

    def test_decompose_jacobian_vs_finite_difference(self):
        c = raw_plane_coefficients(51.0, 0.03, 0.02, 0.01, H)
        J = decompose_b0_jacobian(c, H)
        h = 1e-7

        def f(cc):
            d = decompose_b0(cc, H)
            return np.array([d["a"], d["pitch_rad"], d["roll_rad"]])
        Jn = np.column_stack([(f(c + h * e) - f(c - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(J, Jn, rtol=1e-6, atol=1e-8)

    def test_solve_ab_jacobians_vs_finite_difference(self):
        c = raw_plane_coefficients(51.0, 0.03, 0.02, 0.01, H)
        n = normal_from_pitch_roll(0.021, 0.009)
        sol = solve_ab_given_n(c, n, H)
        h = 1e-7

        def f(cc, nn):
            s = solve_ab_given_n(cc, nn, H)
            return np.array([s["a"], s["b"]])
        Jc = np.column_stack([(f(c + h * e, n) - f(c - h * e, n)) / (2 * h) for e in np.eye(3)])
        Jn = np.column_stack([(f(c, n + h * e) - f(c, n - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(sol["J_c"], Jc, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(sol["J_n"], Jn, rtol=1e-6, atol=1e-6)

        s2 = solve_ab_given_pitch_roll(c, 0.021, 0.009, H, cov_pr=np.eye(2) * 1e-6)

        def g(pr):
            s = solve_ab_given_pitch_roll(c, pr[0], pr[1], H)
            return np.array([s["a"], s["b"]])
        pr = np.array([0.021, 0.009])
        Jpr = np.column_stack([(g(pr + h * e) - g(pr - h * e)) / (2 * h) for e in np.eye(2)])
        np.testing.assert_allclose(s2["J_pr"], Jpr, rtol=1e-6, atol=1e-6)
        self.assertEqual(s2["cov"].shape, (2, 2))

    def test_road_samples(self):
        raw = np.arange(20 * 30, dtype=np.float32).reshape(20, 30) + 1
        mask = np.zeros((20, 30), dtype=np.uint8)
        mask[10:, 5:25] = 1
        rays, vals, uv = road_samples(raw, mask, 100.0, 100.0, 15.0, 5.0, stride=2,
                                      min_row=12)
        self.assertTrue(np.all(uv[:, 1] >= 12))
        self.assertTrue(np.all(uv % 2 == 0))
        np.testing.assert_array_equal(vals, raw[uv[:, 1], uv[:, 0]])
        np.testing.assert_allclose(rays[:, 0], (uv[:, 0] - 15.0) / 100.0)

    def test_too_few_points(self):
        self.assertIsNone(fit_raw_plane(np.ones((5, 3)), np.ones(5)))


if __name__ == "__main__":
    unittest.main()
