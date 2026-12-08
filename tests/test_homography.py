import math
import unittest

import numpy as np

from metric_grounding.geometry.homography import (apply_homography, decompose_homography,
                                                  estimate_homography_dlt,
                                                  estimate_plane_motion, plane_homography,
                                                  normalize_homography, so3_exp, so3_log,
                                                  transfer_jacobian, transfer_residuals)
from metric_grounding.geometry.plane import (depth_on_plane, normal_from_pitch_roll,
                                             plane_vector, rays_from_pixels)

FX, FY, CX, CY = 721.5377, 721.5377, 609.5593, 172.854
H = 1.65


def scene(phi=math.radians(1.2), psi=math.radians(0.3), d=1.0, yaw=math.radians(0.4)):
    n = normal_from_pitch_roll(phi, psi)
    fwd = np.array([0.0, -math.sin(phi), math.cos(phi)])
    R = so3_exp(np.array([0.0, yaw, 0.0]))
    T = -d * fwd
    v, u = np.mgrid[200:375:6, 150:1100:15]
    rays = rays_from_pixels(u.ravel(), v.ravel(), FX, FY, CX, CY)
    z = depth_on_plane(n / H, rays)
    ok = np.isfinite(z) & (z < 60)
    rays = rays[ok]
    X1 = (z[ok][:, None] * rays) @ R.T + T
    x1 = X1[:, :2] / X1[:, 2:3]
    return rays[:, :2], x1, R, T, n, phi, psi


class TestHomography(unittest.TestCase):
    def test_so3(self):
        w = np.array([0.01, -0.02, 0.005])
        R = so3_exp(w)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(so3_log(R), w, atol=1e-14)

    def test_forward_model(self):
        x0, x1, R, T, n, *_ = scene()
        G = plane_homography(R, T / H, n)
        np.testing.assert_allclose(apply_homography(G, x0), x1, atol=1e-13)

    def test_dlt_and_decomposition_noise_free(self):
        x0, x1, R, T, n, phi, psi = scene()
        G = estimate_homography_dlt(x0, x1)
        sols = decompose_homography(G)
        self.assertEqual(len(sols), 4)
        for s in sols:
            np.testing.assert_allclose(s.R + np.outer(s.t, s.normal), G, atol=1e-9)
        est = estimate_plane_motion(x0, x1)
        np.testing.assert_allclose(est.R, R, atol=1e-10)
        np.testing.assert_allclose(est.t, T / H, atol=1e-10)
        self.assertAlmostEqual(est.pitch_rad, phi, delta=1e-10)
        self.assertAlmostEqual(est.roll_rad, psi, delta=1e-10)
        self.assertNotIn("small_translation", est.flags)

    def test_transfer_jacobian_vs_finite_difference(self):
        x0, x1, R, T, n, phi, psi = scene()
        R0 = so3_exp(np.array([0.003, -0.002, 0.001])) @ R
        theta = np.concatenate([np.zeros(3), T / H + 0.01, [phi + 0.002, psi - 0.001]])
        J = transfer_jacobian(R0, theta, x0)
        h = 1e-7
        Jn = np.column_stack([
            (transfer_residuals(R0, theta + h * e, x0, x1)
             - transfer_residuals(R0, theta - h * e, x0, x1)) / (2 * h) for e in np.eye(8)])
        np.testing.assert_allclose(J, Jn, rtol=1e-5, atol=1e-8)

    def test_noisy_with_outliers_ransac(self):
        rng = np.random.default_rng(0)
        x0, x1, R, T, n, phi, psi = scene()
        x1n = x1 + rng.normal(0, 0.5 / FX, x1.shape)
        bad = rng.random(len(x1)) < 0.2
        x1n[bad] += rng.normal(0, 20 / FX, (bad.sum(), 2))
        est = estimate_plane_motion(x0, x1n, ransac_threshold=3 / FX, seed=0)
        self.assertLess(abs(math.degrees(est.pitch_rad - phi)), 0.1)
        self.assertLess(np.linalg.norm(est.t - T / H), 0.02)
        self.assertGreater(est.extra["inlier_frac"], 0.75)
        self.assertEqual(est.extra["cov"].shape, (8, 8))

    def test_refinement_covariance_matches_monte_carlo(self):
        rng = np.random.default_rng(2)
        x0, x1, R, T, n, phi, psi = scene()
        sig = 0.5 / FX
        pitches = []
        covs = []
        for _ in range(150):
            est = estimate_plane_motion(x0, x1 + rng.normal(0, sig, x1.shape),
                                        noise_sigma=sig)
            pitches.append(est.pitch_rad)
            covs.append(est.extra["cov"][6, 6])
        self.assertAlmostEqual(np.std(pitches) / math.sqrt(np.mean(covs)), 1.0, delta=0.2)

    def test_pure_rotation_is_degenerate(self):
        x0, _, R, _, n, *_ = scene()
        x1 = apply_homography(R, x0)
        G = normalize_homography(estimate_homography_dlt(x0, x1), x0, x1)
        self.assertEqual(decompose_homography(G, degenerate_tol=1e-8), [])
        self.assertIsNone(estimate_plane_motion(x0, x1))

    def test_small_translation_flag(self):
        x0, x1, *_ = scene(d=0.02)
        est = estimate_plane_motion(x0, x1, min_translation=0.05)
        self.assertIn("small_translation", est.flags)


if __name__ == "__main__":
    unittest.main()
