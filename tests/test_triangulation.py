import math
import unittest

import numpy as np

from metric_grounding.geometry.homography import so3_exp
from metric_grounding.geometry.triangulation import parallax_angle, project, triangulate


class TestTriangulation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X0 = np.column_stack([rng.uniform(-8, 8, 50), rng.uniform(-3, 1.5, 50),
                                   rng.uniform(5, 60, 50)])
        self.R = so3_exp(np.array([0.002, 0.01, -0.001]))
        self.T = np.array([0.05, 0.02, -1.0])
        self.X1 = self.X0 @ self.R.T + self.T

    def test_noise_free_recovery(self):
        out = triangulate(project(self.X0), project(self.X1), self.R, self.T)
        np.testing.assert_allclose(out["z0"], self.X0[:, 2], rtol=1e-10)
        np.testing.assert_allclose(out["z1"], self.X1[:, 2], rtol=1e-10)
        np.testing.assert_allclose(out["X0"], self.X0, rtol=1e-10, atol=1e-10)
        self.assertTrue(np.all(out["valid"]))
        self.assertLess(out["residual"].max(), 1e-9)

    def test_parallax(self):
        ang = parallax_angle(project(self.X0), project(self.X1), self.R)
        self.assertTrue(np.all(ang > 0))
        # pure rotation: zero parallax
        ang0 = parallax_angle(project(self.X0), project(self.X0 @ self.R.T), self.R)
        np.testing.assert_allclose(ang0, 0.0, atol=1e-7)
        # far points have less parallax than near points on the same ray
        x0 = np.array([[0.2, 0.05]])
        near = triangulate  # noqa: F841 (readability)
        X_near = np.array([[0.2 * 10, 0.05 * 10, 10.0]])
        X_far = np.array([[0.2 * 50, 0.05 * 50, 50.0]])
        a_near = parallax_angle(x0, project(X_near @ self.R.T + self.T), self.R)
        a_far = parallax_angle(x0, project(X_far @ self.R.T + self.T), self.R)
        self.assertGreater(a_near[0], a_far[0])

    def test_cheirality(self):
        out = triangulate(project(self.X0), project(self.X1), self.R, -self.T)
        self.assertFalse(np.all(out["valid"]))


if __name__ == "__main__":
    unittest.main()
