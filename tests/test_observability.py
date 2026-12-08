"""Jacobian rank checks of plan Section 2 (P1-P8) and analytic-vs-numeric Jacobians."""

import math
import unittest

import numpy as np

from metric_grounding.analysis.observability import (Scene, analyze, fisher,
                                                     fisher_correlated,
                                                     fit_matern32_length, in_span, jacobian,
                                                     marginal_std, matern32, noise_vector,
                                                     null_direction_pitch_shift,
                                                     null_direction_scale,
                                                     numeric_jacobian, param_names,
                                                     row_pixels)
from metric_grounding.geometry.homography import so3_exp
from metric_grounding.geometry.plane import depth_on_plane, plane_vector, rays_from_pixels

FX, FY, CX, CY = 721.5377, 721.5377, 609.5593, 172.854
H = 1.65


def make_scene(d=1.0, yaw=math.radians(0.3), n_static=20, phi=math.radians(1.0),
               psi=math.radians(0.2)):
    v, u = np.mgrid[210:375:20, 200:1050:60]
    rays = rays_from_pixels(u.ravel(), v.ravel(), FX, FY, CX, CY)
    z = depth_on_plane(plane_vector(phi, psi, H), rays)
    rays = rays[np.isfinite(z) & (z < 60)]
    fwd = np.array([0.0, -math.sin(phi), math.cos(phi)])
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.choice([-8.0, 8.0], n_static), rng.uniform(-3, 1, n_static),
                         rng.uniform(8, 50, n_static)])
    return Scene(road_rays=rays,
                 truth={"a": 51.0, "b": 0.05, "phi": phi, "psi": psi, "H": H,
                        "a1": 50.0, "b1": 0.06},
                 R=so3_exp(np.array([0.0, yaw, 0.0])), T=-d * fwd,
                 static_rays=X / X[:, 2:3], static_rho=1.0 / X[:, 2])


ALL = ("road_raw", "road_flow", "static_flow", "static_raw0", "static_raw1")


class TestJacobians(unittest.TestCase):
    def test_analytic_vs_numeric_all_blocks(self):
        s = make_scene()
        th = s.theta()
        for blocks in [("road_raw",), ("road_flow",), ("static_flow",), ("static_raw0",),
                       ("static_raw1",), ALL]:
            names = param_names(s, blocks)
            J = jacobian(s, th, blocks, names)
            Jn = numeric_jacobian(s, th, blocks, names)
            np.testing.assert_allclose(J, Jn, rtol=1e-5, atol=1e-7 * np.abs(J).max(),
                                       err_msg=str(blocks))


class TestRanks(unittest.TestCase):
    def setUp(self):
        self.s = make_scene()

    def test_p1_p2_road_term_alone(self):
        r = analyze(self.s, ("road_raw",))
        self.assertEqual(r["n_params"], 5)
        self.assertEqual(r["rank"], 3)
        ns = r["null_space"]
        self.assertTrue(in_span(null_direction_scale(self.s, r["names"]), ns))
        self.assertTrue(in_span(null_direction_pitch_shift(self.s, r["names"]), ns))

    def test_p3_road_term_b0_known_h(self):
        r = analyze(self.s, ("road_raw",), known=("b", "H"))
        self.assertEqual((r["n_params"], r["rank"]), (3, 3))

    def test_p1_with_known_h_pitch_shift_remains(self):
        r = analyze(self.s, ("road_raw",), known=("H",))
        self.assertEqual((r["n_params"], r["rank"]), (4, 3))

    def test_p4_flow_alone(self):
        r = analyze(self.s, ("road_flow",))
        self.assertEqual((r["n_params"], r["rank"]), (9, 8))
        self.assertTrue(in_span(null_direction_scale(self.s, r["names"]), r["null_space"]))
        r = analyze(self.s, ("road_flow",), known=("H",))
        self.assertEqual((r["n_params"], r["rank"]), (8, 8))

    def test_p5_road_plus_flow(self):
        r = analyze(self.s, ("road_raw", "road_flow"))
        self.assertEqual((r["n_params"], r["rank"]), (11, 10))     # P2: H unobservable
        self.assertTrue(in_span(null_direction_scale(self.s, r["names"]), r["null_space"]))
        r = analyze(self.s, ("road_raw", "road_flow"), known=("H",))
        self.assertEqual((r["n_params"], r["rank"]), (10, 10))     # P5: all identifiable

    def test_p6_degenerate_motion(self):
        s = make_scene(d=0.0, yaw=0.0)
        r = analyze(s, ("road_flow",), known=("H",))
        self.assertEqual(r["rank"], 6)          # only R, T; normal unobservable
        r = analyze(s, ("road_raw", "road_flow"), known=("H",))
        self.assertEqual((r["n_params"], r["rank"]), (10, 9))      # P1 back
        s = make_scene(d=0.0, yaw=math.radians(1.0))               # pure rotation
        r = analyze(s, ("road_raw", "road_flow"), known=("H",))
        self.assertEqual(r["rank"], 9)

    def test_p8_static_points_without_road(self):
        blocks = ("static_flow", "static_raw0", "static_raw1")
        r = analyze(self.s, blocks)
        self.assertEqual(r["rank"], r["n_params"] - 1)
        self.assertTrue(in_span(null_direction_scale(self.s, r["names"]), r["null_space"]))

    def test_all_blocks(self):
        r = analyze(self.s, ALL)
        self.assertEqual(r["rank"], r["n_params"] - 1)             # P2
        r = analyze(self.s, ALL, known=("H",))
        self.assertEqual(r["rank"], r["n_params"])

    def test_fisher_std_finite_only_when_identifiable(self):
        r = analyze(self.s, ("road_raw",), known=("H",), sigma_raw=0.05, sigma_flow=1e-3)
        self.assertTrue(math.isinf(r["std"]["b"]))
        r = analyze(self.s, ("road_raw", "road_flow"), known=("H",), sigma_raw=0.05,
                    sigma_flow=1e-3)
        self.assertTrue(np.isfinite(r["std"]["b"]) and np.isfinite(r["std"]["phi"]))


class TestCorrelatedFisher(unittest.TestCase):
    def setUp(self):
        self.s = make_scene()
        self.blocks = ("road_raw", "road_flow", "static_flow", "static_raw0")
        self.names = [p for p in param_names(self.s, self.blocks) if p != "H"]
        self.J = jacobian(self.s, self.s.theta(), self.blocks, self.names)
        self.sig = noise_vector(self.s, self.blocks, 0.03, 1.0 / FX)
        self.pix, self.grp = row_pixels(self.s, self.blocks, FX, FY, CX, CY)

    def test_row_layout(self):
        self.assertEqual(self.pix.shape[0], self.J.shape[0])
        self.assertEqual(len(np.unique(self.grp)), 6)

    def test_independent_limit(self):
        F0 = fisher(self.J, self.sig)
        F1 = fisher_correlated(self.J, self.sig, self.pix, self.grp, {})
        np.testing.assert_allclose(F1, F0, rtol=1e-12)
        F2 = fisher_correlated(self.J, self.sig, self.pix, self.grp,
                               {k: (1e-3, 1e-3) for k in range(6)})
        np.testing.assert_allclose(F2, F0, rtol=1e-6)

    def test_correlation_reduces_information(self):
        s0 = marginal_std(fisher(self.J, self.sig), self.names, ("b", "phi"))
        F = fisher_correlated(self.J, self.sig, self.pix, self.grp, {0: (80.0, 45.0)})
        s1 = marginal_std(F, self.names, ("b", "phi"))
        self.assertGreater(s1["b"], s0["b"])

    def test_matern_fit(self):
        lags = np.arange(1, 200, 3.0)
        self.assertAlmostEqual(fit_matern32_length(lags, matern32(lags / 70.0)), 70.0,
                               delta=0.1)
        self.assertTrue(math.isnan(fit_matern32_length(lags[:2], np.array([0.9, 0.1]))))


class TestSymbolic(unittest.TestCase):
    def test_road_term_symbolic_rank(self):
        import sympy as sp
        a, b, phi, psi, h = sp.symbols("a b phi psi H", positive=True)
        n = sp.Matrix([sp.sin(psi) * sp.cos(phi), sp.cos(psi) * sp.cos(phi), sp.sin(phi)])
        c = a * n / h + sp.Matrix([0, 0, b])
        J = c.jacobian([a, b, phi, psi, h])
        self.assertEqual(J.rank(simplify=True), 3)
        # P2 null vector (a, 0, 0, 0, H) and P1 null vector at zero roll
        self.assertEqual(sp.simplify(J * sp.Matrix([a, 0, 0, 0, h])), sp.zeros(3, 1))
        v = sp.Matrix([a * sp.tan(phi), -(a * sp.tan(phi) * sp.sin(phi) + a * sp.cos(phi)) / h,
                       1, 0, 0])
        self.assertEqual(sp.simplify((J * v).subs(psi, 0)), sp.zeros(3, 1))
        # P1 bias to first order in b: d(sin phi')/db at b = 0 equals H cos^2(phi) / a
        sin_phi_hat = c[2] / sp.sqrt(c.dot(c))
        d = sp.diff(sin_phi_hat, b).subs({b: 0, psi: 0})
        self.assertEqual(sp.simplify(d - h * sp.cos(phi) ** 2 / a), 0)

    def test_homography_structure_symbolic(self):
        import sympy as sp
        Z, xb, yb, h = sp.symbols("Z xbar ybar H", positive=True)
        n = sp.Matrix(sp.symbols("n0:3"))
        T = sp.Matrix(sp.symbols("T0:3"))
        R = sp.Matrix(3, 3, sp.symbols("R0:9"))
        r = sp.Matrix([xb, yb, 1])
        Zp = h / n.dot(r)                                  # depth of road point on ray
        lhs = R * (Zp * r) + T
        rhs = (R + T * n.T / h) * (Zp * r)
        self.assertEqual(sp.simplify(lhs - rhs), sp.zeros(3, 1))


if __name__ == "__main__":
    unittest.main()
