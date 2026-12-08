import math
import unittest

import numpy as np

from metric_grounding.geometry.anchors import camera_z_depth, horizon_row
from metric_grounding.geometry.plane import (depth_on_plane, horizon_line,
                                             inverse_depth_on_plane, normal_from_pitch_roll,
                                             normal_jacobian, plane_params_from_vector,
                                             plane_vector, pitch_roll_from_normal,
                                             rays_from_pixels)

FX, FY, CX, CY = 721.5377, 721.5377, 609.5593, 172.854
H = 1.65


def road_point_camera(fwd, lat, height, pitch, roll):
    """Independent forward model: camera rotated down by pitch (about X), then rolled about
    the optical axis. Road point at (lat, height, fwd) in the level-camera frame."""
    p = np.array([lat, height, fwd], dtype=np.float64)
    # level -> pitched: rotate about X by -pitch (camera looks down)
    c, s = math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    q = Rx @ p
    return q


class TestPlane(unittest.TestCase):
    def test_unit_normal_and_round_trip(self):
        for phi in np.radians([-3, 0, 0.7, 2.5]):
            for psi in np.radians([-2, 0, 1.3]):
                n = normal_from_pitch_roll(phi, psi)
                self.assertAlmostEqual(np.linalg.norm(n), 1.0, places=14)
                p2, r2 = pitch_roll_from_normal(n)
                self.assertAlmostEqual(p2, phi, places=13)
                self.assertAlmostEqual(r2, psi, places=13)
                g = plane_vector(phi, psi, H)
                p3, r3, h3 = plane_params_from_vector(g)
                self.assertAlmostEqual(p3, phi, places=13)
                self.assertAlmostEqual(r3, psi, places=13)
                self.assertAlmostEqual(h3, H, places=13)

    def test_normal_jacobian_vs_finite_difference(self):
        phi, psi, h = 0.03, -0.02, 1e-7
        J = normal_jacobian(phi, psi)
        Jn = np.column_stack([
            (normal_from_pitch_roll(phi + h, psi) - normal_from_pitch_roll(phi - h, psi)) / (2 * h),
            (normal_from_pitch_roll(phi, psi + h) - normal_from_pitch_roll(phi, psi - h)) / (2 * h)])
        np.testing.assert_allclose(J, Jn, atol=1e-9)

    def test_equals_camera_z_at_zero_roll(self):
        for pitch_deg in (-1.0, 0.0, 1.2, 3.0):
            phi = math.radians(pitch_deg)
            g = plane_vector(phi, 0.0, H)
            for v in np.linspace(CY + 20, 374, 30):
                for u in (0.0, CX, 1241.0):  # column must not matter at zero roll
                    ray = rays_from_pixels(np.array(u), np.array(v), FX, FY, CX, CY)
                    z = float(depth_on_plane(g, ray))
                    z_ref, _, _ = camera_z_depth(v, FY, CY, H, phi)
                    self.assertAlmostEqual(z, z_ref, delta=1e-12 * z_ref)

    def test_independent_forward_model_with_pitch(self):
        phi = math.radians(1.7)
        g = plane_vector(phi, 0.0, H)
        for fwd in (6.0, 15.0, 40.0):
            for lat in (-3.0, 0.0, 2.5):
                X = road_point_camera(fwd, lat, H, phi, 0.0)
                ray = X / X[2]
                self.assertAlmostEqual(float(inverse_depth_on_plane(g, ray)), 1 / X[2],
                                       delta=1e-14)

    def test_roll_sign(self):
        # positive roll: on one row, right-hand road points are nearer
        g = plane_vector(math.radians(1.0), math.radians(1.0), H)
        v = np.array([300.0, 300.0])
        z = depth_on_plane(g, rays_from_pixels(np.array([200.0, 1000.0]), v, FX, FY, CX, CY))
        self.assertLess(z[1], z[0])

    def test_point_on_plane(self):
        g = plane_vector(0.02, -0.01, H)
        n = g * H
        rays = rays_from_pixels(np.array([100.0, 600, 1100]), np.array([250.0, 300, 370]),
                                FX, FY, CX, CY)
        X = depth_on_plane(g, rays)[:, None] * rays
        np.testing.assert_allclose(X @ n, H, rtol=1e-13)

    def test_horizon(self):
        for pitch_deg in (-1.0, 0.0, 2.0):
            g = plane_vector(math.radians(pitch_deg), 0.0, H)
            line = horizon_line(g, FX, FY, CX, CY)
            self.assertAlmostEqual(-line[2], horizon_row(FY, CY, pitch_deg), places=9)
            self.assertAlmostEqual(line[0], 0.0, places=15)
        g = plane_vector(0.01, 0.02, H)
        line = horizon_line(g, FX, FY, CX, CY)
        for u in (0.0, 600.0, 1200.0):
            v = -(line[0] * u + line[2]) / line[1]
            ray = rays_from_pixels(np.array(u), np.array(v), FX, FY, CX, CY)
            self.assertAlmostEqual(float(inverse_depth_on_plane(g, ray)), 0.0, places=14)

    def test_behind_horizon_is_nan(self):
        g = plane_vector(0.0, 0.0, H)
        ray = rays_from_pixels(np.array(600.0), np.array(CY - 10), FX, FY, CX, CY)
        self.assertTrue(np.isnan(depth_on_plane(g, ray)))


if __name__ == "__main__":
    unittest.main()
