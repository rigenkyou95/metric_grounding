"""Tests of the flow-plane estimator M4 and the E-A3 helpers (geometry/flow_plane.py, T8)."""

import math
import unittest

import numpy as np

from metric_grounding.geometry import flow_plane as fp
from metric_grounding.geometry.anchors import camera_z_depth
from metric_grounding.geometry.homography import so3_exp
from metric_grounding.geometry.plane import depth_on_plane, normal_from_pitch_roll, rays_from_pixels
from metric_grounding.geometry.robust_fit import huber_fit

INTR = {"fx": 721.5377, "fy": 721.5377, "cx": 609.5593, "cy": 172.854}
H = 1.65
IMG = (375, 1242)


def synthetic_pair(phi=math.radians(0.8), psi=math.radians(0.5), d=1.2,
                   yaw=math.radians(0.3), static_depth=None):
    """Grid of frame t; road below the horizon; motion X_s = R X_t + T (s is behind t).

    Pixels above the road (rows < 190) belong to a fronto-parallel wall at ``static_depth``
    if given, else they have no valid match (NaN). Returns the sparse arrays, a road mask of
    frame t and of frame s (road = rows >= 190 in both), R, T, n.
    """
    n = normal_from_pitch_roll(phi, psi)
    fwd = np.array([0.0, -math.sin(phi), math.cos(phi)])
    R = so3_exp(np.array([0.002, yaw, -0.001]))
    T = -d * (R @ fwd)
    rows = np.arange(2, IMG[0], 4, dtype=np.int32)
    cols = np.arange(2, IMG[1], 4, dtype=np.int32)
    vv, uu = np.meshgrid(rows.astype(float), cols.astype(float), indexing="ij")
    rays = rays_from_pixels(uu, vv, INTR["fx"], INTR["fy"], INTR["cx"], INTR["cy"])
    z = depth_on_plane(n / H, rays.reshape(-1, 3)).reshape(vv.shape)
    road = vv >= 190
    if static_depth is not None:
        z = np.where(road, z, static_depth)
    else:
        z = np.where(road, z, np.nan)
    X = z[..., None] * rays
    Xs = X @ R.T + T
    u1 = INTR["fx"] * Xs[..., 0] / Xs[..., 2] + INTR["cx"]
    v1 = INTR["fy"] * Xs[..., 1] / Xs[..., 2] + INTR["cy"]
    flow = np.stack([u1 - uu, v1 - vv], axis=-1)
    cycle = np.where(np.isfinite(flow), 0.0, np.nan)
    arrays = {"rows": rows, "cols": cols, "flow": flow.astype(np.float64),
              "cycle": cycle, "info": np.zeros(vv.shape + (4,))}
    mask = np.zeros(IMG, dtype=np.uint8)
    mask[190:, :] = 1
    return arrays, mask, R, T, n


class TestInputs(unittest.TestCase):
    def test_log_b_matches_wrapper_formula(self):
        from metric_grounding.flow.sea_raft import expected_log_b as ref
        info = np.random.default_rng(0).normal(size=(5, 7, 4)) * 3
        np.testing.assert_array_equal(fp.expected_log_b(info), ref(info))

    def test_grid_flow(self):
        rows, cols = np.array([2, 6], np.int32), np.array([2, 6, 10], np.int32)
        flow = np.zeros((2, 3, 2), np.float32)
        flow[1, 2] = (1.5, -2.0)
        cyc = np.zeros((2, 3, 2), np.float16)
        cyc[0, 0] = (3.0, 4.0)
        cyc[1, 1] = np.nan
        gf = fp.grid_flow_from_arrays({"rows": rows, "cols": cols, "flow": flow, "cycle": cyc,
                                       "info": np.zeros((2, 3, 4), np.float16)})
        self.assertEqual(gf.u0.tolist(), [2, 6, 10, 2, 6, 10])
        self.assertEqual(gf.v0.tolist(), [2, 2, 2, 6, 6, 6])
        self.assertEqual((gf.u1[5], gf.v1[5]), (11.5, 4.0))
        self.assertEqual(gf.cycle[0], 5.0)
        self.assertTrue(np.isnan(gf.cycle[4]))

    def test_mask_at_and_erode(self):
        m = np.zeros((10, 10), np.uint8)
        m[2:8, 2:8] = 1
        got = fp.mask_at(m, np.array([2.4, 1.6, 7.49, 7.5, np.nan, -0.4, 9.6]),
                         np.array([2.0, 2.0, 7.0, 7.0, 3.0, 3.0, 3.0]))
        self.assertEqual(got.tolist(), [True, True, True, False, False, False, False])
        e = fp.erode(m, 1)
        self.assertEqual(int(e.sum()), 16)
        self.assertTrue(e[3:7, 3:7].all())
        full = np.ones((5, 5), np.uint8)
        self.assertEqual(int(fp.erode(full, 1).sum()), 9)   # outside counts as not road
        self.assertEqual(fp.erode(m, 0).sum(), 36)

    def test_gates_and_selection(self):
        arrays, mask, *_ = synthetic_pair()
        gf = fp.grid_flow_from_arrays(arrays)
        sel_t = fp.road_selection(gf, mask, mask, "mask_t")
        np.testing.assert_array_equal(sel_t, gf.v0 >= 190)
        sel_ts = fp.road_selection(gf, mask, mask, "mask_ts")
        self.assertTrue(np.all(sel_ts <= sel_t))
        sel_e = fp.road_selection(gf, mask, mask, "eroded_ts", 5)
        self.assertTrue(np.all(sel_e <= sel_ts))
        self.assertFalse(sel_e[gf.v0 < 195].any())
        r = np.nonzero(sel_t)[0][:20]
        gf.cycle[r[:10]] = 3.0
        gf.log_b[r[10:]] = 2.0
        self.assertFalse(fp.flow_gates(gf, 2.0, 1.0)[r].any())
        self.assertTrue(fp.flow_gates(gf, None, None)[r].all())
        self.assertTrue(fp.flow_gates(gf, 2.0, None)[r[10:]].all())
        self.assertFalse(fp.flow_gates(gf, None, None)[~np.isfinite(gf.u1)].any())

    def test_config(self):
        with self.assertRaises(ValueError):
            fp.M4Config(road_select="eroded_ts", erosion_px=0)
        with self.assertRaises(ValueError):
            fp.M4Config.from_dict({"gap": 1})
        self.assertEqual(fp.pair_seed(0, "d/0001", 2), fp.pair_seed(0, "d/0001", 2))
        self.assertNotEqual(fp.pair_seed(0, "d/0001", 2), fp.pair_seed(0, "d/0001", 3))


class TestM4(unittest.TestCase):
    def test_exact_recovery(self):
        for phi_deg, psi_deg in ((0.8, 0.5), (-0.4, -1.2), (1.6, 0.0)):
            arrays, mask, R, T, n = synthetic_pair(math.radians(phi_deg), math.radians(psi_deg))
            gf = fp.grid_flow_from_arrays(arrays)
            sel = fp.road_selection(gf, mask, mask, "mask_t") & fp.flow_gates(gf, 1.0, None)
            out = fp.estimate_m4(gf, sel, INTR, fp.M4Config(), seed=1)
            self.assertEqual(out["valid"], 1, out.get("reason"))
            self.assertAlmostEqual(out["pitch_deg"], phi_deg, places=6)
            self.assertAlmostEqual(out["roll_deg"], psi_deg, places=6)
            pm = out["_motion"]
            np.testing.assert_allclose(pm.t, T / H, atol=1e-7)
            np.testing.assert_allclose(pm.R, R, atol=1e-8)
            self.assertLess(out["rms_px"], 1e-5)

    def test_degenerate_and_too_few(self):
        arrays, mask, *_ = synthetic_pair(d=0.01)
        gf = fp.grid_flow_from_arrays(arrays)
        sel = fp.road_selection(gf, mask, mask, "mask_t") & fp.flow_gates(gf, None, None)
        out = fp.estimate_m4(gf, sel, INTR, fp.M4Config(), seed=0)
        self.assertEqual(out["valid"], 0)
        self.assertIn(out["reason"], ("small_translation", "no_solution"))
        out = fp.estimate_m4(gf, np.zeros_like(sel), INTR, fp.M4Config(), seed=0)
        self.assertEqual(out["reason"], "too_few_correspondences")

    def test_outliers_rejected(self):
        arrays, mask, R, T, n = synthetic_pair()
        rng = np.random.default_rng(3)
        bad = rng.random(arrays["flow"].shape[:2]) < 0.2
        arrays["flow"][bad] += rng.normal(scale=15.0, size=(int(bad.sum()), 2))
        gf = fp.grid_flow_from_arrays(arrays)
        sel = fp.road_selection(gf, mask, mask, "mask_t") & fp.flow_gates(gf, None, None)
        out = fp.estimate_m4(gf, sel, INTR, fp.M4Config(), seed=0)
        self.assertEqual(out["valid"], 1)
        self.assertAlmostEqual(out["pitch_deg"], 0.8, places=4)


class TestEA3Helpers(unittest.TestCase):
    def test_plane_depth_equals_camera_z(self):
        v = np.array([200.0, 250.0, 300.0, 370.0])
        u = np.full(4, 400.0)
        for phi in (0.0, math.radians(1.1), math.radians(-0.5)):
            got = fp.plane_depth(u, v, INTR, phi, 0.0, H)
            ref = [camera_z_depth(y, INTR["fy"], INTR["cy"], H, phi)[0] for y in v]
            np.testing.assert_allclose(got, ref, rtol=1e-12)
        self.assertTrue(np.isnan(fp.plane_depth(np.array([400.0]), np.array([100.0]), INTR,
                                                0.0, 0.0, H)[0]))

    def test_epipolar_and_static_points(self):
        arrays, mask, R, T, n = synthetic_pair(static_depth=25.0)
        gf = fp.grid_flow_from_arrays(arrays)
        off = ~fp.mask_at(mask, gf.u0, gf.v0)
        x0 = fp.normalize(gf.u0[off], gf.v0[off], INTR)
        x1 = fp.normalize(gf.u1[off], gf.v1[off], INTR)
        epi = fp.epipolar_distance_px(x0, x1, R, T / H, INTR["fx"])
        self.assertLess(float(np.nanmax(epi)), 1e-6)
        st = fp.static_points(gf, mask, INTR, R, T / H, H,
                              fp.StaticConfig(parallax_min_deg=0.2))
        self.assertGreater(st["n_static"], 100)
        np.testing.assert_allclose(st["z"], 25.0, rtol=1e-8)
        self.assertTrue(np.all(gf.v0[st["index"]] < 190))
        # a moving point (shifted match) fails the epipolar gate
        arrays2 = {k: v.copy() for k, v in arrays.items()}
        arrays2["flow"][:40] += np.array([0.0, 3.0])
        gf2 = fp.grid_flow_from_arrays(arrays2)
        st2 = fp.static_points(gf2, mask, INTR, R, T / H, H,
                               fp.StaticConfig(parallax_min_deg=0.2))
        self.assertLess(st2["n_static"], st["n_static"] - 1000)

    def test_huber_capped(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(0.02, 0.12, 1500)
        y = 40.0 * x + 0.3 + rng.normal(scale=0.05, size=x.size)
        for affine in (False, True):
            a = fp.huber_fit_capped(x, y, affine, init_max_points=2000)
            b = huber_fit(x, y, affine)
            self.assertEqual((a.a, a.b, a.iterations), (b.a, b.b, b.iterations))
        x = rng.uniform(0.02, 0.12, 9000)
        y = 40.0 * x + 0.3 + rng.normal(scale=0.01, size=x.size)
        f = fp.huber_fit_capped(x, y, True, init_max_points=2000)
        self.assertAlmostEqual(f.a, 40.0, delta=0.1)
        self.assertAlmostEqual(f.b, 0.3, delta=0.01)
        self.assertEqual(f.n, 9000)


class TestSkewBatch(unittest.TestCase):
    def test_equals_skew(self):
        from metric_grounding.geometry.homography import skew, skew_batch
        w = np.random.default_rng(1).normal(size=(50, 3))
        w[0] = 0.0
        ref = np.array([skew(v) for v in w])
        got = skew_batch(w)
        self.assertEqual(got.tobytes(), ref.tobytes())
        self.assertEqual((-got).tobytes(), (-ref).tobytes())


if __name__ == "__main__":
    unittest.main()
