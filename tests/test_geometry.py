import math
import unittest

import numpy as np

from metric_grounding.geometry.anchors import (camera_z_depth, estimate_geometry_anchors,
                                               horizon_row)
from metric_grounding.geometry.alignment import (estimate_scale_candidate, iqr_keep_mask,
                                                 rel_from_raw)
from metric_grounding.geometry.support import sample_support_points

# KITTI 2011_09_26 P_rect_02 values (reproducibility_verified/camera.json).
FY, CY = 721.5377, 172.854
H_KITTI = 1.65
IMG_H, IMG_W = 375, 1242


def ground_point_pixel_row(dist_fwd, cam_height, pitch_rad, fy=FY, cy=CY):
    """Pixel row and camera-Z of a road point at forward distance ``dist_fwd``.

    Independent forward model: camera at height H, rotated down by pitch.
    Camera axes: Z forward (optical axis), Y down.
    """
    z_cam = dist_fwd * math.cos(pitch_rad) + cam_height * math.sin(pitch_rad)
    y_cam = cam_height * math.cos(pitch_rad) - dist_fwd * math.sin(pitch_rad)
    return cy + fy * y_cam / z_cam, z_cam


class TestCameraZ(unittest.TestCase):
    def test_matches_forward_model_at_zero_and_nonzero_pitch(self):
        for pitch_deg in (-2.0, 0.0, 1.996, 3.0):
            p = math.radians(pitch_deg)
            for dist in (5.0, 8.0, 20.0, 40.0, 80.0):
                y, z_true = ground_point_pixel_row(dist, H_KITTI, p)
                z, _, _ = camera_z_depth(y, FY, CY, H_KITTI, p)
                self.assertAlmostEqual(z, z_true, delta=1e-9 * z_true,
                                       msg=f"pitch={pitch_deg} dist={dist}")

    def test_pitch_zero_equals_h_over_tan(self):
        for y in np.linspace(CY + 5, IMG_H - 1, 50):
            z, alpha, theta = camera_z_depth(y, FY, CY, H_KITTI, 0.0)
            self.assertAlmostEqual(z, H_KITTI / math.tan(theta), delta=1e-9 * z)

    def test_nonzero_pitch_differs_from_h_over_tan(self):
        p = math.radians(2.0)
        z, alpha, theta = camera_z_depth(CY + 30, FY, CY, H_KITTI, p)
        self.assertGreater(abs(z - H_KITTI / math.tan(theta)), 1e-3)

    def test_pitch_sign_downward_positive(self):
        # Same pixel row: a camera pitched down sees a nearer road point.
        y = CY + 40
        z0, _, _ = camera_z_depth(y, FY, CY, H_KITTI, 0.0)
        z_down, _, _ = camera_z_depth(y, FY, CY, H_KITTI, math.radians(1.0))
        z_up, _, _ = camera_z_depth(y, FY, CY, H_KITTI, math.radians(-1.0))
        self.assertLess(z_down, z0)
        self.assertGreater(z_up, z0)

    def test_horizon_row(self):
        self.assertAlmostEqual(horizon_row(FY, CY, 0.0), CY)
        self.assertLess(horizon_row(FY, CY, 2.0), CY)  # pitched down: horizon moves up


class TestAnchors(unittest.TestCase):
    def _anchors(self, pts, **kw):
        args = dict(fy=FY, cy=CY, cam_height=H_KITTI, pitch_deg=0.0, img_h=IMG_H,
                    img_w=IMG_W, anchor_min_m=8.0, anchor_max_m=40.0)
        args.update(kw)
        return estimate_geometry_anchors(np.array(pts, dtype=np.int32).reshape(-1, 2), **args)

    def test_empty(self):
        p, z, d = self._anchors([])
        self.assertEqual(p.shape, (0, 2))
        self.assertEqual(p.dtype, np.int32)
        self.assertEqual(z.dtype, np.float32)
        self.assertEqual(d["reason"], "no_support_points")

    def test_values_and_dtypes(self):
        ys = list(range(int(CY) + 31, IMG_H, 8))
        p, z, _ = self._anchors([[600, y] for y in ys])
        self.assertTrue(len(z) > 0)
        for (x, y), zz in zip(p, z):
            ref, _, _ = camera_z_depth(y, FY, CY, H_KITTI, 0.0)
            self.assertEqual(zz, np.float32(ref))
            self.assertTrue(8.0 <= zz <= 40.0)

    def test_out_of_image_dropped(self):
        y = int(CY) + 60
        p, z, _ = self._anchors([[-1, y], [IMG_W, y], [10, IMG_H], [10, -1], [10, y]])
        self.assertEqual(p.tolist(), [[10, y]])

    def test_anchor_range_inclusive_bounds(self):
        y = int(CY) + 60
        zref, _, _ = camera_z_depth(y, FY, CY, H_KITTI, 0.0)
        _, z, _ = self._anchors([[10, y]], anchor_min_m=zref, anchor_max_m=zref)
        self.assertEqual(len(z), 1)
        _, z, _ = self._anchors([[10, y]], anchor_min_m=math.nextafter(zref, math.inf),
                                anchor_max_m=100.0)
        self.assertEqual(len(z), 0)
        _, z, _ = self._anchors([[10, y]], anchor_min_m=0.0,
                                anchor_max_m=math.nextafter(zref, -math.inf))
        self.assertEqual(len(z), 0)

    def test_theta_threshold(self):
        # Rows at or above the 0.5 deg ray are dropped even with a huge anchor range.
        y_lim = CY + FY * math.tan(math.radians(0.5))  # about 6.3 px below cy
        rows_above = [r for r in range(int(CY) - 5, int(math.floor(y_lim)) + 1)]
        p, z, _ = self._anchors([[10, r] for r in rows_above], anchor_min_m=0.0,
                                anchor_max_m=1e9, z_sanity_max_inclusive_m=1e9)
        self.assertEqual(len(z), 0)
        r_ok = int(math.floor(y_lim)) + 1
        p, z, _ = self._anchors([[10, r_ok]], anchor_min_m=0.0, anchor_max_m=1e9,
                                z_sanity_max_inclusive_m=1e9)
        self.assertEqual(len(z), 1)

    def test_sanity_range(self):
        # z > 200 m dropped even if the anchor range allows it (H = 3 m, theta just > 0.5 deg).
        r = int(math.floor(CY + FY * math.tan(math.radians(0.5)))) + 1
        zbig, _, _ = camera_z_depth(r, FY, CY, 3.0, 0.0)
        self.assertGreater(zbig, 200.0)
        _, z, _ = self._anchors([[10, r]], cam_height=3.0, anchor_min_m=0.0, anchor_max_m=1e9)
        self.assertEqual(len(z), 0)
        # z <= 0.5 m dropped (H = 0.1 m, bottom row).
        zsmall, _, _ = camera_z_depth(IMG_H - 1, FY, CY, 0.1, 0.0)
        self.assertLessEqual(zsmall, 0.5)
        _, z, _ = self._anchors([[10, IMG_H - 1]], cam_height=0.1, anchor_min_m=0.0)
        self.assertEqual(len(z), 0)


class TestSupportSampling(unittest.TestCase):
    def test_full_road_no_lane(self):
        h, w = 100, 200
        road = np.zeros((h, w), np.uint8)
        road[50:, 40:160] = 255
        lane = np.zeros_like(road)
        pts, dbg = sample_support_points(road, lane, y_ratio0=0.5, step_y_px=8,
                                         step_x_px=12, center_width_ratio=0.5)
        rows = sorted({int(y) for _, y in pts}, reverse=True)
        self.assertEqual(rows, list(range(99, 49, -8)))  # 99, 91, ..., 51; row 50 not hit
        # extent 120 px, centre 99.5, half 30 -> columns int(69.5)=69 .. int(129.5)=129
        xs = sorted({int(x) for x, y in pts if y == 99})
        self.assertEqual(xs, list(range(69, 130, 12)))
        self.assertEqual(dbg["num_points"], len(pts))

    def test_lane_median_moves_band(self):
        h, w = 40, 200
        road = np.zeros((h, w), np.uint8)
        road[:, 0:200] = 1
        lane = np.zeros_like(road)
        lane[:, 150] = 1
        lane[:, 152] = 1  # median 151
        pts, _ = sample_support_points(road, lane, y_ratio0=0.9, step_y_px=8)
        xs = sorted({int(x) for x, y in pts})
        # extent 200, half 50 -> 101 .. min(199, 201)
        self.assertEqual(xs[0], 101)
        self.assertLessEqual(xs[-1], 199)

    def test_single_lane_pixel_falls_back_to_road_centre(self):
        road = np.ones((10, 100), np.uint8)
        lane = np.zeros_like(road)
        lane[:, 90] = 1  # only one lane pixel per row (< 2)
        pts, _ = sample_support_points(road, lane, y_ratio0=0.0, step_y_px=8)
        xs = sorted({int(x) for x, y in pts})
        self.assertEqual(xs[0], int(49.5 - 25.0))

    def test_narrow_rows_skipped(self):
        road = np.zeros((20, 100), np.uint8)
        road[:, 10:29] = 1  # 19 px < 20
        pts, dbg = sample_support_points(road, np.zeros_like(road), y_ratio0=0.0)
        self.assertEqual(len(pts), 0)
        self.assertEqual(pts.shape, (0, 2))
        self.assertTrue(all(c == 0 for c in dbg["row_counts"]))

    def test_mask_encodings_equivalent(self):
        rng = np.random.default_rng(0)
        road = rng.random((60, 120)) > 0.3
        lane = rng.random((60, 120)) > 0.95
        a, _ = sample_support_points(road, lane, y_ratio0=0.2)
        b, _ = sample_support_points(road.astype(np.uint8), lane.astype(np.uint8), y_ratio0=0.2)
        c, _ = sample_support_points(road.astype(np.uint8) * 255,
                                     lane.astype(np.uint8) * 255, y_ratio0=0.2)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            sample_support_points(np.ones((5, 5)), np.ones((5, 6)))


class TestRelFromRaw(unittest.TestCase):
    def test_values(self):
        raw = np.array([[2.0, 0.5, 1e-7, 0.0], [-1.0, np.nan, np.inf, 4.0]], np.float32)
        rel = rel_from_raw(raw)
        self.assertEqual(rel.dtype, np.float32)
        np.testing.assert_array_equal(
            rel, np.array([[0.5, 2.0, 1e6, 0.0], [0.0, 0.0, 0.0, 0.25]], np.float32))


class TestIQR(unittest.TestCase):
    def test_outlier_removed(self):
        v = np.array([10, 11, 12, 13, 14, 100], np.float32)
        keep = iqr_keep_mask(v)
        self.assertEqual(keep.tolist(), [True] * 5 + [False])

    def test_degenerate_keeps_all(self):
        v = np.array([5, 5, 5, 5, 50], np.float32)  # Q1 = Q3 = 5
        self.assertTrue(iqr_keep_mask(v).all())

    def test_empty(self):
        self.assertEqual(iqr_keep_mask(np.array([])).shape, (0,))

    def test_bounds_inclusive(self):
        # n = 12, linear percentiles: Q1 = 0, Q3 = 1, IQR = 1 -> keep [-1.5, 2.5]
        v = np.array([-1.5, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2.5], np.float64)
        self.assertEqual((np.percentile(v, 25), np.percentile(v, 75)), (0.0, 1.0))
        self.assertTrue(iqr_keep_mask(v).all())
        v2 = v.copy()
        v2[-1] = 2.5000001
        self.assertEqual(iqr_keep_mask(v2).tolist(), [True] * 11 + [False])

    def test_matches_definition_on_random_data(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            v = rng.standard_t(2, size=200).astype(np.float32)
            q1, q3 = np.percentile(v, 25), np.percentile(v, 75)
            iqr = q3 - q1
            np.testing.assert_array_equal(iqr_keep_mask(v),
                                          (v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr))


class TestScaleCandidate(unittest.TestCase):
    def _setup(self, n=20, scale=40.0):
        rel = np.full((50, 50), 0.5, np.float32)
        pts = np.array([[i, 30] for i in range(n)], np.int32)
        z = np.full(n, scale * 0.5, np.float32)
        return pts, z, rel

    def test_constant_ratio(self):
        pts, z, rel = self._setup()
        s, d = estimate_scale_candidate(pts, z, rel)
        self.assertAlmostEqual(s, 20.0 / (0.5 + 1e-8), places=4)
        self.assertEqual(d["reason"], "ok")
        self.assertEqual((d["n_raw"], d["n_filt"]), (20, 20))

    def test_outlier_robust(self):
        pts, _, rel = self._setup()
        z = np.linspace(19.0, 21.0, 20).astype(np.float32)  # ratios spread around 40
        z[0] = 1000.0
        s, d = estimate_scale_candidate(pts, z, rel)
        self.assertEqual(d["n_filt"], 19)
        expected = float(np.median((z[1:].astype(np.float64) / (0.5 + 1e-8)).astype(np.float32)))
        self.assertEqual(s, expected)

    def test_identical_ratios_keep_outlier(self):
        # Documented legacy behaviour: if IQR == 0 the filter keeps everything.
        pts, z, rel = self._setup()
        z = z.copy()
        z[0] = 1000.0
        s, d = estimate_scale_candidate(pts, z, rel)
        self.assertEqual(d["n_filt"], 20)

    def test_min_ratios_before_iqr(self):
        pts, z, rel = self._setup(n=7)
        s, d = estimate_scale_candidate(pts, z, rel, min_ratios=8)
        self.assertIsNone(s)
        self.assertEqual(d["reason"], "too_few_ratio_points")

    def test_min_ratios_after_iqr(self):
        rel = np.full((10, 10), 1.0, np.float32)
        pts = np.array([[i, 0] for i in range(8)], np.int32)
        z = np.array([10, 10, 10, 11, 11, 12, 12, 500], np.float32)  # 500 is removed
        s, d = estimate_scale_candidate(pts, z, rel, min_ratios=8)
        self.assertIsNone(s)
        self.assertEqual(d["reason"], "too_few_after_iqr")
        self.assertEqual((d["n_raw"], d["n_filt"]), (8, 7))

    def test_invalid_relative_depth_and_bounds_skipped(self):
        pts, z, rel = self._setup(n=10)
        rel = rel.copy()
        rel[30, 0] = 0.0
        rel[30, 1] = np.nan
        rel[30, 2] = 1e-9
        pts = np.vstack([pts, [[60, 0], [0, -1]]]).astype(np.int32)
        z = np.append(z, [1.0, 1.0]).astype(np.float32)
        s, d = estimate_scale_candidate(pts, z, rel, min_ratios=7)
        self.assertEqual(d["n_raw"], 7)

    def test_empty(self):
        s, d = estimate_scale_candidate(np.zeros((0, 2), np.int32), np.zeros(0, np.float32),
                                        np.ones((5, 5), np.float32))
        self.assertIsNone(s)
        self.assertEqual(d["reason"], "no_geo_points")


if __name__ == "__main__":
    unittest.main()
