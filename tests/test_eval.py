"""Unit tests for crops, validity masks, metrics and paired evaluation."""

import unittest

import numpy as np

from metric_grounding.eval.crops import crop_bounds, crop_mask
from metric_grounding.eval.metrics import (clip_fractions, common_valid_mask, compute_metrics,
                                           evaluate_paired_frame, gt_valid_mask, mask_sha256,
                                           mean_over_frames, positive_valid_mask)
from metric_grounding.eval.protocols import (LEGACY_PAIRED, STANDARD_EIGEN, get_protocol,
                                             legacy_paired_mask, standard_eigen_mask)
from metric_grounding.geometry.alignment import rel_from_raw
from metric_grounding.legacy_v1.candidate_depth import scaled_depth_from_raw


class TestCrops(unittest.TestCase):
    def test_garg_kitti_size(self):
        # 0.40810811*375=153.04, 0.99189189*375=371.96, 0.03594771*1242=44.65, *0.96405229=1197.35
        self.assertEqual(crop_bounds(375, 1242, "garg"), (153, 371, 44, 1197))

    def test_eigen_kitti_size(self):
        # 0.3324324*375=124.66, 0.91351351*375=342.57
        self.assertEqual(crop_bounds(375, 1242, "eigen"), (124, 342, 44, 1197))

    def test_mask_matches_bounds(self):
        m = crop_mask(375, 1242, "garg")
        self.assertEqual(m.dtype, np.bool_)
        self.assertEqual(int(m.sum()), (371 - 153) * (1197 - 44))
        self.assertTrue(m[153, 44] and m[370, 1196])
        self.assertFalse(m[152, 44] or m[371, 44] or m[153, 43] or m[153, 1197])

    def test_none_and_unknown(self):
        self.assertTrue(crop_mask(4, 5, "none").all())
        with self.assertRaises(ValueError):
            crop_mask(4, 5, "kitti")


class TestMasks(unittest.TestCase):
    def test_gt_bounds_strict(self):
        gt = np.array([[np.nan, 0.5, 1.0, 1.0001], [40.0, 79.999, 80.0, np.inf]])
        np.testing.assert_array_equal(
            gt_valid_mask(gt), [[False, False, False, True], [True, True, False, False]])

    def test_positive_valid(self):
        v = np.array([np.nan, -1.0, 0.0, 1e-8, 2e-8, np.inf, 3.0])
        np.testing.assert_array_equal(positive_valid_mask(v, 1e-8),
                                      [False, False, False, False, True, False, True])

    def test_common_mask_and_crop(self):
        gt = np.full((375, 1242), 10.0)
        pred_ok = np.ones_like(gt, dtype=bool)
        pred_ok[200, 600] = False
        m = common_valid_mask(gt, [pred_ok], crop="garg")
        self.assertEqual(int(m.sum()), (371 - 153) * (1197 - 44) - 1)
        self.assertFalse(m[0, 0])

    def test_common_mask_rejects_bad_condition(self):
        gt = np.ones((3, 3)) * 5
        with self.assertRaises(ValueError):
            common_valid_mask(gt, [np.ones((3, 3))], crop="none")  # not bool
        with self.assertRaises(ValueError):
            common_valid_mask(gt, [np.ones((2, 3), bool)], crop="none")

    def test_mask_sha256_is_raw_bytes(self):
        import hashlib
        m = np.zeros((2, 3), bool)
        m[1, 2] = True
        self.assertEqual(mask_sha256(m), hashlib.sha256(bytes([0, 0, 0, 0, 0, 1])).hexdigest())
        self.assertEqual(mask_sha256(np.asfortranarray(m)), mask_sha256(m))


class TestMetrics(unittest.TestCase):
    def test_perfect(self):
        gt = np.array([2.0, 10.0, 50.0])
        r = compute_metrics(gt, gt.copy())
        for k in ("AbsRel", "SqRel", "RMSE", "RMSElog"):
            self.assertEqual(r[k], 0.0)
        for k in ("delta1", "delta2", "delta3"):
            self.assertEqual(r[k], 1.0)

    def test_hand_computed(self):
        gt = np.array([10.0, 20.0])
        pred = np.array([12.0, 15.0])
        r = compute_metrics(gt, pred)
        self.assertAlmostEqual(r["AbsRel"], (0.2 + 0.25) / 2, places=15)
        self.assertAlmostEqual(r["SqRel"], (4 / 10 + 25 / 20) / 2, places=15)
        self.assertAlmostEqual(r["RMSE"], np.sqrt((4 + 25) / 2), places=15)
        self.assertAlmostEqual(
            r["RMSElog"], np.sqrt((np.log(10 / 12) ** 2 + np.log(20 / 15) ** 2) / 2), places=15)
        # ratios 1.2 and 1.333: delta1 counts only 1.2
        self.assertEqual(r["delta1"], 0.5)
        self.assertEqual(r["delta2"], 1.0)

    def test_delta_threshold_strict(self):
        r = compute_metrics(np.array([10.0]), np.array([12.5]))  # ratio exactly 1.25
        self.assertEqual(r["delta1"], 0.0)

    def test_clipping_applied_to_both(self):
        r = compute_metrics(np.array([10.0, 79.0]), np.array([0.2, 500.0]))
        # pred clipped to 1 and 80
        self.assertAlmostEqual(r["AbsRel"], (9 / 10 + 1 / 79) / 2, places=15)
        f = clip_fractions(np.array([0.2, 500.0, 5.0, 80.0]))
        self.assertEqual(f, {"clip_low_frac": 0.25, "clip_high_frac": 0.25})

    def test_float32_input_upcast(self):
        gt = np.array([10.1, 20.3], dtype=np.float32)
        pred = np.array([12.7, 15.1], dtype=np.float32)
        self.assertEqual(compute_metrics(gt, pred),
                         compute_metrics(gt.astype(np.float64), pred.astype(np.float64)))

    def test_errors(self):
        with self.assertRaises(ValueError):
            compute_metrics(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            compute_metrics(np.ones(2), np.ones(3))

    def test_mean_over_frames(self):
        rows = [{"a": 1.0}, {"a": 2.0}, {"a": 6.0}]
        self.assertEqual(mean_over_frames(rows, ["a"]), {"a": 3.0})


class TestPaired(unittest.TestCase):
    def test_identical_pixels_for_all_methods(self):
        rng = np.random.default_rng(0)
        gt = rng.uniform(2, 70, size=(20, 30))
        a = gt * 1.1
        b = gt * 0.8
        b[5, 5] = np.nan
        mask = common_valid_mask(gt, [positive_valid_mask(a, 1e-8), positive_valid_mask(b, 1e-8)],
                                 crop="none")
        out = evaluate_paired_frame(gt, {"a": a, "b": b}, mask)
        self.assertEqual(out["common_pixels"], 20 * 30 - 1)
        self.assertAlmostEqual(out["a_AbsRel"], 0.1, places=12)
        self.assertAlmostEqual(out["b_AbsRel"], 0.2, places=12)

    def test_min_valid_pixels(self):
        gt = np.full((5, 5), 10.0)
        with self.assertRaises(ValueError):
            evaluate_paired_frame(gt, {"a": gt}, np.ones((5, 5), bool), min_valid_pixels=26)


class TestProtocols(unittest.TestCase):
    def test_registry(self):
        self.assertIs(get_protocol("legacy_paired"), LEGACY_PAIRED)
        self.assertIs(get_protocol("standard_eigen"), STANDARD_EIGEN)
        with self.assertRaises(ValueError):
            get_protocol("eigen")

    def test_both_use_garg_crop(self):
        self.assertEqual(LEGACY_PAIRED.crop, "garg")
        self.assertEqual(STANDARD_EIGEN.crop, "garg")
        self.assertEqual(LEGACY_PAIRED.raw_min_exclusive, 1e-6)
        self.assertIsNone(STANDARD_EIGEN.raw_min_exclusive)
        self.assertTrue(LEGACY_PAIRED.implemented)
        self.assertTrue(STANDARD_EIGEN.implemented)
        self.assertEqual(LEGACY_PAIRED.gt_projection, "legacy_v1")
        self.assertEqual(STANDARD_EIGEN.gt_projection, "monodepth2")

    def test_legacy_paired_mask_depends_on_raw_and_preds(self):
        gt = np.full((375, 1242), 10.0)
        raw = np.full_like(gt, 0.1)
        raw[200, 100] = 0.0       # raw zero -> excluded
        raw[201, 100] = 1e-6      # raw at threshold -> excluded (strict)
        pred = np.full_like(gt, 5.0)
        pred[202, 100] = np.nan   # invalid prediction -> excluded
        m = legacy_paired_mask(gt, raw, {"a": pred})
        self.assertEqual(int(m.sum()), (371 - 153) * (1197 - 44) - 3)
        self.assertFalse(m[200, 100] or m[201, 100] or m[202, 100])
        np.testing.assert_array_equal(m & ~crop_mask(375, 1242, "garg"), False)

    def test_standard_eigen_mask_is_gt_only(self):
        gt = np.full((375, 1242), 10.0)
        gt[200, 100] = 80.0      # upper bound is exclusive
        gt[201, 100] = np.nan
        m = standard_eigen_mask(gt)
        self.assertEqual(int(m.sum()), (371 - 153) * (1197 - 44) - 2)
        with self.assertRaises(ValueError):
            standard_eigen_mask(gt, LEGACY_PAIRED)


class TestScaledDepth(unittest.TestCase):
    def test_division_and_invalid(self):
        raw = np.array([0.5, 0.0, 1e-6, 2e-6, np.nan, -1.0], dtype=np.float32)
        d = scaled_depth_from_raw(raw, 3.0)
        self.assertEqual(d.dtype, np.float64)
        self.assertEqual(d[0], 6.0)
        self.assertTrue(np.isnan(d[[1, 2, 4, 5]]).all())
        self.assertEqual(d[3], 3.0 / np.float64(np.float32(2e-6)))

    def test_consistent_with_rel_from_raw(self):
        raw = np.random.default_rng(1).uniform(0.01, 0.3, size=1000).astype(np.float32)
        np.testing.assert_allclose(scaled_depth_from_raw(raw, 7.0),
                                   7.0 * rel_from_raw(raw).astype(np.float64), rtol=1e-6)

    def test_bad_scale(self):
        for s in (0.0, -1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                scaled_depth_from_raw(np.ones(3), s)


if __name__ == "__main__":
    unittest.main()
