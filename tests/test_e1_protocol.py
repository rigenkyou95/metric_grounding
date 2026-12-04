"""E1 building blocks: standard_eigen evaluation, oracle scales, Eigen split, E1 config."""

import unittest
from pathlib import Path

import numpy as np

from metric_grounding.data.splits import read_split_file, select_subset
from metric_grounding.eval.metrics import compute_metrics
from metric_grounding.eval.oracles import ORACLE_KINDS, oracle_scale, oracle_scales
from metric_grounding.eval.protocols import (STANDARD_EIGEN, STANDARD_EIGEN_MD2RANGE,
                                             evaluate_standard_frame, get_protocol,
                                             standard_eigen_mask)
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
PATHS = load_yaml(REPO / "configs" / "paths.yaml")
E1 = load_yaml(REPO / "configs" / "protocols" / "eigen_kitti_e1.yaml")


def _frame(h=375, w=1242, seed=0):
    rng = np.random.default_rng(seed)
    gt = rng.uniform(2, 70, size=(h, w))
    gt[rng.random((h, w)) < 0.9] = 0.0  # sparse LiDAR
    return gt


class TestStandardEigenFrame(unittest.TestCase):
    def test_failures_counted_and_intersection_used(self):
        gt = _frame()
        mask = standard_eigen_mask(gt)
        ys, xs = np.nonzero(mask)
        a = gt * 1.1
        b = gt * 0.8
        a[ys[:7], xs[:7]] = np.nan      # 7 failures of a
        b[ys[5:12], xs[5:12]] = -1.0    # 7 failures of b, 2 shared with a
        out = evaluate_standard_frame(gt, {"a": a, "b": b})
        n = int(mask.sum())
        self.assertEqual(out["gt_pixels"], n)
        self.assertEqual(out["a_failed_pixels"], 7)
        self.assertEqual(out["b_failed_pixels"], 7)
        self.assertAlmostEqual(out["a_failed_frac"], 7 / n)
        self.assertEqual(out["common_pixels"], n - 12)
        self.assertAlmostEqual(out["a_AbsRel"], 0.1, places=12)
        self.assertAlmostEqual(out["b_AbsRel"], 0.2, places=12)

    def test_single_method_metrics_equal_direct_computation(self):
        gt = _frame(seed=1)
        pred = gt * np.random.default_rng(2).uniform(0.5, 1.5, gt.shape)
        out = evaluate_standard_frame(gt, {"p": pred})
        m = standard_eigen_mask(gt)
        ref = compute_metrics(gt[m], pred[m], 1.0, 80.0)
        for k, v in ref.items():
            self.assertEqual(out[f"p_{k}"], v)
        self.assertEqual(out["p_failed_pixels"], 0)

    def test_zero_prediction_is_failure(self):
        gt = _frame(seed=3)
        pred = gt.copy()
        m = standard_eigen_mask(gt)
        y, x = np.argwhere(m)[0]
        pred[y, x] = 0.0
        self.assertEqual(evaluate_standard_frame(gt, {"p": pred})["p_failed_pixels"], 1)

    def test_too_few_pixels(self):
        gt = np.zeros((375, 1242))
        gt[200, 100:140] = 10.0  # 40 < 50
        with self.assertRaises(ValueError):
            evaluate_standard_frame(gt, {"p": gt})
        gt[200, 100:200] = 10.0
        pred = gt.copy()
        pred[200, 100:160] = np.inf  # intersection 40 < 50
        with self.assertRaises(ValueError):
            evaluate_standard_frame(gt, {"p": pred})

    def test_md2range_protocol(self):
        p = get_protocol("standard_eigen_md2range")
        self.assertIs(p, STANDARD_EIGEN_MD2RANGE)
        gt = _frame(seed=4)
        gt[200:202, 100:300] = 0.5  # inside the md2 range only
        self.assertGreater(int(standard_eigen_mask(gt, p).sum()),
                           int(standard_eigen_mask(gt, STANDARD_EIGEN).sum()))
        self.assertEqual((p.clip_min_m, p.clip_max_m), (1e-3, 80.0))


class TestOracles(unittest.TestCase):
    def test_exact_scale_recovered_by_all_kinds(self):
        gt = np.random.default_rng(5).uniform(1, 80, 1000)
        for k, s in oracle_scales(gt, gt / 3.0).items():
            self.assertAlmostEqual(s, 3.0, places=12, msg=k)

    def test_kinds_differ_where_expected(self):
        gt = np.array([1.0, 2.0, 10.0])
        pred = np.array([1.0, 1.0, 1.0])
        self.assertEqual(oracle_scale(gt, pred, "median_ratio"), 2.0)
        self.assertEqual(oracle_scale(gt, pred, "ratio_of_medians"), 2.0)
        self.assertAlmostEqual(oracle_scale(gt, pred, "log_ls"), 20.0 ** (1 / 3), places=12)
        pred = np.array([1.0, 4.0, 2.0])  # ratios 1, 0.5, 5 -> median 1; medians 2 / 2 -> 1
        self.assertEqual(oracle_scale(gt, pred, "median_ratio"), 1.0)
        gt2, pred2 = np.array([1.0, 3.0, 4.0]), np.array([4.0, 1.0, 2.0])
        self.assertEqual(oracle_scale(gt2, pred2, "median_ratio"), 2.0)       # 0.25, 3, 2
        self.assertEqual(oracle_scale(gt2, pred2, "ratio_of_medians"), 1.5)   # 3 / 2

    def test_pooled_equals_concatenation(self):
        rng = np.random.default_rng(6)
        g1, g2 = rng.uniform(1, 80, 300), rng.uniform(1, 80, 500)
        p1, p2 = g1 * 0.5, g2 * 0.25
        pooled = oracle_scale(np.concatenate([g1, g2]), np.concatenate([p1, p2]))
        self.assertEqual(pooled, 4.0)  # 500 of 800 ratios are 4

    def test_input_checks(self):
        for gt, pred in ((np.array([]), np.array([])), (np.ones(3), np.ones(2)),
                         (np.ones(3), np.array([1.0, 0.0, 1.0])),
                         (np.array([1.0, np.nan, 1.0]), np.ones(3)), (np.ones((2, 2)),
                                                                     np.ones((2, 2)))):
            with self.assertRaises(ValueError):
                oracle_scale(gt, pred)
        with self.assertRaises(ValueError):
            oracle_scale(np.ones(3), np.ones(3), "mean")
        self.assertEqual(set(ORACLE_KINDS), {"median_ratio", "log_ls", "ratio_of_medians"})


SPLIT_FILE = Path(PATHS["monodepth2"]["eigen_test_files"])


@unittest.skipUnless(SPLIT_FILE.is_file(), "Eigen split file not available")
class TestEigenSplit(unittest.TestCase):
    def test_split_matches_config(self):
        self.assertEqual(sha256_file(SPLIT_FILE), E1["split"]["file_sha256"])
        entries = read_split_file(SPLIT_FILE)
        self.assertEqual(len(entries), E1["split"]["frames"])
        self.assertEqual(len({e.drive for e in entries}), E1["split"]["drives"])
        self.assertEqual({e.side for e in entries}, {"l"})
        self.assertEqual([e.index for e in entries], list(range(697)))

    def test_dev_sequences_membership(self):
        entries = read_split_file(SPLIT_FILE)
        drives = [e.drive for e in entries]
        self.assertEqual(drives.count("2011_09_26_drive_0005_sync"), 0)
        self.assertEqual(drives.count("2011_09_26_drive_0009_sync"), 25)
        sub = E1["split"]["subsets"]["excl_dev"]["exclude_drives"]
        self.assertEqual(len(select_subset(entries, sub)), 672)
        with self.assertRaises(ValueError):
            select_subset(entries, ["2011_09_26_drive_0005_sync"])


class TestE1Config(unittest.TestCase):
    def test_protocol_names_exist(self):
        ev = E1["evaluation"]
        for name in [ev["primary"], *ev["secondary"]]:
            self.assertTrue(get_protocol(name).implemented)
            self.assertEqual(get_protocol(name).gt_projection, E1["ground_truth"]["projection"])
        self.assertIn(E1["oracles"]["primary"], ORACLE_KINDS)
        self.assertTrue(set(E1["oracles"]["sensitivity"]) <= set(ORACLE_KINDS))
        self.assertEqual(E1["status"], "draft")


if __name__ == "__main__":
    unittest.main()
