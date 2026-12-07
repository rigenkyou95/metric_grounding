"""E1-4 headroom computation (eval/headroom.py) on synthetic frames."""

import unittest

import numpy as np

from metric_grounding.eval.headroom import frame_values, headroom_rows, summarize
from metric_grounding.eval.protocols import STANDARD_EIGEN

H, W = 375, 1242


def _gt(seed):
    rng = np.random.default_rng(seed)
    gt = np.zeros((H, W), np.float32)
    ys = rng.integers(200, H, 3000)
    xs = rng.integers(50, W - 50, 3000)
    gt[ys, xs] = rng.uniform(2, 70, 3000).astype(np.float32)
    return gt


class TestFrameValues(unittest.TestCase):
    def test_intersection_and_failures(self):
        gt = _gt(0)
        a = gt * 1.1 + 0.5
        b = a.copy()
        idx = np.argwhere(standard_eigen_pixels(gt))[:10]
        b[idx[:, 0], idx[:, 1]] = np.nan
        fv = frame_values(gt, {"a": a, "b": b}, STANDARD_EIGEN, "d", "f", 0)
        n_gt = int(standard_eigen_pixels(gt).sum())
        self.assertEqual(fv.gt_pixels, n_gt)
        self.assertEqual(fv.common_pixels, n_gt - 10)
        self.assertEqual(fv.failed_pixels, {"a": 0, "b": 10})
        self.assertEqual(fv.gt.shape, fv.preds["a"].shape)

    def test_too_few_pixels(self):
        gt = np.zeros((H, W), np.float32)
        gt[300, 600] = 10
        self.assertIsNone(frame_values(gt, {"a": gt + 1}, STANDARD_EIGEN, "d", "f", 0))


def standard_eigen_pixels(gt):
    from metric_grounding.eval.protocols import standard_eigen_mask
    return standard_eigen_mask(gt, STANDARD_EIGEN)


class TestHeadroom(unittest.TestCase):
    def _frames(self):
        frames = []
        # drive d1: constant scale 1.2 -> drive oracle == frame oracle (exact)
        # drive d2: per-frame scales 0.8 / 1.25 -> drive oracle worse than frame oracle
        for i, (d, s) in enumerate([("d1", 1.2), ("d1", 1.2), ("d2", 0.8), ("d2", 1.25)]):
            gt = _gt(i)
            pred = np.where(gt > 0, gt / s, 0).astype(np.float32)
            frames.append(frame_values(gt, {"m": pred}, STANDARD_EIGEN, d, f"{i:010d}", i))
        return frames

    def test_oracles(self):
        frames = self._frames()
        subsets = {"all": {"d1", "d2"}, "excl": {"d1"}}
        rows, scales = headroom_rows(frames, STANDARD_EIGEN, subsets)
        get = lambda f, v, k="median_ratio": [r for r in rows if r["frame"] == f  # noqa: E731
                                              and r["variant"] == v and r["kind"] == k][0]
        for f in range(4):
            fr = get(f"{f:010d}", "oracle_frame")
            self.assertAlmostEqual(fr["AbsRel"], 0.0, places=6)
            self.assertGreater(get(f"{f:010d}", "raw", "")["AbsRel"], 0.05)
        self.assertAlmostEqual(get("0000000000", "oracle_drive")["AbsRel"], 0.0, places=6)
        self.assertGreater(get("0000000002", "oracle_drive")["AbsRel"], 0.05)
        # global[excl] exists only for d1 frames
        self.assertEqual(len([r for r in rows if r["variant"] == "oracle_global[excl]"
                              and r["kind"] == "median_ratio"]), 2)
        ds = {r["group"]: r["scale"] for r in scales
              if r["level"] == "drive" and r["kind"] == "median_ratio"}
        self.assertAlmostEqual(ds["d1"], 1.2, places=5)

        summ = summarize(rows, subsets, STANDARD_EIGEN.name)
        h = summ["excl"]["hypotheses"]["m|median_ratio"]
        self.assertAlmostEqual(h["H1_rel_reduction_frame"], 1.0, places=5)
        self.assertAlmostEqual(h["H1b_drive_share_of_gain"], 1.0, places=5)
        h = summ["all"]["hypotheses"]["m|median_ratio"]
        self.assertLess(h["H1b_drive_share_of_gain"], 1.0)
        self.assertEqual(summ["all"]["frames"], 4)
        self.assertEqual(summ["excl"]["frames"], 2)
        self.assertEqual(summ["all"]["best_raw_method"], "m")

    def test_raw_only(self):
        rows, scales = headroom_rows(self._frames(), STANDARD_EIGEN, {"all": {"d1", "d2"}},
                                     oracles=False)
        self.assertEqual({r["variant"] for r in rows}, {"raw"})
        self.assertEqual(scales, [])


if __name__ == "__main__":
    unittest.main()
