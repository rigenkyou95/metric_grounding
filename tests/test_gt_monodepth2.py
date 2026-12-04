"""monodepth2 LiDAR GT: port fidelity and bitwise agreement with the reference gt_depths.npz.

1. monodepth2 ``generate_depth_map`` and helpers are extracted with ``ast`` after a SHA256
   check and compared with the port on random point clouds (real 2011_09_26 calibration).
2. Every Eigen-test frame whose raw data is on this machine is regenerated and must be
   bitwise identical (dtype, shape, bytes) to its entry in ``splits/eigen/gt_depths.npz``.

Skipped when monodepth2 or the KITTI raw data is not available.
"""

import ast
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from metric_grounding.data.gt_monodepth2 import project_velodyne_monodepth2, rect_image_size
from metric_grounding.data.kitti_calib import load_kitti_calib
from metric_grounding.data.kitti_raw import load_velodyne_bin
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
PATHS = load_yaml(REPO / "configs" / "paths.yaml")
MD2 = PATHS["monodepth2"]
KITTI_UTILS = Path(MD2["repo_root"]) / "kitti_utils.py"
KITTI_UTILS_SHA256 = "f149bd944c60eb984cbe9ecba8f7639a86b570c508955f388236abb7d5dcb03c"
TEST_FILES_SHA256 = "e226d4ca16e0e6e9695435014347dcf973588531330536fd8a68d298ef091a6b"
GT_NPZ_SHA256 = "f53dc7cea81c30105c31c879eb44a1df7be93c4172eeff42320b21332c8626fd"
KITTI_ROOT = Path(PATHS["kitti_raw_root"])
DATE_DIR = KITTI_ROOT / "2011_09_26"
AVAILABLE = KITTI_UTILS.is_file() and DATE_DIR.is_dir()


def _load_md2():
    tree = ast.parse(KITTI_UTILS.read_text(encoding="utf-8"))
    names = {"load_velodyne_points", "read_calib_file", "sub2ind", "generate_depth_map"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    ns = {"np": np, "os": os, "Counter": Counter}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(KITTI_UTILS), "exec"), ns)
    return ns


@unittest.skipUnless(AVAILABLE, "monodepth2 or KITTI raw data not available")
class TestMonodepth2Port(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha256_file(KITTI_UTILS) == KITTI_UTILS_SHA256, "monodepth2 kitti_utils changed"
        cls.L = _load_md2()
        cls.calib = load_kitti_calib(DATE_DIR)
        cls.shape = rect_image_size(DATE_DIR)

    def test_rect_image_size(self):
        self.assertEqual(self.shape, (375, 1242))

    def test_equals_reference_on_random_clouds(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(15):
                n = int(rng.integers(0, 40000))
                pts = np.empty((n, 4), dtype=np.float32)
                pts[:, 0] = rng.uniform(-10, 80, n)
                pts[:, 1] = rng.uniform(-40, 40, n)
                pts[:, 2] = rng.uniform(-3, 3, n)
                pts[:, 3] = rng.uniform(0, 1, n)
                if n > 10:  # exact duplicates and near-duplicates on the same pixel
                    pts[: n // 10] = pts[n // 10: 2 * (n // 10)]
                    pts[n // 10: n // 5, 0] += np.float32(0.01)
                path = Path(tmp) / f"{i}.bin"
                pts.tofile(path)
                old = self.L["generate_depth_map"](str(DATE_DIR), str(path), 2, True)
                old = old.astype(np.float32)
                new = project_velodyne_monodepth2(load_velodyne_bin(path), self.calib,
                                                  self.shape)
                self.assertEqual(new.dtype, old.dtype)
                self.assertTrue(np.array_equal(new, old), f"cloud {i}")

    def test_edge_column_quirk_reproduced(self):
        # Points on (r, W-1) and (r+1, 0) share a monodepth2 sub2ind index; the port uses
        # the same formula (behaviour itself is covered by the random-cloud comparison).
        w = self.shape[1]
        sub2ind = self.L["sub2ind"]
        self.assertEqual(sub2ind(self.shape, 10, w - 1), sub2ind(self.shape, 11, 0))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            project_velodyne_monodepth2(np.zeros((3, 4), np.float64), self.calib, self.shape)


def _local_test_frames():
    lines = Path(MD2["eigen_test_files"]).read_text(encoding="utf-8").split("\n")
    out = []
    for i, line in enumerate(l for l in lines if l.strip()):
        folder, frame, _ = line.split()
        velo = KITTI_ROOT / folder / "velodyne_points" / "data" / f"{int(frame):010d}.bin"
        if velo.is_file():
            out.append((i, folder, velo))
    return out


GT_AVAILABLE = AVAILABLE and Path(MD2["eigen_gt_depths"]).is_file()


@unittest.skipUnless(GT_AVAILABLE, "reference gt_depths.npz not available")
class TestMonodepth2ReferenceGT(unittest.TestCase):
    def test_local_frames_bitwise_identical(self):
        self.assertEqual(sha256_file(MD2["eigen_test_files"]), TEST_FILES_SHA256)
        self.assertEqual(sha256_file(MD2["eigen_gt_depths"]), GT_NPZ_SHA256)
        ref = np.load(MD2["eigen_gt_depths"], allow_pickle=True)["data"]
        self.assertEqual(len(ref), 697)
        frames = _local_test_frames()
        self.assertGreaterEqual(len(frames), 25)  # at least the 25 frames of 0009
        bad = []
        for i, folder, velo in frames:
            date_dir = KITTI_ROOT / folder.split("/")[0]
            new = project_velodyne_monodepth2(load_velodyne_bin(velo),
                                              load_kitti_calib(date_dir),
                                              rect_image_size(date_dir))
            old = ref[i]
            if not (new.dtype == old.dtype and new.shape == old.shape
                    and new.tobytes() == old.tobytes()):
                bad.append(f"{i} {folder} {velo.stem}")
        self.assertFalse(bad, f"{len(bad)} of {len(frames)} differ: {bad[:5]}")
        print(f"\n[gt monodepth2] {len(frames)} local Eigen-test frames bitwise identical")


if __name__ == "__main__":
    unittest.main()
