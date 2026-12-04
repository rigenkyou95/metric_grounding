"""legacy_v1 LiDAR ground truth: port fidelity and bit-for-bit regeneration of the cache.

1. The legacy functions (``read_calib_file``, ``load_kitti_calib``, ``load_velodyne_bin``,
   ``project_velodyne_to_image``) are extracted with ``ast`` after a SHA256 check and compared
   with the port on random point clouds.
2. Acceptance (Phase 0 step 4): every cached GT npy of 0005/0009 is regenerated from the
   KITTI raw data and must be bitwise identical (same frame set, dtype, shape and bytes).
   On a mismatch the failure message reports valid-pixel counts, position differences and
   depth differences, in that order.

Skipped when the legacy repository or the KITTI raw data is not available.
"""

import ast
import os
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.data.kitti_calib import load_kitti_calib
from metric_grounding.data.kitti_raw import (drive_dirs, load_velodyne_bin, matched_frames,
                                             png_size)
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
LIDAR_SHA256 = "4b41e293fb65dbb089ea4a864be23d0a141de931160f99b96b65ff5c095f44ac"
SEQUENCES = {"2011_09_26_drive_0005_sync": 154, "2011_09_26_drive_0009_sync": 443}

_cfg = load_yaml(REPO / "configs" / "paths.yaml")
LEGACY_ROOT = Path(os.environ.get("MG_LEGACY_ROOT") or _cfg["legacy"]["repo_root"])
KITTI_ROOT = Path(os.environ.get("MG_KITTI_RAW_ROOT") or _cfg["kitti_raw_root"])
GT_CACHE = (LEGACY_ROOT / "outputs" / "kitti" / "gt_depth" if os.environ.get("MG_LEGACY_ROOT")
            else Path(_cfg["legacy"]["cached_gt_depth"]))
LIDAR_FILE = LEGACY_ROOT / "scripts" / "kitti" / "kitti_lidar_to_depth.py"
AVAILABLE = LIDAR_FILE.is_file() and KITTI_ROOT.is_dir() and GT_CACHE.is_dir()


def _load_legacy():
    tree = ast.parse(LIDAR_FILE.read_text(encoding="utf-8-sig"))
    names = {"read_calib_file", "load_kitti_calib", "load_velodyne_bin",
             "project_velodyne_to_image"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    ns = {"np": np, "os": os}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(LIDAR_FILE), "exec"), ns)
    return ns


def _diff_report(new, old):
    nv, ov = new > 0, old > 0
    lines = [f"valid pixels new={int(nv.sum())} old={int(ov.sum())}",
             f"only in new={int((nv & ~ov).sum())} only in old={int((ov & ~nv).sum())}"]
    both = nv & ov
    if both.any():
        d = np.abs(new[both].astype(np.float64) - old[both].astype(np.float64))
        lines.append(f"common={int(both.sum())} depth differs at {int((d > 0).sum())}, "
                     f"max abs diff={d.max():.3e} m")
    return "; ".join(lines)


@unittest.skipUnless(AVAILABLE, "legacy repository or KITTI raw data not available")
class TestLidarLegacyV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha256_file(LIDAR_FILE) == LIDAR_SHA256, "legacy LiDAR script changed"
        cls.L = _load_legacy()

    def test_projection_equals_legacy_on_random_clouds(self):
        date_dir, _ = drive_dirs(KITTI_ROOT, "2011_09_26_drive_0005_sync")
        calib = load_kitti_calib(date_dir)
        P2, R_rect, Tr = self.L["load_kitti_calib"](str(date_dir))
        np.testing.assert_array_equal(calib.P_rect_02, P2)
        np.testing.assert_array_equal(calib.R_rect_00_h, R_rect)
        np.testing.assert_array_equal(calib.Tr_velo_to_cam_h, Tr)
        rng = np.random.default_rng(5)
        for _ in range(20):
            n = int(rng.integers(0, 50000))
            pts = np.empty((n, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(-20, 80, n)
            pts[:, 1] = rng.uniform(-40, 40, n)
            pts[:, 2] = rng.uniform(-3, 3, n)
            pts[:, 3] = rng.uniform(0, 1, n)
            if n > 10:  # duplicated points hit identical pixels with identical depth
                pts[: n // 10] = pts[n // 10: 2 * (n // 10)]
            new = project_velodyne_legacy_v1(pts, calib, 375, 1242)
            old = self.L["project_velodyne_to_image"](pts, P2, R_rect, Tr, 375, 1242)
            self.assertEqual(new.dtype, old.dtype)
            self.assertTrue(np.array_equal(new, old), _diff_report(new, old))

    def _regenerate(self, seq):
        date_dir, drive_dir = drive_dirs(KITTI_ROOT, seq)
        calib = load_kitti_calib(date_dir)
        stems = matched_frames(drive_dir)
        cache_dir = GT_CACHE / seq / "npy"
        cached = sorted(p.stem for p in cache_dir.glob("*.npy"))
        self.assertEqual(stems, cached, "frame sets differ")
        self.assertEqual(len(stems), SEQUENCES[seq])
        bad = []
        for stem in stems:
            h, w = png_size(drive_dir / "image_02" / "data" / f"{stem}.png")
            pts = load_velodyne_bin(drive_dir / "velodyne_points" / "data" / f"{stem}.bin")
            new = project_velodyne_legacy_v1(pts, calib, h, w)
            old = np.load(cache_dir / f"{stem}.npy", allow_pickle=False)
            if not (new.dtype == old.dtype and new.shape == old.shape
                    and new.tobytes() == old.tobytes()):
                bad.append(f"{stem}: {new.dtype}{new.shape} vs {old.dtype}{old.shape}; "
                           + (_diff_report(new, old) if new.shape == old.shape else ""))
        self.assertFalse(bad, f"{len(bad)} frames differ, first: {bad[:5]}")
        return len(stems)

    def test_regenerate_0005_bitwise(self):
        n = self._regenerate("2011_09_26_drive_0005_sync")
        print(f"\n[gt legacy_v1 0005] {n} frames bitwise identical")

    def test_regenerate_0009_bitwise(self):
        n = self._regenerate("2011_09_26_drive_0009_sync")
        print(f"\n[gt legacy_v1 0009] {n} frames bitwise identical")


if __name__ == "__main__":
    unittest.main()
