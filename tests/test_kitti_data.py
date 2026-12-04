"""Unit tests for KITTI calibration parsing, raw-file helpers and the legacy_v1 projection."""

import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from metric_grounding.data.kitti_calib import KittiCalib, load_kitti_calib, read_calib_file
from metric_grounding.data.kitti_raw import (drive_dirs, load_velodyne_bin, matched_frames,
                                             png_size)
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1

# Velodyne (x forward, y left, z up) -> camera (x right, y down, z forward).
R_VC = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def _calib(f=100.0, cx=50.0, cy=20.0, tx=0.0, tz=0.0, T=(0.0, 0.0, 0.0)):
    P = np.array([[f, 0, cx, tx], [0, f, cy, 0], [0, 0, 1, tz]], dtype=np.float64)
    return KittiCalib(P_rect_02=P, R_rect_00=np.eye(3), R_velo_to_cam=R_VC.copy(),
                      T_velo_to_cam=np.array(T, dtype=np.float64))


def _velo(cam_xyz):
    """Velodyne points (float32, N x 4) that map to the given camera coordinates (R_VC)."""
    cam = np.asarray(cam_xyz, dtype=np.float64)
    velo = cam @ R_VC  # inverse of the orthonormal rotation applied on the right
    out = np.zeros((len(cam), 4), dtype=np.float32)
    out[:, :3] = velo
    return out


def _write_png(path, h, w):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    raw = b"".join(b"\x00" + b"\x00" * w for _ in range(h))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    Path(path).write_bytes(data)


class TestCalib(unittest.TestCase):
    def test_parse_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "calib_cam_to_cam.txt").write_text(
                "calib_time: 09-Jan-2012 13:57:47\ncorner_dist: 9.950000e-02\n"
                "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
                "P_rect_02: 721.5 0 609.5 44.8 0 721.5 172.8 0.2 0 0 1 0.0027\n"
                "empty:\n", encoding="utf-8")
            (d / "calib_velo_to_cam.txt").write_text(
                "R: 0 -1 0 0 0 -1 1 0 0\nT: -0.004 -0.076 -0.27\ndelta_f: 0 0\n",
                encoding="utf-8")
            raw = read_calib_file(d / "calib_cam_to_cam.txt")
            self.assertEqual(raw["calib_time"], "09-Jan-2012 13:57:47")
            self.assertNotIn("empty", raw)
            c = load_kitti_calib(d)
            self.assertEqual(c.P_rect_02.shape, (3, 4))
            self.assertEqual(c.P_rect_02.dtype, np.float64)
            self.assertEqual(c.intrinsics(), {"fx": 721.5, "fy": 721.5, "cx": 609.5, "cy": 172.8})
            np.testing.assert_array_equal(c.Tr_velo_to_cam_h[:3, 3], [-0.004, -0.076, -0.27])
            np.testing.assert_array_equal(c.Tr_velo_to_cam_h[3], [0, 0, 0, 1])

    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                load_kitti_calib(d)


class TestRawHelpers(unittest.TestCase):
    def test_velodyne_and_png(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pts = np.arange(12, dtype=np.float32)
            pts.tofile(d / "a.bin")
            np.testing.assert_array_equal(load_velodyne_bin(d / "a.bin"), pts.reshape(3, 4))
            np.arange(5, dtype=np.float32).tofile(d / "b.bin")
            with self.assertRaises(ValueError):
                load_velodyne_bin(d / "b.bin")
            _write_png(d / "x.png", 7, 13)
            self.assertEqual(png_size(d / "x.png"), (7, 13))

    def test_matched_frames_skips_missing_scans(self):
        with tempfile.TemporaryDirectory() as d:
            drive = Path(d) / "2011_09_26" / "2011_09_26_drive_0009_sync"
            (drive / "image_02" / "data").mkdir(parents=True)
            (drive / "velodyne_points" / "data").mkdir(parents=True)
            for s in ("0000000002", "0000000000", "0000000001"):
                (drive / "image_02" / "data" / f"{s}.png").write_bytes(b"")
            for s in ("0000000000", "0000000002", "0000000009"):
                (drive / "velodyne_points" / "data" / f"{s}.bin").write_bytes(b"")
            self.assertEqual(matched_frames(drive), ["0000000000", "0000000002"])
            self.assertEqual(drive_dirs(d, "2011_09_26_drive_0009_sync"),
                             (Path(d) / "2011_09_26", drive))


class TestProjectionLegacyV1(unittest.TestCase):
    def test_single_point_pixel_and_depth(self):
        c = _calib()
        # cam (1, 0.5, 10) -> u = 100*0.1 + 50 = 60, v = 100*0.05 + 20 = 25
        d = project_velodyne_legacy_v1(_velo([[1.0, 0.5, 10.0]]), c, 40, 100)
        self.assertEqual(d.dtype, np.float32)
        self.assertEqual(np.count_nonzero(d), 1)
        self.assertEqual(d[25, 60], np.float32(10.0))

    def test_round_half_to_even_no_offset(self):
        c = _calib(f=128.0)
        # u = 128*x/8 + 50 = 16x + 50, exact in binary floating point:
        # x = 1/32 -> 50.5 -> 50 (even), x = 3/32 -> 51.5 -> 52 (even); no -1 offset.
        d = project_velodyne_legacy_v1(_velo([[1 / 32, 0.0, 8.0], [3 / 32, 0.0, 8.0]]), c,
                                       40, 100)
        self.assertNotEqual(d[20, 50], 0)
        self.assertNotEqual(d[20, 52], 0)
        self.assertEqual(d[20, 51], 0)

    def test_nearest_point_wins(self):
        c = _calib()
        pts = _velo([[2.0, 0.0, 20.0], [0.5, 0.0, 5.0], [1.0, 0.0, 10.0]])  # same pixel
        d = project_velodyne_legacy_v1(pts, c, 40, 100)
        self.assertEqual(np.count_nonzero(d), 1)
        self.assertEqual(d[20, 60], np.float32(5.0))

    def test_depth_is_rectified_z_not_after_P(self):
        c = _calib(tz=0.5)  # P[2,3] != 0 would shift the third component
        d = project_velodyne_legacy_v1(_velo([[0.0, 0.0, 10.0]]), c, 40, 100)
        self.assertEqual(d[d > 0][0], np.float32(10.0))

    def test_filters(self):
        c = _calib()
        pts = np.zeros((4, 4), dtype=np.float32)
        pts[0, :3] = [-5.0, 0.0, 0.0]   # behind the Velodyne (x <= 0)
        pts[1, :3] = [0.0, 1.0, 0.0]    # x == 0 -> dropped
        pts[2, :3] = [10.0, 30.0, 0.0]  # outside the image (u < 0)
        pts[3, :3] = [10.0, 0.0, 0.0]   # kept: cam (0, 0, 10)
        d = project_velodyne_legacy_v1(pts, c, 40, 100)
        self.assertEqual(np.count_nonzero(d), 1)
        self.assertEqual(d[20, 50], np.float32(10.0))

    def test_camera_z_filter_after_translation(self):
        c = _calib(T=(0.0, 0.0, -1.0))  # shifts camera Z by -1 m
        pts = np.zeros((2, 4), dtype=np.float32)
        pts[0, :3] = [0.5, 0.0, 0.0]  # velo x > 0 but cam Z = -0.5 -> dropped
        pts[1, :3] = [3.0, 0.0, 0.0]  # cam Z = 2 -> kept
        d = project_velodyne_legacy_v1(pts, c, 40, 100)
        self.assertEqual(np.count_nonzero(d), 1)
        self.assertEqual(d[20, 50], np.float32(2.0))

    def test_empty(self):
        c = _calib()
        for pts in (np.zeros((0, 4), np.float32), _velo([[0.0, 0.0, -1.0]])):
            d = project_velodyne_legacy_v1(pts, c, 4, 5)
            self.assertEqual(d.shape, (4, 5))
            self.assertFalse(d.any())


if __name__ == "__main__":
    unittest.main()
