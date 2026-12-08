"""Unit tests for data/sequences.py and data/oxts.py (synthetic drives on disk)."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.data import oxts
from metric_grounding.data.sequences import (causal_pairs, check_disjoint_splits, drive_dir,
                                             ground_truth_dirs, list_drive_frames,
                                             pair_time_deltas, parse_kitti_timestamp,
                                             protocol_drives)
from metric_grounding.utils.hashing import sha256_lines

DRIVE = "2011_09_26_drive_0001_sync"


def _make_drive(root: Path, n=5, velo=(0, 1, 3, 4), dt=0.1, speed=None):
    d = root / DRIVE[:10] / DRIVE
    (d / "image_02" / "data").mkdir(parents=True)
    (d / "velodyne_points" / "data").mkdir(parents=True)
    (d / "oxts" / "data").mkdir(parents=True)
    lines = []
    for i in range(n):
        (d / "image_02" / "data" / f"{i:010d}.png").write_bytes(b"")
        t = 5.0 + i * dt
        lines.append(f"2011-09-26 13:04:{int(t):02d}.{int(round((t % 1) * 1e9)):09d}")
        if i in velo:
            (d / "velodyne_points" / "data" / f"{i:010d}.bin").write_bytes(b"")
        vals = [0.0] * 30
        vals[0], vals[1] = 49.0 + i * 1e-5, 8.4
        vals[8] = 0.0 if speed is None else speed[i]
        (d / "oxts" / "data" / f"{i:010d}.txt").write_text(" ".join(map(str, vals)))
    (d / "image_02" / "timestamps.txt").write_text("\n".join(lines) + "\n")
    (d / "oxts" / "timestamps.txt").write_text("\n".join(lines) + "\n")
    return d


class TestTimestamps(unittest.TestCase):
    def test_parse_keeps_nanoseconds(self):
        a = parse_kitti_timestamp("2011-09-26 13:04:32.345808896")
        b = parse_kitti_timestamp("2011-09-26 13:04:32.449188864")
        self.assertAlmostEqual(b - a, 0.103379968, places=6)

    def test_parse_without_fraction(self):
        a = parse_kitti_timestamp("2011-09-26 13:04:32")
        b = parse_kitti_timestamp("2011-09-26 13:04:33.5")
        self.assertAlmostEqual(b - a, 1.5, places=9)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            parse_kitti_timestamp("2011-09-26 13:04:32.12a")


class TestSequences(unittest.TestCase):
    def test_list_frames_and_velodyne(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_drive(Path(tmp))
            df = list_drive_frames(tmp, DRIVE)
            self.assertEqual(len(df), 5)
            self.assertIsNone(df.has_velodyne)
            with self.assertRaises(RuntimeError):
                df.velodyne_frames()
            np.testing.assert_allclose(np.diff(df.timestamps), 0.1, atol=1e-6)
            self.assertEqual(df.frames_sha256(),
                             sha256_lines(f"{DRIVE}/{i:010d}" for i in range(5)))
            dv = list_drive_frames(tmp, DRIVE, with_velodyne=True)
            self.assertEqual(dv.velodyne_frames(), [f"{i:010d}" for i in (0, 1, 3, 4)])

    def test_noncontiguous_frames_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = _make_drive(Path(tmp))
            (d / "image_02" / "data" / "0000000002.png").unlink()
            with self.assertRaises(ValueError):
                list_drive_frames(tmp, DRIVE)

    def test_timestamp_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = _make_drive(Path(tmp))
            (d / "image_02" / "data" / "0000000005.png").write_bytes(b"")
            with self.assertRaises(ValueError):
                list_drive_frames(tmp, DRIVE)

    def test_causal_pairs(self):
        self.assertEqual(causal_pairs(4, 1), [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(causal_pairs(4, 2), [(0, 2), (1, 3)])
        self.assertTrue(all(s < t for s, t in causal_pairs(50, 3)))
        with self.assertRaises(ValueError):
            causal_pairs(4, 0)

    def test_pair_time_deltas(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_drive(Path(tmp))
            df = list_drive_frames(tmp, DRIVE)
            np.testing.assert_allclose(pair_time_deltas(df, causal_pairs(5, 2)), 0.2, atol=1e-6)

    def test_ground_truth_dirs(self):
        root = Path("R")
        dirs = ground_truth_dirs(root, DRIVE)
        self.assertEqual(dirs, [drive_dir(root, DRIVE) / "velodyne_points",
                                drive_dir(root, DRIVE) / "oxts"])
        self.assertEqual(len(ground_truth_dirs(root, DRIVE, include_oxts=False)), 1)

    def test_drive_name_check(self):
        with self.assertRaises(ValueError):
            drive_dir("R", "2011_09_26_drive_0001")

    def test_protocol_splits(self):
        p = {"splits": {"test": {"drives": ["a_sync", "b_sync"]}, "dev": {"drives": ["c_sync"]}}}
        self.assertEqual(protocol_drives(p, "dev"), ["c_sync"])
        check_disjoint_splits(p)
        p["splits"]["dev"]["drives"].append("a_sync")
        with self.assertRaises(ValueError):
            check_disjoint_splits(p)


class TestOxts(unittest.TestCase):
    def test_read_drive_and_speed(self):
        speed = [0.0, 1.0, 2.0, 3.0, 4.0]
        with tempfile.TemporaryDirectory() as tmp:
            _make_drive(Path(tmp), speed=speed)
            frames, packets, ts = oxts.read_oxts_drive(tmp, DRIVE)
            self.assertEqual(len(frames), 5)
            self.assertEqual(packets.shape, (5, 30))
            np.testing.assert_allclose(oxts.ground_speed(packets), speed)
            dist = oxts.distance_from_speed(oxts.ground_speed(packets), ts)
            # trapezoid of a linear ramp 0..4 m/s over 0.4 s = 0.8 m
            self.assertAlmostEqual(dist[-1], 0.8, places=5)

    def test_wrong_field_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.txt"
            p.write_text("1 2 3")
            with self.assertRaises(ValueError):
                oxts.read_oxts_file(p)

    def test_ground_speed_uses_vf_vl(self):
        pk = np.zeros((1, 30))
        pk[0, oxts.FIELD_INDEX["vf"]] = 3.0
        pk[0, oxts.FIELD_INDEX["vl"]] = 4.0
        pk[0, oxts.FIELD_INDEX["vu"]] = 100.0
        self.assertAlmostEqual(oxts.ground_speed(pk)[0], 5.0)

    def test_distance_requires_increasing_time(self):
        with self.assertRaises(ValueError):
            oxts.distance_from_speed(np.ones(3), np.array([0.0, 0.1, 0.1]))

    def test_mercator_distance_north(self):
        # 1e-4 deg of latitude northwards at 49 deg: arc length R * dlat * scale * sec(lat)
        pk = np.zeros((2, 30))
        pk[:, 0] = [49.0, 49.0001]
        pk[:, 1] = 8.4
        d = oxts.distance_from_positions(pk)[-1]
        expected = oxts.EARTH_RADIUS_M * math.radians(1e-4)  # Mercator: scale*sec(lat) = 1
        self.assertAlmostEqual(d, expected, delta=1e-3)

    def test_mercator_distance_east(self):
        pk = np.zeros((2, 30))
        pk[:, 0] = 49.0
        pk[:, 1] = [8.4, 8.4001]
        d = oxts.distance_from_positions(pk)[-1]
        expected = oxts.EARTH_RADIUS_M * math.radians(1e-4) * math.cos(math.radians(49.0))
        self.assertAlmostEqual(d, expected, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
