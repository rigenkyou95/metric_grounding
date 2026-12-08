"""Sequence-input stage helpers (T6): frame selection, disk check, guard paths, comparison."""

import csv
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.data.seq_inputs import (BYTES_PER_FRAME_ESTIMATE, check_drive_frames,
                                              check_free_space, compare_frame,
                                              frames_for_drive, method_guard_paths,
                                              npy_arrays_equal, npz_arrays_equal,
                                              read_csv_rows, read_frame_list_tsv,
                                              required_bytes, rows_by_frame, select_drives,
                                              verify_frame_list_file)
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_file, sha256_lines

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = load_yaml(REPO / "configs" / "protocols" / "kitti_seq_v1.yaml")

GUARD_SCRIPT = textwrap.dedent("""
    import sys
    sys.path.insert(0, {src!r})
    from metric_grounding.utils.gt_guard import GroundTruthGuard
    guard = GroundTruthGuard(forbidden_dirs={dirs!r}, forbidden_files={files!r})
    result = []
    with guard:
        for p in {blocked!r}:
            try:
                open(p, "rb").close()
                result.append("opened")
            except PermissionError:
                result.append("blocked")
        open({allowed!r}, "rb").close()
        result.append("ok")
    result.append(len(guard.blocked))
    print(result)
""")


class TestFrameList(unittest.TestCase):
    def test_frozen_tsv_matches_protocol(self):
        tsv = REPO / PROTOCOL["frame_lists"]["file"]
        verify_frame_list_file(tsv, PROTOCOL["frame_lists"]["file_sha256"])
        rows = read_frame_list_tsv(tsv)
        by_split = {}
        for r in rows:
            by_split[r["split"]] = by_split.get(r["split"], 0) + int(r["n_frames"])
        self.assertEqual(by_split, {"test": 18894, "dev": 3193})
        self.assertEqual({r["drive"] for r in rows if r["split"] == "test"},
                         set(PROTOCOL["splits"]["test"]["drives"]))

    def test_wrong_hash_raises(self):
        tsv = REPO / PROTOCOL["frame_lists"]["file"]
        with self.assertRaises(RuntimeError):
            verify_frame_list_file(tsv, "0" * 64)

    def test_select_drives(self):
        test = select_drives(PROTOCOL, "test")
        self.assertEqual(len(test), 28)
        sub = select_drives(PROTOCOL, "test", ["2011_10_03_drive_0047_sync",
                                               "2011_09_26_drive_0009_sync"])
        self.assertEqual(sub, ["2011_09_26_drive_0009_sync", "2011_10_03_drive_0047_sync"])
        with self.assertRaises(ValueError):  # dev drive asked for in the test split
            select_drives(PROTOCOL, "test", ["2011_09_26_drive_0005_sync"])

    def test_check_drive_frames(self):
        frames = [f"{i:010d}" for i in range(3)]
        h = sha256_lines(f"d_sync/{f}" for f in frames)
        row = {"drive": "d_sync", "status": "ok", "n_frames": "3", "frames_sha256": h}
        check_drive_frames("d_sync", frames, h, row)
        with self.assertRaises(RuntimeError):
            check_drive_frames("d_sync", frames[:2], h, row)
        with self.assertRaises(RuntimeError):
            check_drive_frames("d_sync", frames, "x" * 64, row)
        with self.assertRaises(RuntimeError):
            check_drive_frames("d_sync", frames, h, dict(row, status="missing"))

    def test_frames_for_drive(self):
        frames = [f"{i:010d}" for i in range(10)]
        self.assertEqual(frames_for_drive(frames, "all"), frames)
        self.assertEqual(frames_for_drive(frames, "eigen697", ["0000000006", "0000000003"]),
                         ["0000000003", "0000000006"])
        with self.assertRaises(RuntimeError):
            frames_for_drive(frames, "eigen697", ["0000000011"])
        with self.assertRaises(ValueError):
            frames_for_drive(frames, "eigen697", [])
        with self.assertRaises(ValueError):
            frames_for_drive(frames, "every_other")


class TestDiskSpace(unittest.TestCase):
    def test_required_bytes(self):
        self.assertEqual(required_bytes(10, 5), 10 * BYTES_PER_FRAME_ESTIMATE + 5)
        with self.assertRaises(ValueError):
            required_bytes(-1, 0)

    def test_check_free_space(self):
        self.assertEqual(check_free_space(".", 100, free=100), 100)
        with self.assertRaises(OSError):
            check_free_space(".", 101, free=100)
        self.assertGreater(check_free_space(REPO, 1), 0)  # measured


class TestGuardPaths(unittest.TestCase):
    def test_forbids_lidar_oxts_legacy_and_earlier_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw"
            out = tmp / "outputs"
            (out / "old_run").mkdir(parents=True)
            (out / "old_run" / "gt.npy").write_bytes(b"x")
            (out / "notes.txt").write_text("x")
            own = out / "new_run"
            own.mkdir()
            (own / "a.npy").write_bytes(b"x")
            legacy = {k: str(tmp / k) for k in ("cached_gt_depth", "cached_relative_depth",
                                                 "reference_primary")}
            legacy["reference_secondary"] = {"x": str(tmp / "sec")}
            legacy["cached_dav2_metric"] = {"x": str(tmp / "met")}
            paths = {"kitti_raw_root": str(raw), "legacy": legacy,
                     "monodepth2": {"eigen_gt_depths": str(tmp / "gt_depths.npz")},
                     "legacy_fm_predictions": {"u": str(tmp / "fm")}}
            dirs, files = method_guard_paths(paths, PROTOCOL, out, keep=[own])
            n_drives = 28 + len(PROTOCOL["splits"]["dev"]["drives"])
            velo = [d for d in dirs if d.name == "velodyne_points"]
            oxts = [d for d in dirs if d.name == "oxts"]
            self.assertEqual((len(velo), len(oxts)), (n_drives, n_drives))
            self.assertIn(out / "old_run", dirs)
            self.assertIn(out / "notes.txt", files)
            self.assertNotIn(own, dirs)

            vdir = raw / "2011_09_26" / "2011_09_26_drive_0009_sync" / "velodyne_points" / "data"
            vdir.mkdir(parents=True)
            (vdir / "0000000000.bin").write_bytes(b"x")
            # The guard refuses to start in a process that imported evaluation code (this
            # pytest process has), so the blocking check runs in a subprocess.
            code = GUARD_SCRIPT.format(
                src=str(REPO / "src"), dirs=[str(d) for d in dirs],
                files=[str(f) for f in files],
                blocked=[str(vdir / "0000000000.bin"), str(out / "old_run" / "gt.npy"),
                         str(out / "notes.txt")],
                allowed=str(own / "a.npy"))
            res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                 timeout=120)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "['blocked', 'blocked', 'blocked', 'ok', 3]")


def _write_run(drive_dir: Path, frames, extra_anchor=False):
    (drive_dir / "depth_rel").mkdir(parents=True)
    (drive_dir / "masks").mkdir()
    for i, fr in enumerate(frames):
        np.save(drive_dir / "depth_rel" / f"{fr}.npy",
                np.random.default_rng(i).random((4, 5), dtype=np.float32))
        road = (np.random.default_rng(100 + i).random((4, 5)) > 0.5).astype(np.uint8) * 255
        np.savez_compressed(drive_dir / "masks" / f"{fr}.npz", lane=np.zeros_like(road),
                            road=road)
    with open(drive_dir / "candidate_per_frame.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "s_geo"])
        for fr in frames:
            w.writerow([fr, "1.25"])
    with open(drive_dir / "anchors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "z_geo"])
        for fr in frames:
            w.writerow([fr, "10", "8.5"])
            w.writerow([fr, "22", "9.5"])
            if extra_anchor:
                w.writerow([fr, "34", "9.9"])


class TestCompare(unittest.TestCase):
    def _compare(self, a: Path, b: Path, frame):
        _, ca = read_csv_rows(a / "candidate_per_frame.csv")
        _, cb = read_csv_rows(b / "candidate_per_frame.csv")
        _, aa = read_csv_rows(a / "anchors.csv")
        _, ab = read_csv_rows(b / "anchors.csv")
        hashes = {}
        rec = compare_frame(a, b, frame, rows_by_frame(ca), rows_by_frame(cb),
                            rows_by_frame(aa), rows_by_frame(ab), hashes)
        return rec, hashes

    def test_identical_runs_are_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            frames = ["0000000000", "0000000003"]
            _write_run(a, frames)
            _write_run(b, frames + ["0000000004"])  # a superset of frames is fine
            for fr in frames:
                rec, hashes = self._compare(a, b, fr)
                self.assertTrue(rec["all_equal"], rec)
                self.assertEqual(len(hashes), 4)
            self.assertEqual(sha256_file(a / "masks" / "0000000000.npz"),
                             sha256_file(b / "masks" / "0000000000.npz"))

    def test_single_bit_change_in_depth_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _write_run(a, ["0000000000"])
            _write_run(b, ["0000000000"])
            p = b / "depth_rel" / "0000000000.npy"
            x = np.load(p)
            x.view(np.uint32)[2, 3] ^= 1  # flip the lowest mantissa bit
            np.save(p, x)
            rec, _ = self._compare(a, b, "0000000000")
            self.assertFalse(rec["depth_file_equal"])
            self.assertFalse(rec["depth_array_equal"])
            self.assertTrue(rec["mask_file_equal"])
            self.assertFalse(rec["all_equal"])

    def test_csv_and_mask_differences_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _write_run(a, ["0000000000"])
            _write_run(b, ["0000000000"], extra_anchor=True)
            np.savez_compressed(b / "masks" / "0000000000.npz", lane=np.ones((4, 5), np.uint8),
                                road=np.ones((4, 5), np.uint8))
            rec, _ = self._compare(a, b, "0000000000")
            self.assertTrue(rec["candidate_row_equal"])
            self.assertFalse(rec["anchors_equal"])
            self.assertEqual((rec["anchors_ref"], rec["anchors_run"]), (2, 3))
            self.assertFalse(rec["mask_array_equal"])
            self.assertFalse(rec["all_equal"])

    def test_missing_frame_in_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _write_run(a, ["0000000000", "0000000001"])
            _write_run(b, ["0000000000"])
            rec, _ = self._compare(a, b, "0000000001")
            self.assertFalse(rec["depth_file_equal"])
            self.assertFalse(rec["candidate_row_equal"])
            self.assertFalse(rec["all_equal"])

    def test_array_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            np.save(t / "x.npy", np.array([np.nan, 1.0], np.float32))
            np.save(t / "y.npy", np.array([np.nan, 1.0], np.float32))
            np.save(t / "z.npy", np.array([np.nan, 1.0], np.float64))
            self.assertTrue(npy_arrays_equal(t / "x.npy", t / "y.npy"))
            self.assertFalse(npy_arrays_equal(t / "x.npy", t / "z.npy"))
            np.savez(t / "a.npz", road=np.zeros(3, np.uint8))
            np.savez(t / "b.npz", road=np.zeros(3, np.uint8), lane=np.zeros(3, np.uint8))
            self.assertFalse(npz_arrays_equal(t / "a.npz", t / "b.npz"))


if __name__ == "__main__":
    unittest.main()
