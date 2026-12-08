"""Frame-level candidate, ground-truth guard, and L1 replay of the reference candidates."""

import copy
import csv
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.geometry.candidate import (ANCHOR_FIELDS, CANDIDATE_FIELDS,
                                                 compute_frame_candidate,
                                                 compute_frame_candidate_with_anchors)
from metric_grounding.utils.config import load_yaml

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = load_yaml(REPO / "configs" / "protocols" / "iet_kitti_v1.yaml")
INTR = {"fx": 721.5377, "fy": 721.5377, "cx": 609.5593, "cy": 172.854}


def _synthetic_frame(h=375, w=1242):
    road = np.zeros((h, w), np.uint8)
    for y in range(190, h):
        half = (y - 185) * 3
        road[y, max(0, 620 - half):min(w, 620 + half)] = 255
    lane = np.zeros_like(road)
    # Road plane at depth Z_geo(y); raw = 1 / (Z / s) for a known scale s.
    yy = np.arange(h, dtype=np.float64)[:, None] * np.ones((1, w))
    alpha = np.arctan((yy - INTR["cy"]) / INTR["fy"])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = 1.65 * np.cos(alpha) / np.sin(alpha)
    scale = 4.0
    raw = np.where(z > 0, scale / z, 0.0).astype(np.float32)
    return road, lane, raw, scale


class TestFrameCandidate(unittest.TestCase):
    def test_recovers_known_scale(self):
        road, lane, raw, scale = _synthetic_frame()
        row = compute_frame_candidate("f", road, lane, raw, INTR, PROTOCOL)
        self.assertEqual(tuple(row), CANDIDATE_FIELDS)
        self.assertEqual(row["candidate_valid"], 1)
        self.assertEqual(row["reason"], "ok")
        self.assertAlmostEqual(row["s_geo"], scale, places=4)
        self.assertGreaterEqual(row["z_min"], 8.0)
        self.assertLessEqual(row["z_max"], 40.0)

    def test_anchor_rows(self):
        road, lane, raw, scale = _synthetic_frame()
        row, anchors = compute_frame_candidate_with_anchors("f", road, lane, raw, INTR, PROTOCOL)
        self.assertEqual(row, compute_frame_candidate("f", road, lane, raw, INTR, PROTOCOL))
        self.assertEqual(len(anchors), row["geo_points"])
        self.assertEqual(tuple(anchors[0]), ANCHOR_FIELDS)
        self.assertEqual(sum(a["ratio_valid"] for a in anchors), row["ratio_raw"])
        self.assertEqual(sum(a["retained"] for a in anchors), row["ratio_filt"])
        for a in anchors:
            self.assertTrue(road[a["y"], a["x"]])
            self.assertTrue(8.0 <= a["z_geo"] <= 40.0)

    def test_anchor_rows_invalid_frame(self):
        _, lane, raw, _ = _synthetic_frame()
        row, anchors = compute_frame_candidate_with_anchors(
            "f", np.zeros_like(lane), lane, raw, INTR, PROTOCOL)
        self.assertEqual(row["candidate_valid"], 0)
        self.assertEqual(anchors, [])

    def test_no_road_gives_invalid_row(self):
        _, lane, raw, _ = _synthetic_frame()
        row = compute_frame_candidate("f", np.zeros_like(lane), lane, raw, INTR, PROTOCOL)
        self.assertEqual(row["candidate_valid"], 0)
        self.assertIsNone(row["s_geo"])
        self.assertIsNone(row["z_min"])
        self.assertEqual(row["reason"], "no_geo_points")

    def test_rejects_unsupported_protocol(self):
        road, lane, raw, _ = _synthetic_frame()
        for section, key, value in [("support_sampling", "weighting", "gaussian"),
                                    ("geometry", "projection", "h_over_tan"),
                                    ("alignment", "rel_transform", "depth")]:
            p = copy.deepcopy(PROTOCOL)
            p[section][key] = value
            with self.assertRaises(ValueError):
                compute_frame_candidate("f", road, lane, raw, INTR, p)

    def test_shape_mismatch(self):
        road, lane, raw, _ = _synthetic_frame()
        with self.assertRaises(ValueError):
            compute_frame_candidate("f", road[:-1], lane[:-1], raw, INTR, PROTOCOL)


GUARD_SCRIPT = textwrap.dedent("""
    import sys, tempfile, pathlib
    sys.path.insert(0, {src!r})
    from metric_grounding.utils.gt_guard import GroundTruthGuard
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "gt").mkdir(); (d / "gt" / "a.npy").write_bytes(b"x")
    (d / "ref.csv").write_text("x"); (d / "ok.txt").write_text("x")
    g = GroundTruthGuard(forbidden_dirs=[d / "gt"], forbidden_files=[d / "ref.csv"])
    results = []
    with g:
        for p in (d / "gt" / "a.npy", d / "ref.csv", d / "ok.txt"):
            try:
                open(p, "rb").close(); results.append("ok")
            except PermissionError:
                results.append("blocked")
    open(d / "gt" / "a.npy", "rb").close()  # guard inactive again
    results.append(len(g.blocked))
    try:
        with GroundTruthGuard():
            import metric_grounding.eval.metrics  # noqa: F401
        results.append("eval-import-allowed")
    except RuntimeError:
        results.append("eval-import-refused")
    try:
        with GroundTruthGuard():
            pass
        results.append("started")
    except RuntimeError:
        results.append("refused-after-eval-import")
    print(results)
""")


class TestGroundTruthGuard(unittest.TestCase):
    """Runs in a subprocess: this pytest process has already imported evaluation code."""

    def test_guard(self):
        code = GUARD_SCRIPT.format(src=str(REPO / "src"))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(),
                         "['blocked', 'blocked', 'ok', 2, 'eval-import-refused', "
                         "'refused-after-eval-import']")


_paths = load_yaml(REPO / "configs" / "paths.yaml")
REF = Path(_paths["legacy"]["reference_primary"])
RAW = Path(_paths["legacy"]["cached_relative_depth"])
AVAILABLE = REF.is_dir() and RAW.is_dir()


@unittest.skipUnless(AVAILABLE, "legacy reference not available")
class TestReferenceCandidateReplay(unittest.TestCase):
    """L1: stored masks + cached DA V2 npy reproduce candidate_per_frame.csv exactly."""

    def _replay(self, seq, n_frames, n_valid):
        short = seq.split("_")[4]
        with open(REF / short / "candidate_per_frame.csv", encoding="utf-8-sig",
                  newline="") as f:
            ref = list(csv.DictReader(f))
        self.assertEqual(len(ref), n_frames)
        valid = 0
        for r in ref:
            with np.load(REF / short / "masks" / f"{r['frame']}.npz") as z:
                road, lane = z["road"], z["lane"]
            raw = np.load(RAW / seq / "npy" / f"{r['frame']}.npy").astype(np.float32)
            row, anchors = compute_frame_candidate_with_anchors(
                r["frame"], road, lane, raw, INTR, PROTOCOL)
            self.assertEqual(sum(a["retained"] for a in anchors), row["ratio_filt"])
            for k in ("candidate_valid", "reason", "sample_points", "geo_points",
                      "ratio_raw", "ratio_filt"):
                self.assertEqual(str(row[k]), r[k], f"{r['frame']} {k}")
            for k in ("s_geo", "z_min", "z_med", "z_max"):
                expected = None if r[k] == "" else float(r[k])
                self.assertEqual(row[k], expected, f"{r['frame']} {k}")
            valid += row["candidate_valid"]
        self.assertEqual(valid, n_valid)

    def test_0005(self):
        self._replay("2011_09_26_drive_0005_sync", 154, 146)

    def test_0009(self):
        self._replay("2011_09_26_drive_0009_sync", 447, 447)


if __name__ == "__main__":
    unittest.main()
