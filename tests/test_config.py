import tempfile
import unittest
from pathlib import Path

from metric_grounding.utils.config import deep_merge, dump_yaml, load_yaml

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "configs" / "protocols" / "iet_kitti_v1.yaml"


class TestConfigIO(unittest.TestCase):
    def test_load_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text("a: 1\nb: {c: 2}\n", encoding="utf-8")
            self.assertEqual(load_yaml(p), {"a": 1, "b": {"c": 2}})

    def test_reject_non_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text("- 1\n- 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_yaml(p)

    def test_deep_merge(self):
        base = {"a": 1, "n": {"x": 1, "y": 2}}
        over = {"n": {"y": 3, "z": 4}, "b": [1]}
        merged = deep_merge(base, over)
        self.assertEqual(merged, {"a": 1, "n": {"x": 1, "y": 3, "z": 4}, "b": [1]})
        self.assertEqual(base, {"a": 1, "n": {"x": 1, "y": 2}})  # inputs untouched

    def test_dump_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            dump_yaml({"a": 1}, p)
            self.assertEqual(load_yaml(p), {"a": 1})
            with self.assertRaises(FileExistsError):
                dump_yaml({"a": 2}, p)


class TestFrozenProtocol(unittest.TestCase):
    """Guards the frozen IET reproduction protocol against accidental edits."""

    @classmethod
    def setUpClass(cls):
        cls.p = load_yaml(PROTOCOL)

    def test_identity(self):
        self.assertEqual(self.p["protocol_name"], "iet_kitti_v1")
        self.assertEqual(self.p["status"], "frozen")

    def test_geometry(self):
        self.assertEqual(self.p["camera"]["cam_height_m"], 1.65)
        self.assertEqual(self.p["camera"]["pitch_deg"], 0.0)
        g = self.p["geometry"]
        self.assertEqual(g["projection"], "camera_z")
        self.assertEqual((g["anchor_min_m"], g["anchor_max_m"]), (8.0, 40.0))
        self.assertEqual(g["min_theta_deg"], 0.5)
        self.assertFalse(g["y_margin_filter"])

    def test_alignment(self):
        a = self.p["alignment"]
        self.assertEqual(a["rel_transform"], "inverse")
        self.assertEqual(a["iqr_k"], 1.5)
        self.assertEqual(a["min_ratios"], 8)
        self.assertEqual(a["min_ratios_checked"], ["before_iqr", "after_iqr"])
        self.assertEqual(a["ratio_eps"], 1e-8)

    def test_evaluation(self):
        e = self.p["evaluation"]
        self.assertEqual(e["crop"], "garg")
        self.assertEqual(e["gt_projection"], "legacy_v1")
        self.assertEqual((e["gt_min_exclusive_m"], e["gt_max_exclusive_m"]), (1.0, 80.0))
        self.assertEqual(e["clip_before_metrics"]["targets"], ["gt", "pred"])
        self.assertEqual(e["min_valid_pixels"], 50)

    def test_acceptance_targets(self):
        t = self.p["acceptance"]["table3"]
        self.assertEqual(t["2011_09_26_drive_0005_sync"]["frames"], 146)
        self.assertEqual(t["2011_09_26_drive_0009_sync"]["frames"], 443)


if __name__ == "__main__":
    unittest.main()
