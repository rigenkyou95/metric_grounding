"""Port fidelity: compare the new geometry functions with the legacy functions, bit for bit.

The legacy functions are extracted with ``ast`` from the legacy file (only allow-listed pure
functions; nothing else is executed), after checking the file's SHA256. Skipped when the
legacy repository is not available on this machine.
"""

import ast
import os
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.geometry.anchors import estimate_geometry_anchors
from metric_grounding.geometry.alignment import estimate_scale_candidate, rel_from_raw
from metric_grounding.geometry.support import sample_support_points
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
LEGACY_SHA256 = "083ff7515dc2b9517cb97fec5258c199baafc0bd5da7cc67be9d270f663a2a70"
ALLOWED = {"normalize_mask", "sample_support_points", "estimate_geometry_anchors",
           "iqr_keep_mask", "estimate_scale_candidate"}


def _legacy_file():
    # MG_LEGACY_ROOT overrides configs/paths.yaml (e.g. when the drive is mounted elsewhere).
    root = os.environ.get("MG_LEGACY_ROOT")
    if not root:
        root = load_yaml(REPO / "configs" / "paths.yaml")["legacy"]["repo_root"]
    return Path(root) / "scripts" / "kitti" / "eval_kitti_geometry_anchor.py"


def _load_legacy():
    src = _legacy_file()
    tree = ast.parse(src.read_text(encoding="utf-8-sig"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ALLOWED]
    assert {n.name for n in nodes} == ALLOWED
    import typing
    ns = {"np": np, "Tuple": typing.Tuple, "Dict": typing.Dict, "Optional": typing.Optional,
          "List": typing.List}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(src), "exec"), ns)
    return ns


LEGACY_AVAILABLE = _legacy_file().is_file()


@unittest.skipUnless(LEGACY_AVAILABLE, "legacy repository not available")
class TestLegacyEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha256_file(_legacy_file()) == LEGACY_SHA256, "legacy file changed"
        cls.L = _load_legacy()
        cls.fy, cls.cy, cls.h, cls.w = 721.5377, 172.854, 375, 1242

    def _random_masks(self, rng):
        road = np.zeros((self.h, self.w), np.uint8)
        top = rng.integers(150, 250)
        for y in range(top, self.h):
            half = int((y - top + 5) * rng.uniform(1.0, 3.0))
            c = int(self.w / 2 + rng.integers(-150, 150))
            road[y, max(0, c - half):min(self.w, c + half)] = 255
        road[rng.random(road.shape) < 0.02] = 0  # holes
        lane = np.zeros_like(road)
        for x0 in rng.integers(300, 900, size=rng.integers(0, 4)):
            for y in range(top, self.h):
                x = int(x0 + (y - top) * rng.uniform(-0.8, 0.8))
                if 0 <= x < self.w:
                    lane[y, x] = 255
        return road, lane

    def test_pipeline_bitwise(self):
        rng = np.random.default_rng(20261124)
        n_valid = 0
        for trial in range(40):
            road, lane = self._random_masks(rng)
            raw = rng.uniform(0.005, 0.2, size=(self.h, self.w)).astype(np.float32)
            raw[rng.random(raw.shape) < 0.01] = 0.0
            pitch = float(rng.choice([0.0, 0.0, 1.0, -1.0]))
            zmin, zmax = (8.0, 40.0) if trial % 2 == 0 else (5.0, 60.0)

            p_old, _ = self.L["sample_support_points"](road, lane)
            p_new, _ = sample_support_points(road, lane)
            np.testing.assert_array_equal(p_new, p_old.reshape(-1, 2))

            g_old, z_old, _ = self.L["estimate_geometry_anchors"](
                p_old, 721.0, self.fy, 609.0, self.cy, 1.65, pitch, self.h, self.w, zmin, zmax)
            g_new, z_new, _ = estimate_geometry_anchors(
                p_new, self.fy, self.cy, 1.65, pitch, self.h, self.w, zmin, zmax)
            np.testing.assert_array_equal(g_new, g_old)
            np.testing.assert_array_equal(z_new, z_old)
            self.assertEqual(z_new.dtype, z_old.dtype)

            # Reference relative map: controlled reproduction (positive raw only).
            base = np.zeros_like(raw)
            valid = np.isfinite(raw) & (raw > 0)
            base[valid] = 1.0 / np.clip(raw[valid], 1e-6, None)
            rel = rel_from_raw(raw)
            np.testing.assert_array_equal(rel, base)

            s_old, d_old = self.L["estimate_scale_candidate"](g_old, z_old, base, min_points=8)
            s_new, d_new = estimate_scale_candidate(g_new, z_new, rel, min_ratios=8)
            self.assertEqual(s_new, s_old)  # exact, including None
            self.assertEqual(d_new["reason"], d_old["reason"])
            self.assertEqual(d_new["n_raw"], d_old["n_raw"])
            self.assertEqual(d_new["n_filt"], d_old["n_filt"])
            n_valid += s_new is not None
        self.assertGreater(n_valid, 10)  # the test must exercise the valid path


if __name__ == "__main__":
    unittest.main()
