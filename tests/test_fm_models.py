"""E1 foundation-model wrappers: vendored-source fidelity, input checks, GPU smoke tests.

The GPU tests need the ``mg-fm`` environment (UniDepth / MoGe / Depth Pro dependencies) and
are skipped elsewhere; the DA-V2 Metric bitwise check against the legacy cache needs
torch 2.2.2 (``mg-repro``), because torch 2.5.1 changes the output slightly (E1-3 report).
Only frames of 2011_09_26_drive_0005_sync (not in the Eigen test split) are used.
"""

import importlib.util
import subprocess
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from metric_grounding.data.kitti_calib import load_kitti_calib
from metric_grounding.models.fm_base import check_image, check_intrinsics, intrinsics_matrix
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_bytes, sha256_file

REPO = Path(__file__).resolve().parents[1]
PATHS = load_yaml(REPO / "configs" / "paths.yaml")
E1 = load_yaml(REPO / "configs" / "protocols" / "eigen_kitti_e1.yaml")
TP = REPO / "third_party"
PINS = {  # vendored dir -> (clone key, commit)
    "UniDepth": ("UniDepth", "8d8cfe4c7ee15297099983607febf0d4f32eb3d6"),
    "MoGe": ("MoGe", "74fbce054ebed49800de42d0ad0e83495065719a"),
    "ml-depth-pro": ("ml-depth-pro", "9e65e4dbe9568d23c546fcec53302b10445e109e"),
}
DATE_DIR = Path(PATHS["kitti_raw_root"]) / "2011_09_26"
IMG_DIR = DATE_DIR / "2011_09_26_drive_0005_sync" / "image_02" / "data"


def _blob(repo, commit, rel) -> bytes:
    return subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{rel}"],
                          check=True, capture_output=True).stdout


class TestVendoredSources(unittest.TestCase):
    def test_files_equal_upstream_blobs(self):
        checked = 0
        for name, (key, commit) in PINS.items():
            clone = Path(PATHS["upstream_clones"][key])
            if not (clone / ".git").exists():
                continue
            for p in sorted(x for x in (TP / name).rglob("*") if x.is_file()
                            and x.name != "README_PIN.md" and "__pycache__" not in x.parts):
                rel = p.relative_to(TP / name).as_posix()
                self.assertEqual(sha256_bytes(p.read_bytes()),
                                 sha256_bytes(_blob(clone, commit, rel)), f"{name}/{rel}")
                checked += 1
        if checked == 0:
            self.skipTest("upstream clones not available")


class TestBase(unittest.TestCase):
    def test_checks(self):
        with self.assertRaises(ValueError):
            check_image(np.zeros((4, 4, 3), np.float32))
        with self.assertRaises(ValueError):
            check_intrinsics({"fx": 1.0})
        K = intrinsics_matrix({"fx": 2.0, "fy": 3.0, "cx": 4.0, "cy": 5.0})
        np.testing.assert_array_equal(K, [[2, 0, 4], [0, 3, 5], [0, 0, 1]])

    def test_weights_hashes_in_config(self):
        listed = E1["models"]["list"]
        self.assertEqual(set(listed), {"unidepth_v2_vitl", "moge2_vitl", "depth_pro",
                                       "dav2_metric_vkitti_vits"})
        self.assertEqual(listed["dav2_metric_vkitti_vits"]["intrinsics_modes"], ["none"])


HAS_FM_ENV = (torch.cuda.is_available() and IMG_DIR.is_dir()
              and importlib.util.find_spec("einops") is not None
              and importlib.util.find_spec("utils3d_moge") is not None
              and importlib.util.find_spec("timm") is not None)


def _image(frame="0000000000"):
    return cv2.cvtColor(cv2.imread(str(IMG_DIR / f"{frame}.png")), cv2.COLOR_BGR2RGB)


@unittest.skipUnless(HAS_FM_ENV, "needs CUDA and the mg-fm environment")
class TestFMSmoke(unittest.TestCase):
    def _check(self, model, modes):
        img = _image()
        K = load_kitti_calib(DATE_DIR).intrinsics()
        for mode in modes:
            p = model(img, K if mode == "kitti" else None)
            self.assertEqual(p.depth.shape, img.shape[:2])
            self.assertEqual(p.depth.dtype, np.float32)
            ok = np.isfinite(p.depth) & (p.depth > 0)
            self.assertGreater(ok.mean(), 0.99)
            self.assertTrue(5.0 < float(np.median(p.depth[ok])) < 60.0)

    def test_unidepth(self):
        from metric_grounding.models.fm_unidepth import UniDepthV2Model
        self._check(UniDepthV2Model(REPO / PATHS["fm_weights"]["unidepth_v2_vitl"]),
                    ["kitti", "none"])

    def test_unidepth_external_padding_matches_internal(self):
        # E1-4c control: our mean-colour padding of the full image must reproduce
        # UniDepth's own padding (0 after normalisation), up to float rounding.
        from metric_grounding.models.fm_unidepth import UniDepthV2Model
        m = UniDepthV2Model(REPO / PATHS["fm_weights"]["unidepth_v2_vitl"])
        img = _image()
        K = load_kitti_calib(DATE_DIR).intrinsics()
        pad = m.full_image_padding(*img.shape[:2])
        self.assertGreater(sum(pad), 100)
        for intr in (K, None):
            a = m(img, intr).depth
            b = m(img, intr, pad_rows=pad).depth
            rel = np.abs(a - b) / a
            self.assertLess(float(np.median(rel)), 1e-3)
            self.assertLess(float(np.max(rel)), 5e-2)  # measured <= 2.7e-2 (fp16)

    def test_moge(self):
        from metric_grounding.models.fm_moge import MoGe2Model
        self._check(MoGe2Model(REPO / PATHS["fm_weights"]["moge2_vitl"]), ["kitti", "none"])

    def test_depth_pro(self):
        from metric_grounding.models.fm_depth_pro import DepthProModel
        self._check(DepthProModel(REPO / PATHS["fm_weights"]["depth_pro"]), ["kitti", "none"])

    def test_dav2_metric_rejects_intrinsics(self):
        from metric_grounding.models.fm_dav2_metric import DAV2MetricModel
        m = DAV2MetricModel(REPO / PATHS["fm_weights"]["dav2_metric_vkitti_vits"], "vits")
        self._check(m, ["none"])
        with self.assertRaises(ValueError):
            m(_image(), load_kitti_calib(DATE_DIR).intrinsics())


CACHE = Path(PATHS["legacy"]["cached_dav2_metric"]["2011_09_26_drive_0005_sync"])


@unittest.skipUnless(torch.cuda.is_available() and torch.__version__.startswith("2.2.2")
                     and CACHE.is_dir() and IMG_DIR.is_dir(),
                     "needs CUDA, torch 2.2.2 (mg-repro) and the legacy DA-V2 Metric cache")
class TestDAV2MetricCache(unittest.TestCase):
    def test_vits_bitwise_equal_to_cache(self):
        from metric_grounding.models.fm_dav2_metric import DAV2MetricModel
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        ckpt = REPO / PATHS["fm_weights"]["dav2_metric_vkitti_vits"]
        self.assertEqual(sha256_file(ckpt), E1["models"]["list"]["dav2_metric_vkitti_vits"]
                         ["sha256"]["depth_anything_v2_metric_vkitti_vits.pth"])
        m = DAV2MetricModel(ckpt, "vits")
        for f in ("0000000000", "0000000100"):
            out = m(_image(f)).depth
            ref = np.load(CACHE / f"{f}_raw_depth_meter.npy")
            self.assertEqual(out.tobytes(), ref.tobytes(), f)


if __name__ == "__main__":
    unittest.main()
