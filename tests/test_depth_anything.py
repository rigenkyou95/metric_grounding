"""Depth Anything V2 wrapper: vendored-source fidelity, input checks, GPU spot check."""

import subprocess
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from metric_grounding.models.depth_anything_v2 import VITS_CONFIG, DepthAnythingV2Relative
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_bytes, sha256_file

REPO = Path(__file__).resolve().parents[1]
PATHS = load_yaml(REPO / "configs" / "paths.yaml")
PROTOCOL = load_yaml(REPO / "configs" / "protocols" / "iet_kitti_v1.yaml")
VENDORED = REPO / "third_party" / "Depth-Anything-V2"
LEGACY_SUBMODULE = (Path(PATHS["legacy"]["repo_root"]) / "third_party"
                    / "depth_anything_v2")
PIN = "e5a2732d3ea2cddc081d7bfd708fc0bf09f812f1"
CKPT = Path(PATHS["weights"]["dav2_relative_vits"])
CACHED = Path(PATHS["legacy"]["cached_relative_depth"])


def _git_blob(repo: Path, rel: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), "show", f"{PIN}:{rel}"],
                          check=True, capture_output=True).stdout


@unittest.skipUnless((LEGACY_SUBMODULE / ".git").exists(), "legacy submodule not available")
class TestVendoredSource(unittest.TestCase):
    def test_files_equal_upstream_blobs_at_pin(self):
        files = sorted(p for p in VENDORED.rglob("*")
                       if p.is_file() and p.name != "README_PIN.md"
                       and "__pycache__" not in p.parts)
        self.assertGreater(len(files), 10)
        for p in files:
            rel = p.relative_to(VENDORED).as_posix()
            self.assertEqual(sha256_bytes(p.read_bytes()),
                             sha256_bytes(_git_blob(LEGACY_SUBMODULE, rel)), rel)


class TestWrapper(unittest.TestCase):
    def test_vits_config(self):
        self.assertEqual(VITS_CONFIG["encoder"], PROTOCOL["depth_model"]["encoder"])
        self.assertEqual(VITS_CONFIG["out_channels"], [48, 96, 192, 384])

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            DepthAnythingV2Relative(REPO / "does_not_exist.pth", device="cpu")


GPU_AVAILABLE = torch.cuda.is_available() and CKPT.is_file() and CACHED.is_dir()


@unittest.skipUnless(GPU_AVAILABLE, "CUDA, checkpoint or cached depth not available")
class TestDepthSpotCheck(unittest.TestCase):
    """A few frames per sequence; the full comparison is run_candidates.py --level L3."""

    @classmethod
    def setUpClass(cls):
        assert sha256_file(CKPT) == PROTOCOL["depth_model"]["checkpoint_sha256"]
        cls.model = DepthAnythingV2Relative(CKPT, PROTOCOL["depth_model"]["input_size"])

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            self.model(np.zeros((10, 10), np.uint8))
        with self.assertRaises(ValueError):
            self.model(np.zeros((10, 10, 3), np.float32))

    def test_equals_cached_npy(self):
        root = Path(PATHS["kitti_raw_root"]) / "2011_09_26"
        for seq, frames in (("2011_09_26_drive_0005_sync", ("0000000000", "0000000100")),
                            ("2011_09_26_drive_0009_sync", ("0000000000", "0000000300"))):
            for f in frames:
                img = cv2.imread(str(root / seq / "image_02" / "data" / f"{f}.png"))
                out = self.model(img)
                ref = np.load(CACHED / seq / "npy" / f"{f}.npy")
                self.assertEqual(out.dtype, ref.dtype)
                np.testing.assert_array_equal(out, ref, f"{seq} {f}")


if __name__ == "__main__":
    unittest.main()
