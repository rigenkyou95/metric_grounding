"""TwinLiteNet++ segmentation wrapper: unit tests, port fidelity, and a GPU spot check."""

import ast
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metric_grounding.models.segmentation import (TwinLiteSegmenter, clean_mask,
                                                  logits_to_mask, preprocess,
                                                  set_deterministic)
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_bytes, sha256_file

REPO = Path(__file__).resolve().parents[1]
PATHS = load_yaml(REPO / "configs" / "paths.yaml")
PROTOCOL = load_yaml(REPO / "configs" / "protocols" / "iet_kitti_v1.yaml")
LEGACY = Path(PATHS["legacy"]["repo_root"])
VIDEO_SCRIPT = LEGACY / "scripts" / "infer" / "test_full_system_video_scale_stable.py"
VIDEO_SHA256 = "1fa46fe591be0b2a1da7f664c22be8d2c9c358f6d080b1d0eaecca24b3e0c8aa"
MODEL_SOURCES = {
    "TwinLitePP.py": "4a9308d217c207a889eb2f50c9ec17a08acf47d8abd7d5d7e83b21827a35069c",
    "TwinLite.py": "f1f5c89b9b53d48decf0cf6d88e3b60df5506f64d357cc99a584cde11b95c77b",
    "blocks_pp.py": "4414ed569f9696f96f3b06dd2783d1fdc1e3ab187cbedd5eb9f955624212dfa0",
}
LEGACY_AVAILABLE = VIDEO_SCRIPT.is_file()


class TestPreprocess(unittest.TestCase):
    def test_shape_range_and_channel_order(self):
        img = np.zeros((375, 1242, 3), np.uint8)
        img[..., 0] = 255  # blue in BGR
        x = preprocess(img, (640, 360))
        self.assertEqual(tuple(x.shape), (1, 3, 360, 640))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(float(x[0, 2].min()), 1.0)  # blue ends up in channel 2 (RGB)
        self.assertEqual(float(x[0, :2].max()), 0.0)


class TestLogitsToMask(unittest.TestCase):
    def test_two_channel_softmax(self):
        logits = torch.zeros(1, 2, 4, 4)
        logits[0, 1, :2] = 5.0   # class 1 wins in the top half
        m = logits_to_mask(logits, (4, 4))
        self.assertEqual(m.dtype, np.uint8)
        np.testing.assert_array_equal(m[:2], 255)
        np.testing.assert_array_equal(m[2:], 0)  # p = 0.5 exactly: strict ">" -> 0

    def test_one_channel_sigmoid_and_upsampling(self):
        logits = torch.full((1, 1, 2, 2), 3.0)
        m = logits_to_mask(logits, (6, 8))
        self.assertEqual(m.shape, (6, 8))
        self.assertTrue((m == 255).all())

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            logits_to_mask(torch.zeros(2, 4, 4), (4, 4))
        with self.assertRaises(ValueError):
            logits_to_mask(torch.zeros(1, 3, 4, 4), (4, 4))


class TestCleanMask(unittest.TestCase):
    def test_small_components_removed(self):
        m = np.zeros((60, 60), np.uint8)
        m[5:30, 5:30] = 1    # 625 px, kept
        m[50:55, 50:55] = 1  # 25 px, removed with min_area 200
        out = clean_mask(m, 3, 7, 200)
        self.assertEqual(set(np.unique(out)), {0, 255})
        self.assertTrue(out[15, 15] == 255)
        self.assertFalse(out[50:55, 50:55].any())

    def test_no_morphology(self):
        m = np.zeros((10, 10), np.uint8)
        m[2:4, 2:4] = 255
        np.testing.assert_array_equal(clean_mask(m, 0, 0, 1), m)


@unittest.skipUnless(LEGACY_AVAILABLE, "legacy repository not available")
class TestSegmentationLegacyEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha256_file(VIDEO_SCRIPT) == VIDEO_SHA256, "legacy video script changed"
        tree = ast.parse(VIDEO_SCRIPT.read_text(encoding="utf-8-sig"))
        names = {"preprocess_seg_image", "logits_to_binary_mask", "clean_binary_mask"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assert {n.name for n in nodes} == names
        import typing
        cls.L = {"np": np, "cv2": cv2, "torch": torch, "F": F, "Tuple": typing.Tuple}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(VIDEO_SCRIPT), "exec"), cls.L)

    def test_model_sources_identical_up_to_line_endings(self):
        here = REPO / "src" / "metric_grounding" / "models" / "twinlitenet_pp"
        legacy = LEGACY / "models" / "seg" / "twinlitenet_pp"
        for name, digest in MODEL_SOURCES.items():
            self.assertEqual(sha256_file(legacy / name), digest, name)
            a = (here / name).read_bytes().replace(b"\r\n", b"\n")
            b = (legacy / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(sha256_bytes(a), sha256_bytes(b), name)

    def test_functions_equal_legacy(self):
        rng = np.random.default_rng(6)
        for _ in range(5):
            img = rng.integers(0, 256, size=(375, 1242, 3), dtype=np.uint8)
            self.assertTrue(torch.equal(preprocess(img, (640, 360)),
                                        self.L["preprocess_seg_image"](img, (640, 360))))
            logits = torch.from_numpy(rng.normal(0, 2, size=(1, 2, 360, 640)).astype(np.float32))
            new = logits_to_mask(logits, (375, 1242), 0.5)
            old = self.L["logits_to_binary_mask"](logits, (375, 1242), 0.5)
            np.testing.assert_array_equal(new, old)
            for ko, kc, area in ((3, 7, 200), (3, 5, 50)):
                np.testing.assert_array_equal(clean_mask(new, ko, kc, area),
                                              self.L["clean_binary_mask"](new, ko, kc, area))


REF = Path(PATHS["legacy"]["reference_primary"])
GPU_AVAILABLE = torch.cuda.is_available() and REF.is_dir()


@unittest.skipUnless(GPU_AVAILABLE, "CUDA or reference masks not available")
class TestSegmentationSpotCheck(unittest.TestCase):
    """A few frames per sequence; the full comparison is run_candidates.py --level L2."""

    def test_masks_equal_reference(self):
        set_deterministic(0)
        seg = TwinLiteSegmenter(PATHS["weights"]["twinlitenetpp_road"],
                                PATHS["weights"]["twinlitenetpp_lane"],
                                PROTOCOL["segmentation"], device="cuda")
        root = Path(PATHS["kitti_raw_root"]) / "2011_09_26"
        for seq, frames in (("2011_09_26_drive_0005_sync", ("0000000000", "0000000100")),
                            ("2011_09_26_drive_0009_sync", ("0000000000", "0000000300"))):
            for f in frames:
                img = cv2.imread(str(root / seq / "image_02" / "data" / f"{f}.png"))
                road, lane, _ = seg(img)
                with np.load(REF / seq.split("_")[4] / "masks" / f"{f}.npz") as z:
                    np.testing.assert_array_equal(road, z["road"], f"{seq} {f} road")
                    np.testing.assert_array_equal(lane, z["lane"], f"{seq} {f} lane")


if __name__ == "__main__":
    unittest.main()
