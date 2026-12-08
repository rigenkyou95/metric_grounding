"""T7 optical flow: vendored SEA-RAFT sources, grid correspondences, wrapper smoke tests.

The pure-NumPy tests run everywhere. The SEA-RAFT tests need ``safetensors`` and
``huggingface_hub`` (the ``mg-fm`` environment), the downloaded weights and a CUDA GPU; they are
skipped otherwise. Only frames of 2011_09_26_drive_0005_sync (a development drive) are used.
"""

import importlib.util
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.flow.correspondences import (DENSE_FIELDS, SPARSE_FIELDS,
                                                   bilinear_sample, check_fields,
                                                   grid_indices, npz_bytes, pair_summary,
                                                   sparse_correspondences)
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_bytes, sha256_file

REPO = Path(__file__).resolve().parents[1]
PATHS = load_yaml(REPO / "configs" / "paths.yaml")
TP = REPO / "third_party" / "SEA-RAFT"
PIN = "9137517ba24e628442aec097d3afe71d03503b75"
WEIGHTS = REPO / PATHS["flow_weights"]["sea_raft_tartan_c_t_m"]
WEIGHTS_SHA256 = "41f9a087377a4d3578e57e461cc07642a41dfe5fde992215d4d26288ddba27c7"
IMG_DIR = (Path(PATHS["kitti_raw_root"]) / "2011_09_26" / "2011_09_26_drive_0005_sync"
           / "image_02" / "data")


def _have_gpu_stack() -> bool:
    if importlib.util.find_spec("safetensors") is None:
        return False
    if importlib.util.find_spec("huggingface_hub") is None:
        return False
    import torch
    return torch.cuda.is_available() and WEIGHTS.is_file() and IMG_DIR.is_dir()


class TestVendoredSources(unittest.TestCase):
    def test_files_equal_upstream_blobs(self):
        clone = Path(PATHS["upstream_clones"]["SEA-RAFT"])
        if not (clone / ".git").exists():
            self.skipTest("upstream clone not available")
        files = sorted(p for p in TP.rglob("*") if p.is_file() and p.name != "README_PIN.md"
                       and "__pycache__" not in p.parts)
        self.assertEqual(len(files), 12)
        for p in files:
            rel = p.relative_to(TP).as_posix()
            blob = subprocess.run(["git", "-C", str(clone), "show", f"{PIN}:{rel}"],
                                  check=True, capture_output=True).stdout
            self.assertEqual(sha256_bytes(p.read_bytes()), sha256_bytes(blob), rel)


class TestGrid(unittest.TestCase):
    def test_indices(self):
        r, c = grid_indices(10, 7, 4, 2)
        np.testing.assert_array_equal(r, [2, 6])
        np.testing.assert_array_equal(c, [2, 6])
        r, c = grid_indices(375, 1242, 4, 2)
        self.assertEqual((len(r), len(c)), (94, 310))
        self.assertEqual((r[-1], c[-1]), (374, 1238))

    def test_bad_args(self):
        for args in ((10, 10, 0, 0), (10, 10, 4, 4), (10, 10, 4, -1), (1, 10, 4, 2)):
            with self.assertRaises(ValueError):
                grid_indices(*args)


class TestBilinear(unittest.TestCase):
    def setUp(self):
        h, w = 7, 9
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        # affine in (x, y): bilinear interpolation reproduces it exactly
        self.field = np.stack([0.5 * xx - 2.0 * yy + 3.0, -1.25 * xx + 0.75 * yy], axis=-1)
        self.f = lambda x, y: np.stack([0.5 * x - 2.0 * y + 3.0, -1.25 * x + 0.75 * y], -1)

    def test_affine_exact(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 8, 200)
        y = rng.uniform(0, 6, 200)
        np.testing.assert_allclose(bilinear_sample(self.field, x, y), self.f(x, y),
                                   rtol=0, atol=1e-12)

    def test_pixel_centres_and_edges(self):
        x = np.array([0.0, 8.0, 8.0, 0.0, 3.0])
        y = np.array([0.0, 6.0, 0.0, 6.0, 2.0])
        got = bilinear_sample(self.field, x, y)
        want = self.field[y.astype(int), x.astype(int)]
        np.testing.assert_array_equal(got, want)

    def test_bilinear_not_affine(self):
        field = np.zeros((2, 2, 1))
        field[1, 1, 0] = 1.0  # f = x * y on the unit square
        self.assertAlmostEqual(bilinear_sample(field, np.array(0.5), np.array(0.25))[0], 0.125)

    def test_outside_is_nan(self):
        x = np.array([-0.01, 8.01, 3.0, 3.0, np.nan, np.inf])
        y = np.array([3.0, 3.0, -1e-9, 6.5, 1.0, 1.0])
        self.assertTrue(np.isnan(bilinear_sample(self.field, x, y)).all())


class TestSparse(unittest.TestCase):
    H, W = 40, 64

    def _translation(self, dx, dy):
        f_ts = np.empty((self.H, self.W, 2), np.float32)
        f_ts[..., 0], f_ts[..., 1] = dx, dy
        return f_ts, -f_ts.copy()

    def test_translation_cycle_zero_and_nan_outside(self):
        f_ts, f_st = self._translation(-5.0, 2.0)
        info = np.arange(self.H * self.W * 4, dtype=np.float32).reshape(self.H, self.W, 4) % 7
        sp = sparse_correspondences(f_ts, f_st, info, stride=4, offset=2)
        check_fields(sp, SPARSE_FIELDS)
        rows, cols = sp["rows"], sp["cols"]
        self.assertEqual(sp["flow"].shape, (len(rows), len(cols), 2))
        np.testing.assert_array_equal(sp["flow"], f_ts[np.ix_(rows, cols)])
        np.testing.assert_array_equal(sp["info"], info[np.ix_(rows, cols)].astype(np.float16))
        cyc = sp["cycle"].astype(np.float64)
        u = cols[None, :] - 5.0
        v = rows[:, None] + 2.0 + 0 * u
        u = u + 0 * v
        inside = (u >= 0) & (u <= self.W - 1) & (v >= 0) & (v <= self.H - 1)
        self.assertTrue(inside.any() and (~inside).any())
        np.testing.assert_array_equal(cyc[inside], 0.0)
        self.assertTrue(np.isnan(cyc[~inside]).all())
        s = pair_summary(sp)
        self.assertEqual(s["n_grid"], len(rows) * len(cols))
        self.assertEqual(s["n_cycle_finite"], int(inside.sum()))
        self.assertAlmostEqual(s["flow_median_px"], np.hypot(5.0, 2.0), places=6)
        self.assertAlmostEqual(s["frac_cycle_lt_1px"], inside.sum() / inside.size)

    def test_inconsistent_pair_detected(self):
        f_ts, f_st = self._translation(3.0, 0.0)
        f_st[..., 0] = -2.0                      # backward flow 1 px short
        sp = sparse_correspondences(f_ts, f_st, np.zeros((self.H, self.W, 4), np.float32), 4, 2)
        cyc = sp["cycle"].astype(np.float64)
        fin = np.isfinite(cyc[..., 0])
        np.testing.assert_array_equal(cyc[fin], np.broadcast_to([1.0, 0.0], cyc[fin].shape))

    def test_affine_motion_consistent(self):
        # t -> s: q = A p + b (an expanding motion); s -> t: exact inverse, both affine.
        a = np.array([[0.97, 0.01], [-0.02, 0.96]])
        b = np.array([12.0, 3.0])
        ai = np.linalg.inv(a)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float64)
        p = np.stack([xx, yy], -1)
        q = p @ a.T + b
        f_ts = (q - p).astype(np.float32)
        pb = (p - b) @ ai.T
        f_st = (pb - p).astype(np.float32)
        sp = sparse_correspondences(f_ts, f_st, np.zeros((self.H, self.W, 4), np.float32), 4, 2)
        cyc = sp["cycle"].astype(np.float64)
        fin = np.isfinite(cyc)
        self.assertGreater(fin.mean(), 0.5)
        self.assertLess(np.abs(cyc[fin]).max(), 1e-3)   # float32 flows, float16 storage

    def test_input_checks(self):
        f = np.zeros((self.H, self.W, 2), np.float32)
        with self.assertRaises(ValueError):
            sparse_correspondences(f.astype(np.float64), f, np.zeros((self.H, self.W, 4)), 4, 2)
        with self.assertRaises(ValueError):
            sparse_correspondences(f, f, np.zeros((self.H, self.W, 3), np.float32), 4, 2)
        with self.assertRaises(ValueError):
            check_fields({"flow_ts": f}, DENSE_FIELDS)
        with self.assertRaises(ValueError):
            check_fields({"flow_ts": f, "flow_st": f.astype(np.float16)}, DENSE_FIELDS)

    def test_npz_bytes_deterministic(self):
        f_ts, f_st = self._translation(1.5, -0.5)
        sp = sparse_correspondences(f_ts, f_st, np.ones((self.H, self.W, 4), np.float32), 4, 2)
        b1 = npz_bytes(sp)
        import time
        time.sleep(1.1)                         # zip entries must not carry the wall time
        self.assertEqual(b1, npz_bytes(sp))
        import io
        with np.load(io.BytesIO(b1)) as z:
            for k in SPARSE_FIELDS:
                np.testing.assert_array_equal(z[k], sp[k])


class TestExpectedLogB(unittest.TestCase):
    def test_matches_upstream_formula(self):
        from metric_grounding.flow.sea_raft import expected_log_b
        info = np.array([[0.0, 0.0, 12.0, 0.5], [2.0, -1.0, -3.0, -20.0]])
        w0 = np.array([0.5, np.exp(2) / (np.exp(2) + np.exp(-1))])
        want = w0 * np.array([10.0, 0.0]) + (1 - w0) * np.array([0.0, -10.0])
        np.testing.assert_allclose(expected_log_b(info, var_min=-10.0, var_max=10.0), want)


@unittest.skipUnless(_have_gpu_stack(), "needs mg-fm, CUDA, SEA-RAFT weights and KITTI images")
class TestSeaRaftGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import torch
        from metric_grounding.flow.sea_raft import SEA_RAFT_ROOT, SeaRaft, set_deterministic
        set_deterministic(torch)
        cls.cfg = SEA_RAFT_ROOT / "config" / "eval" / "kitti-M.json"
        cls.model = SeaRaft(WEIGHTS, cls.cfg, expected_sha256=WEIGHTS_SHA256)
        rd = lambda i: cv2.cvtColor(cv2.imread(str(IMG_DIR / f"{i:010d}.png")), cv2.COLOR_BGR2RGB)
        cls.i0, cls.i1 = rd(0), rd(1)

    def test_weights_and_aliases(self):
        self.assertEqual(sha256_file(WEIGHTS), WEIGHTS_SHA256)
        self.assertEqual(self.model.iters, 4)
        # the 16 aliases are the downsample BatchNorms (bn3 == downsample.1) of 4 blocks x 2 nets
        self.assertEqual(len(self.model.aliased_keys), 16)
        self.assertTrue(all(".downsample.1." in k for k in self.model.aliased_keys))

    def test_wrong_hash_refused(self):
        from metric_grounding.flow.sea_raft import SeaRaft
        with self.assertRaises(RuntimeError):
            SeaRaft(WEIGHTS, self.cfg, expected_sha256="0" * 64)

    def test_shapes_and_determinism(self):
        f1, i1 = self.model([self.i1], [self.i0])
        f2, i2 = self.model([self.i1], [self.i0])
        self.assertEqual(f1.shape, (1,) + self.i0.shape[:2] + (2,))
        self.assertEqual(i1.shape, (1,) + self.i0.shape[:2] + (4,))
        self.assertEqual(f1.dtype, np.float32)
        self.assertEqual(f1.tobytes(), f2.tobytes())
        self.assertEqual(i1.tobytes(), i2.tobytes())
        self.assertTrue(np.isfinite(f1).all() and np.isfinite(i1).all())

    def test_initialisation_has_no_effect(self):
        import torch
        from metric_grounding.flow.sea_raft import SeaRaft
        torch.manual_seed(12345)
        other = SeaRaft(WEIGHTS, self.cfg)
        f1, i1 = self.model([self.i1], [self.i0])
        f2, i2 = other([self.i1], [self.i0])
        self.assertEqual(f1.tobytes(), f2.tobytes())
        self.assertEqual(i1.tobytes(), i2.tobytes())

    def test_known_translation(self):
        # image2 = image1 shifted right by 6 px and down by 2 px: flow (6, 2) inside the frame
        img = self.i0
        shifted = np.zeros_like(img)
        shifted[2:, 6:] = img[:-2, :-6]
        f, _ = self.model([img], [shifted])
        core = f[0, 40:-40, 60:-60]
        np.testing.assert_allclose(np.median(core.reshape(-1, 2), axis=0), [6.0, 2.0], atol=0.1)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            self.model([self.i0.astype(np.float32)], [self.i1])
        with self.assertRaises(ValueError):
            self.model([self.i0], [self.i1[:-8]])


class TestShadowing(unittest.TestCase):
    def test_foreign_module_refused(self):
        from metric_grounding.flow import sea_raft
        saved = sys.modules.get("layer")
        fake = types.ModuleType("layer")
        fake.__file__ = str(REPO / "somewhere_else" / "layer.py")
        sys.modules["layer"] = fake
        try:
            with self.assertRaises(RuntimeError):
                sea_raft._import_upstream()
        finally:
            if saved is None:
                del sys.modules["layer"]
            else:
                sys.modules["layer"] = saved


if __name__ == "__main__":
    unittest.main()
