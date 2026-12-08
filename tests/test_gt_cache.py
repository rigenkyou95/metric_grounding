"""Unit tests for data/gt_cache.py (sparse LiDAR depth maps)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.data.gt_cache import load_sparse_maps, save_sparse_maps, to_sparse


def _map(seed, shape=(7, 11), density=0.2):
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.5, 90, shape).astype(np.float32)
    m[rng.random(shape) > density] = 0
    return m


class TestGtCache(unittest.TestCase):
    def test_round_trip_bitwise(self):
        maps = [_map(i) for i in range(4)] + [np.zeros((7, 11), np.float32)]
        frames = [f"{i:010d}" for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.npz"
            save_sparse_maps(p, frames, maps)
            c = load_sparse_maps(p)
            self.assertEqual(c.frames, frames)
            for f, m in zip(frames, maps):
                d = c.dense(f)
                self.assertEqual(d.dtype, np.float32)
                self.assertEqual(d.tobytes(), m.tobytes())
            self.assertNotIn("0000000009", c)
            with self.assertRaises(FileExistsError):
                save_sparse_maps(p, frames, maps)

    def test_rejects_negative_and_shape_mismatch(self):
        m = _map(0)
        m[0, 0] = -1
        with self.assertRaises(ValueError):
            to_sparse(m)
        with self.assertRaises(ValueError):
            to_sparse(_map(0).astype(np.float64))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_sparse_maps(Path(tmp) / "g.npz", ["a", "b"],
                                 [_map(0), _map(1, shape=(7, 12))])


if __name__ == "__main__":
    unittest.main()
