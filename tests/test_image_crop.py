"""Centre crops for the E1-4b ablation (data/image_crop.py)."""

import unittest

import numpy as np

from metric_grounding.data.image_crop import center_crop_columns, crop_intrinsics


class TestImageCrop(unittest.TestCase):
    def test_columns(self):
        self.assertEqual(center_crop_columns(375, 1242, 2.0), (246, 996))
        self.assertEqual(center_crop_columns(375, 1242, 4 / 3), (371, 871))
        x0, x1 = center_crop_columns(376, 1241, 4 / 3)
        self.assertEqual(x1 - x0, 501)
        self.assertEqual(center_crop_columns(10, 30, 3.0), (0, 30))
        with self.assertRaises(ValueError):
            center_crop_columns(375, 600, 2.0)

    def test_projection_invariant(self):
        # A 3-D point projects to the same full-image column before and after the crop.
        K = {"fx": 721.5, "fy": 721.5, "cx": 609.6, "cy": 172.9}
        x0, _ = center_crop_columns(375, 1242, 2.0)
        Kc = crop_intrinsics(K, x0)
        X, Z = np.array([3.2, -1.0]), np.array([20.0, 7.0])
        u_full = K["fx"] * X / Z + K["cx"]
        u_crop = Kc["fx"] * X / Z + Kc["cx"]
        np.testing.assert_allclose(u_crop + x0, u_full)
        self.assertEqual(Kc["fy"], K["fy"])
        self.assertEqual(Kc["cy"], K["cy"])


if __name__ == "__main__":
    unittest.main()
