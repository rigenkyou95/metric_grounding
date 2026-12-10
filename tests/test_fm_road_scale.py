"""Tests of the road-plane scale for metric foundation models (geometry/fm_road_scale.py)."""

import math

import numpy as np

from metric_grounding.geometry.fm_road_scale import causal_scales, estimate_fm_plane_scale
from metric_grounding.geometry.plane import normal_from_pitch_roll, rays_from_pixels

INTR = {"fx": 721.5, "fy": 721.5, "cx": 609.6, "cy": 172.9}
H, W = 375, 1242


def plane_depth(pitch_deg, roll_deg, height):
    """Camera-Z depth of the road plane n . X = height for every pixel (NaN above horizon)."""
    n = normal_from_pitch_roll(math.radians(pitch_deg), math.radians(roll_deg))
    v, u = np.mgrid[0:H, 0:W]
    rays = rays_from_pixels(u, v, INTR["fx"], INTR["fy"], INTR["cx"], INTR["cy"])
    den = rays @ n
    z = np.where(den > 1e-3, height / np.where(den > 1e-3, den, 1.0), np.nan)
    return z


def road_mask():
    m = np.zeros((H, W), np.uint8)
    m[220:, 300:950] = 1
    return m


def test_scale_recovers_true_height_with_outliers():
    k = 0.8                                    # model depth = k * true depth
    z_true = plane_depth(1.2, -0.7, 1.65)
    z = k * z_true
    rng = np.random.default_rng(1)
    bad = rng.random(z.shape) < 0.1            # 10 % gross outliers on the road
    z = np.where(bad, z * rng.uniform(0.3, 3.0, z.shape), z)
    r = estimate_fm_plane_scale(z, road_mask(), INTR, 1.65, 2000, 1000, 0, "d/f")
    assert r["valid"] == 1
    assert abs(r["s"] - 1.0 / k) < 1e-6 * (1.0 / k)
    assert abs(math.degrees(r["pitch_rad"]) - 1.2) < 1e-6
    assert abs(math.degrees(r["roll_rad"]) + 0.7) < 1e-6


def test_too_few_pixels_and_deterministic():
    z = plane_depth(0.5, 0.0, 1.65)
    m = np.zeros((H, W), np.uint8)
    m[300:305, 600:610] = 1
    assert estimate_fm_plane_scale(z, m, INTR, 1.65, 2000, 100, 0, "a")["valid"] == 0
    a = estimate_fm_plane_scale(z * 1.1, road_mask(), INTR, 1.65, 2000, 200, 0, "x/1")
    b = estimate_fm_plane_scale(z * 1.1, road_mask(), INTR, 1.65, 2000, 200, 0, "x/1")
    assert a == b


def test_causal_scales_values_and_causality():
    s = [None, 2.0, None, 1.0, 4.0]
    f1, f2 = causal_scales(s)
    assert f1 == [1.0, 2.0, 2.0, 1.0, 4.0]
    assert f2[0] == 1.0 and f2[1] == 2.0 and f2[2] == 2.0
    assert abs(f2[3] - math.sqrt(2.0)) < 1e-12           # median of log{2, 1}
    assert abs(f2[4] - 2.0) < 1e-12                       # median of log{2, 1, 4}
    g1, g2 = causal_scales(s[:3] + [9.0, None])           # change only frames t >= 3
    assert g1[:3] == f1[:3] and g2[:3] == f2[:3]
