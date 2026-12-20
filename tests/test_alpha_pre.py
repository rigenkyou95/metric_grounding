"""Unit tests of the alpha' pre-check helpers (plan docs/alpha/alpha_precheck_plan.md v2, Section 6)."""

import math

import numpy as np
import pytest

from metric_grounding.eval import scene_crc as crc
from metric_grounding.eval.alpha_pre import lidar_near_roi
from metric_grounding.eval.x0_eval import lidar_near
from metric_grounding.geometry import alpha_roi as ar
from metric_grounding.geometry import zp_crop as zc
from metric_grounding.verify import x0_corridor as xc


# ------------------------------------------------------------------------------------------- ROI / canvas

def test_crop_index_pixel_centres_identity():
    g = zc.crop_geometry(8, 6, 8, 6)          # no resize, no crop
    u, v = np.meshgrid(np.arange(8), np.arange(6))
    iu, iv, inside = ar.crop_index(u, v, g)
    assert inside.all()
    assert np.array_equal(iu, u) and np.array_equal(iv, v)


def test_canvas_nearest_downscale_and_outside_nan():
    g = zc.crop_geometry(20, 10, 6, 5)       # s = max(0.3, 0.5) = 0.5 -> 10 x 5, crop ox = 2
    assert (g.rw, g.rh, g.ox, g.oy) == (10, 5, 2, 0)
    small = np.arange(30, dtype=np.float32).reshape(5, 6)
    big = ar.canvas_nearest(small, g)
    assert big.shape == (10, 20)
    # original col u -> crop (u + 0.5) * 0.5 - 0.5 - 2; inside for u in [4, 15]
    roi = ar.roi_mask(g)
    assert roi[:, 4:16].all() and not roi[:, :4].any() and not roi[:, 16:].any()
    assert np.all(np.isnan(big[:, :4])) and np.all(np.isnan(big[:, 16:]))
    # u = 4 -> cu = -0.25 -> pixel 0; u = 5 -> cu = 0.25 -> pixel 0; u = 6 -> 0.75 -> pixel 1
    assert big[0, 4] == small[0, 0] and big[0, 5] == small[0, 0] and big[0, 6] == small[0, 1]
    # v = 0 -> cv = -0.25 -> row 0; v = 9 -> 4.25 -> row 4
    assert big[9, 15] == small[4, 5]
    # nearest neighbour: every value is one of the crop values
    vals = big[np.isfinite(big)]
    assert set(np.unique(vals)).issubset(set(small.ravel()))


def test_canvas_nearest_matches_to_crop_convention():
    g = zc.crop_geometry(1936, 1216, 518, 336)
    rng = np.random.default_rng(0)
    small = rng.random((336, 518)).astype(np.float32)
    big = ar.canvas_nearest(small, g)
    for u, v in [(100, 100), (967, 607), (1900, 1200), (40, 5)]:
        cu, cv = g.to_crop(np.array(u), np.array(v))
        iu, iv = int(np.floor(cu + 0.5)), int(np.floor(cv + 0.5))
        if 0 <= iu < 518 and 0 <= iv < 336:
            assert big[v, u] == small[iv, iu]
        else:
            assert np.isnan(big[v, u])
    # where the bilinear canvas is finite and the map is constant, both agree
    const = np.full((336, 518), 7.0, np.float32)
    a, b = ar.canvas_nearest(const, g), zc.to_canvas(const, g)
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 0 and np.allclose(a[both], b[both])
    assert np.isfinite(a).sum() >= np.isfinite(b).sum()


def test_roi_fraction_kitti_and_ddad():
    gk = zc.crop_geometry(1242, 375, 518, 168)
    gd = zc.crop_geometry(1936, 1216, 518, 336)
    for g, lo, hi in ((gk, 0.92, 0.95), (gd, 0.96, 0.99)):
        cols = ar.roi_mask(g).any(axis=0)
        assert lo < cols.mean() < hi
        assert ar.roi_mask(g).any(axis=1).all()            # no rows are cut (crop is horizontal only)


def test_mask_outside_roi():
    roi = np.array([[True, False], [False, True]])
    d = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    out = ar.mask_outside_roi(d, roi)
    assert out[0, 0] == 1 and out[1, 1] == 4 and np.isnan(out[0, 1]) and np.isnan(out[1, 0])
    with pytest.raises(ValueError):
        ar.mask_outside_roi(d, roi[:1])


# ------------------------------------------------------------------------------------------- LiDAR in ROI

def _intr():
    return {"fx": 500.0, "fy": 500.0, "cx": 250.0, "cy": 125.0}


SHAPE = (250, 500)


def _obstacle(z, x=0.0, n=10):
    """A 0.4 m x 0.4 m grid of points at depth z, centred 1 m above a flat road 1.5 m below the camera
    (camera y down, so the road is y = +1.5 and the obstacle centre y = +0.5)."""
    xs, ys = np.meshgrid(np.linspace(x - 0.2, x + 0.2, n), np.linspace(0.3, 0.7, n))
    return np.stack([xs.ravel(), ys.ravel(), np.full(n * n, z)], 1)


def test_lidar_near_roi_equals_lidar_near_with_full_roi_and_excludes_outside():
    plane = xc.plane_from_pitch_roll(0.0, 0.0, 1.5)
    cor, sup = xc.Corridor(half_width_m=1.5), xc.Support()
    X = np.concatenate([_obstacle(10.0), _obstacle(20.0, x=0.8)])
    full = np.ones(SHAPE, bool)
    a = lidar_near_roi(X, _intr(), full, plane, cor, sup)
    b = lidar_near(X, _intr(), SHAPE, plane, cor, sup)
    assert a["d_star"] == pytest.approx(b["d_star"]) and a["n_window"] == b["n_window"]
    assert a["d_star"] == pytest.approx(10.0)
    roi = full.copy()
    roi[:, 235:263] = False                                  # the near obstacle projects to cols 240-260
    c = lidar_near_roi(X, _intr(), roi, plane, cor, sup)
    assert c["d_star"] == pytest.approx(20.0)                # the far one (cols 265-275) is still seen
    assert c["n_fov"] == 100


def test_half_width_applies_on_both_sides():
    plane = xc.plane_from_pitch_roll(0.0, 0.0, 1.5)
    sup = xc.Support()
    roi = np.ones(SHAPE, bool)
    for x in (1.2, -1.2):
        X = _obstacle(10.0, x=x)
        X[:, 0] = x                                          # all points at the same lateral offset
        w15 = lidar_near_roi(X, _intr(), roi, plane, xc.Corridor(half_width_m=1.5), sup)
        w10 = lidar_near_roi(X, _intr(), roi, plane, xc.Corridor(half_width_m=1.0), sup)
        assert w15["d_star"] == pytest.approx(10.0) and math.isnan(w10["d_star"])
        # the method side uses the same Corridor: FM points at the same place behave identically
        h = xc.heights_above_plane(X, *plane)
        assert xc.in_corridor(X, h, xc.Corridor(half_width_m=1.5)).all()
        assert not xc.in_corridor(X, h, xc.Corridor(half_width_m=1.0)).any()


# ------------------------------------------------------------------------------------------- scene CRC

def _scene(name, s, b_all=None):
    s = np.asarray(s, dtype=np.float64)
    b = np.where(np.isposinf(s), np.nan, np.linspace(1.0, 3.0, s.size))
    return crc.Scene(name, s, b, b[np.isfinite(b)] if b_all is None else b_all)


def test_infeasible_when_k_too_small():
    scenes = [_scene(f"s{i}", [-0.5, -0.4]) for i in range(8)]
    assert 8 < 1 / 0.10 - 1
    assert math.isnan(crc.calibrate(scenes, 0.10, math.inf))
    scenes9 = [_scene(f"s{i}", [-0.5, -0.4]) for i in range(9)]
    assert crc.calibrate(scenes9, 0.10, math.inf) == 0.0


def test_no_violation_gives_q_zero_not_minus_inf():
    scenes = [_scene(f"s{i}", [-0.3, -0.2, -0.1]) for i in range(20)]
    q = crc.calibrate(scenes, 0.10, math.inf)
    assert q == 0.0                                          # d_safe = d_hat, never inflated
    assert crc.evaluate(scenes, q, math.inf)["risk"] == 0.0


def test_q_is_smallest_feasible_candidate():
    # 20 scenes, each with 10 frames; scene i has one frame with s = 0.01 * (i + 1), the rest negative
    scenes = [_scene(f"s{i}", [0.01 * (i + 1)] + [-0.1] * 9) for i in range(20)]
    a, k = 0.10, 20
    q = crc.calibrate(scenes, a, math.inf)
    R = crc.mean_loss_curve(scenes, np.array([q]), math.inf)[0]
    assert (k * R + 1) / (k + 1) <= a + 1e-12
    # bound needs R <= 0.055: at most 11 of the 20 frames (loss 0.1 each) may violate -> q = s of the 9th frame
    assert q == pytest.approx(0.09)
    smaller = np.nextafter(q, 0)
    R2 = crc.mean_loss_curve(scenes, np.array([smaller]), math.inf)[0]
    assert (k * R2 + 1) / (k + 1) > a
    assert q >= 0


def test_missed_frames_always_lose_and_cannot_be_rejected():
    sc = _scene("m", [math.inf, -1.0, -1.0, -1.0])
    assert crc.scene_loss(sc, 100.0, math.inf) == pytest.approx(0.25)
    assert crc.scene_loss(sc, 100.0, -1e9) == pytest.approx(0.25)    # everything with a d_hat rejected
    assert crc.accepted(sc.b, -1e9).tolist() == [True, False, False, False]
    # only missed frames left above the bound -> infeasible
    scenes = [crc.Scene(f"x{i}", np.array([math.inf, 0.5]), np.array([np.nan, 1.0]), np.array([1.0]))
              for i in range(20)]
    assert math.isnan(crc.calibrate(scenes, 0.10, math.inf))


def test_rejected_frames_stay_in_denominator_with_loss_zero():
    s = np.array([0.5, 0.5, -0.1, -0.1])
    b = np.array([3.0, 1.0, 2.0, 0.5])
    sc = crc.Scene("r", s, b, b)
    assert crc.scene_loss(sc, 0.0, math.inf) == pytest.approx(0.5)
    assert crc.scene_loss(sc, 0.0, 2.5) == pytest.approx(0.25)       # frame with b = 3 rejected, still /4
    ev = crc.evaluate([sc], 0.0, 2.5)
    assert ev["reject_rate_obstacle"] == pytest.approx(0.25)
    assert ev["cond_violation"] == pytest.approx(1 / 3)


def test_monotone_in_q_and_rejection():
    rng = np.random.default_rng(1)
    scenes = []
    for i in range(15):
        s = rng.normal(0.0, 0.2, 12)
        s[rng.random(12) < 0.05] = math.inf
        b = np.where(np.isposinf(s), np.nan, rng.normal(3.0, 0.5, 12))
        scenes.append(crc.Scene(f"s{i}", s, b, b[np.isfinite(b)]))
    qs = np.linspace(0, 1, 50)
    R = crc.mean_loss_curve(scenes, qs, math.inf)
    assert np.all(np.diff(R) <= 1e-15)
    allb = np.concatenate([sc.b_all for sc in scenes])
    risks = [crc.evaluate(scenes, 0.1, crc.reject_threshold(allb, r))["risk"] for r in (0.0, 0.1, 0.2, 0.5)]
    assert all(x >= y - 1e-15 for x, y in zip(risks, risks[1:]))


def test_reject_threshold_from_calibration_only():
    cal = [crc.Scene("c", np.array([0.1]), np.array([1.0]), np.arange(10, dtype=float))]
    test = [crc.Scene("t", np.array([0.1]), np.array([100.0]), np.array([100.0, 200.0]))]
    t = crc.reject_threshold(np.concatenate([sc.b_all for sc in cal]), 0.10)
    assert t == pytest.approx(np.quantile(np.arange(10.0), 0.9))
    assert crc.reject_threshold(np.arange(10.0), 0.0) == math.inf
    # run_splits: the threshold never depends on the held-out scenes
    scenes = [crc.Scene(f"s{i}", np.array([0.2, -0.2]), np.array([1.0 + i, 2.0 + i]),
                        np.array([1.0 + i, 2.0 + i, 5.0 + i])) for i in range(12)]
    rows = crc.run_splits(scenes, 10, 0.10, 0.10, 5, 7)
    rng = np.random.default_rng(7)
    for row in rows:
        perm = rng.permutation(12)
        exp = crc.reject_threshold(np.concatenate([scenes[j].b_all for j in perm[:10]]), 0.10)
        assert row["t"] == pytest.approx(exp)
    assert crc.reject_threshold(np.array([]), 0.2) == math.inf
    _ = test


def test_scene_validation_and_run_splits_pool():
    with pytest.raises(ValueError):
        crc.Scene("bad", np.array([math.inf]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        crc.Scene("bad", np.array([0.1]), np.array([np.nan]), np.array([]))
    scenes = [_scene(f"s{i}", [-0.1]) for i in range(5)]
    with pytest.raises(ValueError):
        crc.run_splits(scenes, 5, 0.10, 0.0, 3, 0)
    with pytest.raises(ValueError):
        crc.scene_loss(scenes[0], -0.1, math.inf)


def test_summarize_reports_infeasible_share():
    rows = [{"split": 0, "q_hat": 0.1, "t": math.inf, "feasible": 1, "risk_raw": 0.2, "risk": 0.05,
             "cond_violation": 0.05, "conservativeness_median": 0.1, "reject_rate_all": 0.0,
             "reject_rate_obstacle": 0.0, "missed_share": 0.0},
            {"split": 1, "q_hat": math.nan, "t": math.inf, "feasible": 0, "risk_raw": 0.4, "risk": math.nan,
             "cond_violation": math.nan, "conservativeness_median": math.nan, "reject_rate_all": math.nan,
             "reject_rate_obstacle": math.nan, "missed_share": math.nan}]
    s = crc.summarize(rows)
    assert s["infeasible_share"] == 0.5 and s["risk_mean"] == pytest.approx(0.05)
    assert s["risk_raw_mean"] == pytest.approx(0.3)
