"""motion1 (D-A39): synthetic tests of the travelled distance (S1, S2), the cross-check, the road scale of D and the verdict."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from metric_grounding.geometry import motion_length as ml  # noqa: E402
from metric_grounding.geometry.plane import normal_from_pitch_roll  # noqa: E402

INTR = {"fx": 2180.0, "fy": 2180.0, "cx": 968.0, "cy": 608.0}
H, PITCH, ROLL = 1.5, np.radians(0.5), np.radians(-0.3)
NCAL = normal_from_pitch_roll(PITCH, ROLL)


def project(X):
    return X[:, :2] / X[:, 2:] * 2180 + np.array([968, 608])


def motion(yaw=2.0, L=9.0):
    R = Rotation.from_euler("yxz", [yaw, 0.2, -0.1], degrees=True).as_matrix()
    c = np.array([0.4, 0.05, -1.0])
    return R, c / np.linalg.norm(c), L


def near_points(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-8, 8, n), rng.uniform(-3, 1.4, n), rng.uniform(9, 39, n)], 1)


def test_track_length_is_exact_without_noise():
    R, c, L = motion()
    X = near_points()
    l, rel = ml.track_lengths(X[:, 2], np.c_[X[:, :2] / X[:, 2:], np.ones(len(X))], (lambda P: P / P[:, 2:])((X - L * c) @ R), R, c, 2180, 0.5)
    np.testing.assert_allclose(l, L, rtol=1e-9)
    # the predicted relative error is the change of L for half a pixel along the motion
    Xq = (X - (L * (1 + rel))[:, None] * c) @ R
    d = np.linalg.norm(project(Xq) - project((X - L * c) @ R), axis=1)
    np.testing.assert_allclose(np.median(d), 0.5, rtol=0.05)


def test_near_length_with_noise_movers_and_depth_scale():
    R, c, L = motion()
    X = near_points()
    rng = np.random.default_rng(1)
    p, q = project(X), project((X - L * c) @ R) + rng.normal(0, 0.3, (len(X), 2))
    q[:80] = project((X[:80] + [0, 0, 4.0] - L * c) @ R)                     # 20 % move along with the car's direction
    args = (INTR, R, c, [8.0, 40.0], 1.0, 0.5, 0.05, 20)
    v, n = ml.near_length(p, q, X[:, 2], *args)
    assert abs(v / L - 1) < 0.01 and n > 100
    w, _ = ml.near_length(p, q, X[:, 2] * 1.05, *args[:3], [8.0, 42.0], *args[4:])
    assert abs(w / (1.05 * L) - 1) < 0.01                                    # a scale error of the depth goes straight into the length
    assert np.isnan(ml.near_length(p[:30], q[:30], X[:30, 2] + 100, *args)[0])


def test_road_ratio_from_points():
    R, c, L = motion(L=6.0)
    rng = np.random.default_rng(2)
    x, z = rng.uniform(-4, 4, 300), rng.uniform(8, 25, 300)
    X = np.stack([x, (H - NCAL[0] * x - NCAL[2] * z) / NCAL[1], z], 1)
    p, q = project(X), project((X - L * c) @ R) + rng.normal(0, 0.2, (300, 2))
    q[:60] += rng.uniform(3, 10, (60, 2))
    kw = dict(inlier_px=1.0, min_points=30, samples=500, max_normal_diff_deg=3.0, seed=0, frame_id="a")
    r = ml.segment_road_ratio(p, q, INTR, R, c, NCAL, **kw)
    assert r["reason"] == "ok" and abs(r["ratio"] / (L / H) - 1) < 0.01
    assert ml.segment_road_ratio(p[:20], q[:20], INTR, R, c, NCAL, **kw)["reason"] == "too_few_points"
    assert ml.segment_road_ratio(p, q, INTR, R, c, normal_from_pitch_roll(PITCH + np.radians(5), ROLL), **kw)["reason"] == "normal"


def test_road_ratio_from_images():
    """The entry-point path (corners, LK over five frames, direct alignment) on a rendered textured road, 1 m per frame."""
    import torch
    from run_motion1_c import road_tracks

    from metric_grounding.utils.config import load_yaml

    C, C0 = (load_yaml(REPO / "configs" / "experiments" / f) for f in ("motion1_v1.yaml", "motion0_v1.yaml"))
    rng = np.random.default_rng(0)
    tex = gaussian_filter(rng.standard_normal((2400, 1000)), 1.5) + 2 * gaussian_filter(rng.standard_normal((2400, 1000)), 4)
    tex = 120 + 35 * tex / tex.std()                                          # 2 cm per texel, 48 m x 20 m
    v, u = np.mgrid[0:1216, 0:1936].astype(np.float64)
    d = np.stack([(u - 968) / 2180, (v - 608) / 2180, np.ones_like(u)], -1)
    s0 = d @ NCAL

    def render(z0):                                                           # camera centre at (0, 0, -z0) without rotation
        s = np.where(s0 > 0.03, (H + NCAL[2] * z0) / np.maximum(s0, 0.03), np.nan)
        X, Z = s * d[..., 0], s * d[..., 2] - z0
        im = map_coordinates(tex, [np.nan_to_num(Z) / 0.02, np.nan_to_num(X) / 0.02 + 500], order=1, mode="mirror")
        return np.where(np.isfinite(s), im, 100).clip(0, 255).astype(np.uint8)

    imgs = {30 - k: render(1.0 * k) for k in range(6)}
    F = {"h": H, "pitch": PITCH, "roll": ROLL}
    asked = []

    def get(k):
        asked.append(k)
        return imgs[k]

    p, q = road_tracks(get, 30, s0 > 0.04, F, INTR, C, C0["tracks"], "cuda" if torch.cuda.is_available() else "cpu")
    assert len(p) > 100 and max(asked) == 30 and min(asked) == 25              # no frame after the reference frame
    r = ml.segment_road_ratio(p, q, INTR, np.eye(3), np.array([0, 0, -1.0]), NCAL, 1.0, 30, 500, 3.0, 0, "a")
    assert r["reason"] == "ok" and abs(r["ratio"] / (5.0 / H) - 1) < 0.01


def test_chain_adds_segments_along_their_directions():
    turn = Rotation.from_euler("y", 10, degrees=True).as_matrix()
    s = {"R": turn, "c": np.array([0, 0, -1.0]), "ratio": 3.0}
    x, R, want = np.zeros(3), np.eye(3), []
    for _ in range(6):
        x, R = x + R @ (3.0 * s["c"]), R @ turn
        want.append(np.linalg.norm(x))
    np.testing.assert_allclose(ml.chain_segments([s] * 6, 2), want)
    bad = s | {"ratio": float("nan")}
    lost = {"R": None, "c": None, "ratio": float("nan")}
    np.testing.assert_allclose(ml.chain_segments([s, bad, s, lost, s, s], 2), want)
    assert ml.chain_segments([bad, bad, s, bad, s, s], 2) is None
    assert ml.chain_segments([lost] * 6, 6) is None
    mix = ml.chain_segments([s | {"R": np.eye(3)}, bad | {"R": np.eye(3)}, s | {"R": np.eye(3), "ratio": 5.0}], 1)
    np.testing.assert_allclose(mix, [3, 7, 12])                               # two equally near neighbours: their mean


def test_length_fit():
    o = [5, 10, 15, 20, 25, 30]
    y = np.array([1.2 * k - 0.004 * k * k for k in o])
    bad = y.copy()
    bad[4] *= 1.3
    np.testing.assert_allclose(ml.fit_lengths(o, bad, 3), y, rtol=5e-3)
    gap = y.copy()
    gap[[1, 5]] = np.nan
    np.testing.assert_allclose(ml.fit_lengths(o, gap, 3), y, rtol=1e-6)
    assert ml.fit_lengths(o, [1, np.nan, np.nan, 4, np.nan, np.nan], 3) is None
    assert ml.fit_lengths(o, [5, 4, 3, 2, 1, 0.5], 3) is None


def test_combination_and_check():
    a, b = np.array([1.0, 2.0]), np.array([4.0, 2.2])
    assert ml.combine(a, b, "S1") is a and ml.combine(a, b, "S2") is b
    np.testing.assert_allclose(ml.combine(a, b, "GM"), [2.0, np.sqrt(4.4)])
    assert ml.combine(None, b, "GM") is b and ml.combine(a, None, "GM") is a and ml.combine(None, b, "S1") is None
    assert ml.check_value(a, b) == pytest.approx(np.log(1.1))
    assert np.isnan(ml.check_value(a, None)) and np.isnan(ml.check_value(None, b))


def test_causal_median_ignores_later_frames():
    ranks = list(range(40))
    v = [1.0] * 31 + [9.0] * 9
    v[3] = float("nan")
    assert ml.causal_median(ranks, v, 30, 30, 0.5) == 1.0
    assert np.isnan(ml.causal_median(ranks[:15], v[:15], 30, 30, 0.5))        # 14 of 31 frames
    assert ml.causal_median(ranks[:17], v[:17], 30, 30, 0.5) == 1.0           # 16 of 31


def test_window_scale_of_the_views():
    from run_motion1_d import window_scale

    ok, no = (lambda s: {"valid": 1, "s": s}), {"valid": 0, "s": float("nan")}
    assert window_scale([ok(1), ok(2), ok(3), ok(9), no, no, no]) == 2.5
    assert np.isnan(window_scale([ok(1), ok(2), ok(3), no, no, no, no]))
    assert window_scale([ok(1), ok(2), ok(3), no, no]) == 2 and np.isnan(window_scale([ok(1), ok(2), no, no, no]))
    assert window_scale([ok(4)]) == 4 and np.isnan(window_scale([no]))


def test_view_scale_uses_the_original_canvas(tmp_path):
    """A road plane at 1.5 m seen in the crop at half depth scale gives the road scale 2 with the original mask and K."""
    from run_motion1_d import view_scales

    from metric_grounding.geometry import zp_crop as zc

    g = zc.crop_geometry(1936, 1216, 518, 336)
    v, u = np.mgrid[0:336, 0:518]
    U, V = (u + g.ox + 0.5) / g.sx - 0.5, (v + g.oy + 0.5) / g.sy - 0.5
    s = np.stack([(U - 968) / 2180, (V - 608) / 2180, np.ones_like(U)], -1) @ NCAL
    depth = np.where(s > 0.02, H / np.maximum(s, 0.02), 90.0) / 2
    road = np.zeros((1216, 1936), bool)
    road[760:1150, 500:1400] = True
    np.savez(tmp_path / "m.npz", road_bits=np.packbits(road), shape=np.array(road.shape))
    view = {"mask": str(tmp_path / "m.npz"), "K": INTR, "h": H, "id": "a/0"}
    out, _ = view_scales(depth[None].astype(np.float32), (g.w, g.h, g.rw, g.rh, g.ox, g.oy, g.out_w, g.out_h), [view],
                         {"min_road_pixels": 2000, "samples": 200, "seed": 0, "stride": 3})
    assert out[0]["valid"] == 1 and abs(out[0]["s"] / 2 - 1) < 0.005


def test_estimation_cannot_open_the_true_motion():
    """The extra entries both estimation entry points put on the forbidden list."""
    from metric_grounding.data.zp_guard import zp_guard_lists
    from metric_grounding.utils.config import load_yaml
    from metric_grounding.utils.gt_guard import GroundTruthGuard

    idir = REPO / load_yaml(REPO / "configs" / "experiments" / "motion1_v1.yaml")["motion0"]["inputs"]
    if not (idir / "oracle_translation.csv").exists():
        pytest.skip("run directory not on this machine")
    dirs, fs = zp_guard_lists(load_yaml(REPO / "configs" / "paths.yaml"), REPO / "outputs", [idir])
    for script in ("run_motion1_c.py", "run_motion1_d.py"):
        text = (REPO / "scripts" / script).read_text(encoding="utf-8")
        assert 'fs += [str(idir / "oracle_rotation.npz"), str(idir / "oracle_translation.csv")]' in text
    fs += [str(idir / "oracle_rotation.npz"), str(idir / "oracle_translation.csv")]
    with GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=fs):
        open(idir / "refs.csv").close()
        for f in ("oracle_translation.csv", "oracle_rotation.npz"):
            with pytest.raises(Exception):
                open(idir / f, "rb")


# ---- evaluation side -------------------------------------------------------------------------------------------------

GATE = {"pass": {"max_ratio": 0.50, "max_ratio_upper": 0.70}, "partial": {"max_ratio": 0.67, "max_ratio_upper": 0.85}, "min_coverage": 0.5}


@pytest.mark.parametrize("r,u,c,want", [(0.50, 0.69, 0.5, "pass"), (0.50, 0.70, 0.9, "partial"), (0.51, 0.6, 0.9, "partial"), (0.67, 0.849, 0.5, "partial"),
                                        (0.67, 0.85, 0.9, "stop"), (0.68, 0.7, 0.9, "stop"), (0.3, 0.4, 0.49, "stop"), (float("nan"), 0.4, 0.9, "stop")])
def test_verdict_levels(r, u, c, want):
    from metric_grounding.eval import motion1 as m1

    assert m1.level(r, u, c, GATE) == want


def test_verdict_is_the_lower_level_of_the_two_denominators():
    from metric_grounding.eval import motion1 as m1
    from metric_grounding.utils.config import load_yaml

    G = load_yaml(REPO / "configs" / "experiments" / "motion1_v1.yaml")["gate"]
    assert G["denominators"] == ["A_corr", "A"] and {k: G[k] for k in ("pass", "partial", "min_coverage")} == GATE
    both = lambda corr, raw: m1.lower_level([m1.level(*corr, 0.8, G), m1.level(*raw, 0.8, G)])      # noqa: E731
    good, mid, bad = (0.40, 0.55), (0.55, 0.70), (0.90, 1.10)
    assert both(good, good) == "pass"
    assert both(good, mid) == both(mid, good) == both(mid, mid) == "partial"
    assert both(good, bad) == both(bad, good) == both(mid, bad) == both(bad, bad) == "stop"
    assert both((0.40, 0.55), (0.50, 0.75)) == "partial"                      # the interval against A alone lowers it


def test_statistics_use_the_same_cells():
    from metric_grounding.eval import motion1 as m1

    sc = np.repeat(["a", "b"], 4)
    err = np.array([0.1, 0.1, 0.1, np.nan, 0.2, 0.2, 0.2, 9.0])
    cov = np.array([1, 1, 1, 1, 1, 1, 1, 0], bool)
    A = np.array([0.2, 0.2, 0.2, 7, 0.4, 0.4, 0.4, 7])
    s = m1.row_stats(sc, np.ones(8, bool), err, cov, {"A": A, "A_corr": A / 2}, 3)
    assert s["err_pct"] == pytest.approx(15) and s["ratio_A"] == pytest.approx(0.5) and s["ratio_A_corr"] == pytest.approx(1.0)
    assert s["coverage_pct"] == 75 and s["covered"] == 6 and s["scenes"] == 2
    ci = m1.ratio_ci(sc, np.ones(8, bool), err, cov, A, 3, 200, 0)
    assert ci["estimate"] == pytest.approx(0.5) and ci["lo"] == pytest.approx(0.5) and ci["hi"] == pytest.approx(0.5)
    d = m1.difference_ci(sc, np.ones(8, bool), err, cov, A, cov, 3, 200, 0)
    assert d["estimate"] == pytest.approx(-0.15) and d["hi"] < 0 and d["cells"] == 6


def test_cell_error_matches_motion0():
    from metric_grounding.eval import motion0 as m0
    from metric_grounding.eval import motion1 as m1

    p, g = np.array([50.0, 55.0, 90.0]), np.array([100.0] * 3)
    assert m1.scaled_error(m1.median_log_ratio(p, g), 2.0) == pytest.approx(m0.cell_error(p, g, 2.0))
    assert np.isnan(m1.median_log_ratio(np.array([1.0, np.nan]), g[:2]))
