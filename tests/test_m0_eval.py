"""Unit tests of the M0 method profile, risks, areas, rejection and probe (plan docs/m/m0_plan.md v2), synthetic only."""

import math

import numpy as np
import pytest

from metric_grounding.eval import m0_labels as ml
from metric_grounding.eval import m0_probe as mp
from metric_grounding.eval import polar_eval as pe
from metric_grounding.eval import scene_cov as cov
from metric_grounding.geometry import polar_profile as pp
from metric_grounding.verify import x0_corridor as xc

SEC, SUP = pp.Sector(), pp.PixelSupport()
INF, NAN = float("inf"), float("nan")
INTR = {"fx": 320.0, "fy": 320.0, "cx": 259.0, "cy": 80.0}


def prof(**bins):
    r = np.full(SEC.n_bins, INF)
    for k, v in bins.items():
        r[int(k[1:])] = v
    return r


# ---------------------------------------------------------------------------- method profile

def render(box_r=12.0, scale=1.0, H=1.65, u=(240, 278), z_wall=60.0):
    """Depth of a flat road plus an upright box (0-1.5 m high) at Z = box_r over image columns u; depth / scale."""
    v, _ = np.mgrid[0:168, 0:518]
    ray = (v - INTR["cy"]) / INTR["fy"]
    d = np.where(ray > H / z_wall, H / np.maximum(ray, 1e-9), z_wall)
    y = ray * box_r
    box = (y <= H) & (y >= H - 1.5)
    d[:, u[0]:u[1]] = np.where(box, np.minimum(d, box_r), d)[:, u[0]:u[1]]
    return d / scale


def fm(depth, n, c):
    X, rows, _ = xc.backproject(depth, INTR)
    return pp.profile_from_points(X, rows, xc.heights_above_plane(X, n, c), INTR["fx"], INTR["fy"], SEC, SUP)


def test_scaled_plane_road_height_zero_and_unscaled_intercept_fails():
    n, H = np.array([0.0, 1.0, 0.0]), 1.65
    k, n2, c2 = pp.scaled_plane(n, H / 1.2, H, True, n, H)
    assert abs(k - 1.2) < 1e-12 and abs(c2 - H) < 1e-12
    X = xc.backproject(render(scale=1.2, u=(0, 0)) * k, INTR)[0]
    road = X[X[:, 2] < 30]
    assert np.allclose(xc.heights_above_plane(road, n2, c2), 0, atol=1e-9)
    assert np.allclose(xc.heights_above_plane(road, n2, H / 1.2), -(H - H / 1.2), atol=1e-9)
    nc = np.array([0.0, math.cos(0.01), math.sin(0.01)])
    assert pp.scaled_plane(n, 1.0, H, False, nc, H)[0] == 1.0 and pp.scaled_plane(n, 1.0, H, False, nc, H)[1] is not n


def test_profile_finds_box_at_its_range_and_columns():
    n = np.array([0.0, 1.0, 0.0])
    k, n2, c2 = pp.scaled_plane(n, 1.65 / 1.2, 1.65, True, n, 1.65)
    r, cnt, mem = fm(render(12.0, 1.2) * k, n2, c2)
    hit = np.flatnonzero(np.isfinite(r))
    th = np.degrees(np.arctan((np.array([240, 277]) - INTR["cx"]) / INTR["fx"]))
    assert hit.min() == pp.bin_index(th[:1], SEC)[0] and hit.max() == pp.bin_index(th[1:], SEC)[0]
    assert np.allclose(r[hit], 12.0, atol=0.05) and (cnt[hit] >= 4).all() and set(mem[mem >= 0]) == set(hit)


def test_profile_support_floor_and_rows():
    def pts(n, r, rows):
        return np.tile([0.05, 0.6, r], (n, 1)), np.array(rows), np.full(n, 1.0)
    f = lambda X, rows, h: pp.profile_from_points(X, rows, h, 320.0, 320.0, SEC, SUP)[0][22]
    assert SUP.needed(10.0, 320, 320) == pytest.approx(15.36) and SUP.needed(40.0, 320, 320) == 4
    assert f(*pts(4, 39.0, [1, 1, 2, 2])) == pytest.approx(39.0, abs=1e-3)
    assert f(*pts(4, 39.0, [1, 1, 1, 1])) == INF and f(*pts(3, 39.0, [1, 2, 3])) == INF
    assert f(*pts(10, 10.0, range(10))) == INF and np.isfinite(f(*pts(16, 10.0, range(16))))


@pytest.mark.parametrize("r,n", [(5.0, 5), (11.0, 3), (12.0, 1), (30.0, 1)])
def test_dilation_shadow_width(r, n):
    assert np.isfinite(pp.dilate(prof(b20=r), SEC)).sum() == n


def test_dilation_uses_the_neighbours_own_range_and_empty_bins_cast_none():
    d = pp.dilate(prof(b20=5.0, b21=30.0), SEC)
    assert d[21] == 5.0 and d[23] == INF and np.isinf(pp.dilate(prof(), SEC)).all()


def test_safe_range_reject_does_not_spread():
    rej = np.zeros(SEC.n_bins, bool)
    rej[20] = True
    s = pp.safe_range(prof(b21=10.0), 0.1, SEC, rej)
    assert s[20] == 3.0 and s[21] == pytest.approx(10 * math.exp(-0.1)) and s[19] == pytest.approx(40 * math.exp(-0.1))


def test_path_footprint_margin_and_cut():
    def bound_for(lat, z=15.0):                                                # an obstacle at lateral offset lat
        b = np.full(SEC.n_bins, 40.0)
        b[pp.bin_index(np.degrees(np.arctan2([lat], [z])), SEC)[0]] = math.hypot(lat, z)
        return b
    assert pp.cleared_on_path(bound_for(0.7), 0.0, SEC) < 15.1
    assert pp.cleared_on_path(bound_for(0.95), 0.0, SEC) < 15.1
    assert pp.cleared_on_path(bound_for(1.6), 0.0, SEC) == 40.0                # beyond 1.0 m plus one bin width
    full = np.full(SEC.n_bins, 40.0)
    assert pp.cleared_on_path(full, 0.0, SEC) == 40.0
    assert pp.cleared_on_path(full, 0.04, SEC) == pytest.approx(pp.sector_exit_m(0.04, SEC))
    full[22] = 3.0                                                            # a rejected bin ends the path
    assert pp.cleared_on_path(full, 0.0, SEC) <= 3.1


def test_path_truth_core_versus_method_footprint():
    def pts(lat):
        X = np.tile([lat, 0.65, 15.0], (5, 1))
        f = ml.prepare(X, np.ones(5), np.ones(5, bool), np.zeros(3), SEC)
        return ml.first_on_path(f, ml.band(f, SEC), 0.0, 0.8, SEC)
    assert math.isnan(pts(0.9)) and pts(0.7) == pytest.approx(15.0)


# ---------------------------------------------------------------------------- risk and calibration

def star(**bins):
    r, st = np.full(SEC.n_bins, NAN), np.full(SEC.n_bins, ml.NONE)
    for k, v in bins.items():
        r[int(k[1:])], st[int(k[1:])] = v, ml.CLEAN
    return r, st


def test_segments_join_gap_and_suspect_break():
    r, st = star(b0=10, b1=10.9, b2=12.5, b4=12.5, b6=12.5, b7=12.6)
    st[5] = ml.SUSPECT
    assert pe.segments(r, st)[:8].tolist() == [0, 0, 1, -1, 2, -1, 3, 3]


def test_pedestrian_is_not_diluted_by_a_wall():
    r, st = star(**{f"b{i}": 20.0 for i in range(20)}, b30=8.0)
    w = pe.frame_weights(r, st)
    m = pe.margins(np.where(np.arange(44) == 30, INF, 20.0), r, st, SEC)
    assert w.sum() == pytest.approx(1) and pe.SceneBins("a", m[None], w[None]).loss(0.0) == pytest.approx(0.5)


def random_scene(rng, name, F=12):
    M, W = [], []
    for _ in range(F):
        st = rng.choice([ml.NONE, ml.CLEAN, ml.SUSPECT], SEC.n_bins, p=[0.3, 0.6, 0.1])
        r = np.where(st == ml.CLEAN, rng.uniform(3, 40, SEC.n_bins), NAN)
        M.append(pe.margins(np.where(rng.random(44) < 0.1, INF, np.nan_to_num(r, nan=30) * rng.lognormal(0, .3, 44)), r, st, SEC))
        W.append(pe.frame_weights(r, st))
    return pe.SceneBins(name, np.array(M), np.array(W), rng.random((F, 44)) < 0.1)


def test_loss_range_monotone_and_empty_frames_do_not_matter():
    sc = random_scene(np.random.default_rng(0), "a")
    L = [sc.loss(x) for x in np.linspace(0, 3, 50)]
    assert all(0 <= x <= 1 for x in L) and all(a >= b for a, b in zip(L, L[1:]))
    e = pe.SceneBins("e", np.vstack([sc.m, np.full((3, 44), -np.inf)]), np.vstack([sc.w, np.zeros((3, 44))]),
                     np.vstack([sc.reject, np.zeros((3, 44), bool)]))
    assert e.loss(0.1) == pytest.approx(sc.loss(0.1))


def test_pool_lambda_is_the_smallest_that_meets_alpha():
    S = [random_scene(np.random.default_rng(i), str(i)) for i in range(8)]
    lam = pe.pool_lambda(S, 0.1)
    assert np.mean([s.loss(lam) for s in S]) <= 0.1 + 1e-9 < np.mean([s.loss(lam - 1e-6) for s in S])


def test_crc_matches_scene_cov_when_every_frame_has_one_bin():
    rng, A, B = np.random.default_rng(3), [], []
    for i in range(20):
        y, a = np.log(rng.uniform(5, 40, 30)), None
        a = np.minimum(math.log(40), y + rng.normal(0.0, 0.2, 30))
        A.append(cov.SceneRow(str(i), np.ones(30, bool), y, a, np.ones(30), np.full(30, NAN)))
        B.append(pe.SceneBins(str(i), (a - y)[:, None], np.ones((30, 1))))
    assert pe.crc_lambda(B, 0.10) == pytest.approx(cov.calibrate_crc(A, 0.10, INF))
    assert math.isnan(pe.crc_lambda(B[:5], 0.10))


# ---------------------------------------------------------------------------- areas, rejection, occ2d

def test_areas_match_closed_form_and_full_rejection_scores_zero():
    r, st = star(b0=10.0)
    ro = np.full(44, NAN)
    ro[0], ro[1] = 10.0, 25.0                                                  # bin 1 empty, observed to 25 m
    s = np.full(44, 40.0)
    s[0], s[1] = 14.0, 20.0
    a, k = pe.frame_areas(s, r, st, ro, SEC), 0.5 * math.radians(1.0)
    assert a["bins"] == 2 and a["free_truth"] == pytest.approx(k * (100 - 9 + 625 - 9))
    assert a["free_declared"] == pytest.approx(k * (100 - 9 + 400 - 9))
    assert a["wrong_occupied"] == pytest.approx(k * (121 - 100)) and a["wrong_occluded"] == pytest.approx(k * (196 - 121))
    assert pe.l_area(a) == pytest.approx(96 / (96 + 482)) and pe.u_area(a) == pytest.approx(482 / 707)
    z = pe.frame_areas(np.full(44, 3.0), r, st, ro, SEC)
    assert pe.u_area(z) == 0 and pe.l_area(z) == 0


def test_reject_count_order_and_ties():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=997), 1)
    s[:100] = -INF
    sc, fr, b = rng.integers(0, 5, 997).astype(str), np.arange(997) // 44, np.arange(997) % 44
    R = pe.select_reject(s, sc, fr, b)
    p = rng.permutation(997)
    assert R.sum() == 99 and np.array_equal(pe.select_reject(s[p], sc[p], fr[p], b[p]), R[p])
    assert pe.select_reject(np.zeros(20), ["b"] * 10 + ["a"] * 10, np.zeros(20), np.arange(20)).nonzero()[0].tolist() == [10, 11]
    with pytest.raises(ValueError):
        pe.select_reject(np.array([NAN, 1.0]), [0, 0], [0, 0], [0, 1])


def test_occ2d_drops_the_crossing_segment():
    p = np.full((4, 8), 0.1)
    e = pe.log_edges(SEC)
    assert np.allclose(e, [3, 4.15, 5.73, 7.92, 10.95, 15.14, 20.93, 28.94, 40], atol=0.01)
    assert np.allclose(pe.occ2d(p, np.array([INF, 40.0, 11.0, 4.0]), SEC), [0.8, 0.8, 0.4, 0.0])


def test_first_hit_targets():
    y, use = pe.first_hit_targets(np.array([12.0, NAN, NAN, 40.0]), np.array([1, 0, 2, 1]), np.array([12.0, 16.0, 40.0, 40.0]), SEC)
    assert y[0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0] and use[0].all() and y[3, 7]
    assert not y[1].any() and use[1].tolist() == [True] * 5 + [False] * 3 and not use[2].any()


def test_violation_class_order():
    f = pe.violation_class
    assert f(True, True, 1.0, False) == "occlusion" and f(False, True, 1.0, False) == "plane"
    assert f(False, False, math.log(1.6), True) == f(False, False, 0.0, False) == "missed"
    assert f(False, False, math.log(1.3), True) == "radial" and f(False, False, 0.05, True) == "support"


# ---------------------------------------------------------------------------- probe

def probe_data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    G, T = rng.normal(size=(n, 5)), rng.normal(size=(n, 40))
    return G, T, (G[:, 0] + T[:, 3] + rng.normal(size=n) > 0).astype(int), np.array(["kitti", "av2"])[(np.arange(n) % 3 == 0) * 1]


def run_probe(train, target):
    G, T, y, rig = train
    fit = np.arange(len(y)) < int(0.85 * len(y))
    tr = mp.fit_transform(G[fit], T[fit], mp.rig_weights(rig[fit]), 8)
    m = mp.fit_probe(tr.apply(G[fit], T[fit]), y[fit], mp.rig_weights(rig[fit]), tr.apply(G[~fit], T[~fit]), y[~fit],
                     mp.rig_weights(rig[~fit]), (0.01, 0.1, 1.0))
    return tr, m, mp.predict(m, tr.apply(target[0], target[1]))


def test_probe_is_bitwise_independent_of_the_target_rig():
    tr = probe_data()
    a, b = run_probe(tr, probe_data(1)), run_probe(tr, tuple(x * 50 if x.dtype.kind == "f" else x for x in probe_data(2)))
    for k in ("mean", "std", "pca_mean", "basis"):
        assert np.array_equal(getattr(a[0], k), getattr(b[0], k))
    assert np.array_equal(a[1]["coef"], b[1]["coef"]) and a[1]["C"] == b[1]["C"] and not np.array_equal(a[2], b[2])


def test_probe_fit_ignores_the_selection_part_and_pca_is_orthonormal():
    G, T, y, rig = probe_data()
    T2 = T.copy()
    T2[510:] += 9
    a, b = run_probe((G, T, y, rig), probe_data(1))[0], run_probe((G, T2, y, rig), probe_data(1))[0]
    assert np.array_equal(a.basis, b.basis) and np.array_equal(a.std, b.std)
    assert np.allclose(a.basis.T @ a.basis, np.eye(8)) and (a.basis[np.abs(a.basis).argmax(0), np.arange(8)] > 0).all()


def test_rig_weights_and_scene_split():
    rig, y = np.array(["a"] * 6 + ["b"] * 2), np.array([1, 0, 0, 0, 0, 0, 1, 0])
    w = mp.rig_weights(rig)
    assert w[:6].sum() == pytest.approx(w[6:].sum())
    w = mp.rig_weights(rig, y)
    assert w[0] == pytest.approx(w[1:6].sum()) == pytest.approx(w[6])
    f, s = mp.split_scenes([f"s{i}" for i in range(20)] * 2, 0.85, 1)
    assert len(f) == 17 and len(s) == 3 and not set(f) & set(s) and mp.split_scenes([f"s{i}" for i in range(20)], 0.85, 1) == (f, s)


def test_token_columns_follow_the_image_columns():
    e = np.linspace(-22, 22, 45)
    W = mp.token_columns(e, 323.0, 253.6, 37)
    assert np.allclose(W.sum(1), 1)
    c = W @ (np.arange(37) * 14 + 6.5)                                         # mean pixel column of each strip
    assert np.abs(c - (253.6 + 323.0 * np.tan(np.radians(SEC.centres_deg)))).max() <= 7.0
    t = np.zeros((12, 37, 2))
    t[:4, :, 0], t[8:, :, 1] = 1, 2
    assert np.allclose(mp.token_strips(t, W)[0], [1, 0, 0, 0, 0, 2])


def test_balanced_error():
    assert mp.balanced_error([1, 1, 0, 0], [1, 0, 0, 0]) == 0.25 and math.isnan(mp.balanced_error([1, 1], [1, 1]))
