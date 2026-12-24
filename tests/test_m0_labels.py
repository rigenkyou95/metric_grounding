"""Unit tests of the M0 polar grid, label filter, truth regions and path truth (plan docs/m/m0_plan.md v2)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_m0_review_sheets as rs  # noqa: E402

from metric_grounding.eval import m0_labels as ml
from metric_grounding.geometry import polar_profile as pp
from metric_grounding.utils.config import load_yaml

SEC, RULE = pp.Sector(), ml.Rule()
SPEC = ml.LidarSpec(density_per_deg2=1.0, el_min_deg=-25.0)
CAM_H, NAN = 1.65, float("nan")


def frame(X, roi=None):
    X = np.asarray(X, dtype=float)
    return ml.prepare(X, CAM_H - X[:, 1], np.ones(len(X), bool) if roi is None else roi, np.zeros(3), SEC)


def target(theta_deg, r, heights=(0.6, 1.8), n=60, seed=0, spread=0.1, depth=0.1):
    """Upright target: n points around one direction, heights uniform in the given range."""
    g = np.random.default_rng(seed)
    t, rr = math.radians(theta_deg), r + g.uniform(0, depth, n)
    lat = g.uniform(-spread, spread, n)
    return np.stack([rr * math.sin(t) + lat * math.cos(t), CAM_H - g.uniform(*heights, n),
                     rr * math.cos(t) - lat * math.sin(t)], 1)


def neighbour(X):
    return ml.neighbour_pool(X, CAM_H - X[:, 1], SEC, RULE)


def label(X, neighbours=(), **kw):
    return ml.bin_profile(frame(X), SEC, RULE, kw.get("spec", SPEC), list(neighbours))


# ---------------------------------------------------------------------------- polar grid

def test_bins_edges_and_centres():
    assert SEC.n_bins == 44 and SEC.centres_deg[0] == -21.5 and SEC.centres_deg[-1] == 21.5
    assert pp.bin_index(np.array([-22.0, -21.0001, 0.0, 21.999, 22.0, -22.001]), SEC).tolist() == [0, 0, 22, 43, -1, -1]


def test_polar_direction_and_range():
    th, r = pp.polar(np.array([[3.0, 9.0, 4.0], [-1.0, 0.0, 1.0]]))
    assert np.allclose(th, [math.degrees(math.atan2(3, 4)), -45.0]) and np.allclose(r, [5.0, math.sqrt(2)])


# ---------------------------------------------------------------------------- filter

def test_solid_target_is_clean_and_distance_right():
    X = np.vstack([target(0.5, 12.0), target(0.5, 12.0, heights=(0.25, 0.45), n=10)])
    p = label(X, [neighbour(X)])
    assert p["status"][22] == ml.CLEAN and abs(ml.r_star(p)[22] - 12.05) < 0.1
    assert (p["f1"][22], p["f2"][22], p["f3"][22]) == (1, 1, 1)


def test_f1_is_a_diagnostic_and_does_not_reject():
    spec = ml.LidarSpec(20.0, -25.0)
    X = target(0.5, 4.0, n=5)
    near = label(X, [neighbour(X)], spec=spec)
    assert near["n_exp"][22] > 500 and near["f1"][22] == 0 and near["status"][22] == ml.CLEAN
    far = label(target(0.5, 35.0, n=5), spec=spec)
    assert far["f1"][22] == 1


def floating_plume(seed=1):
    """Droplets at 6 m hiding nothing: most beams of the same directions return from a wall at 25 m."""
    g = np.random.default_rng(seed)
    d = np.stack([g.uniform(-0.03, 0.03, 400), g.uniform(-0.02, 0.10, 400), np.ones(400)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    R = np.where(np.arange(400) % 4 == 0, 6.0, 25.0)
    return d * R[:, None]


def test_unconfirmed_floating_cluster_is_rejected_and_next_return_is_the_wall():
    X, b = floating_plume(), 22
    p = label(X, [neighbour(X[X[:, 2] > 15])])                               # the neighbour sweep sees only the wall
    assert p["f2"][b] == 0 and p["pen"][b] > 0.5 and (p["f3"][b], p["foot"][b], p["status"][b]) == (0, 0, ml.SUSPECT)
    assert np.isnan(ml.r_star(p)[b]) and abs(p["r_first"][b] - 6.0) < 0.1 and abs(p["r_next"][b] - 25.0) < 0.2


def test_persistent_spray_is_kept_by_design():
    """Declared limit of the rule (plan 2.2): a plume confirmed by a neighbour sweep, or without any neighbour sweep
    (1 Hz scenes), stays an obstacle although F2 fails."""
    for nb in ([neighbour(floating_plume(seed=2))], []):
        p = label(floating_plume(), nb)
        assert p["f2"][22] == 0 and p["status"][22] == ml.CLEAN


def test_unconfirmed_cluster_that_touches_the_ground_is_kept():
    X = np.vstack([target(0.5, 12.0), target(0.5, 12.0, heights=(0.25, 0.45), n=5)])
    p = label(X, [(np.zeros(0), np.zeros(0))])
    assert p["f3"][22] == 0 and p["foot"][22] > 0 and p["status"][22] == ml.CLEAN


def test_f2_keeps_penetrable_cluster_that_touches_the_ground():
    X = np.vstack([floating_plume(), target(0.5, 6.0, heights=(0.25, 0.45), n=5)])
    assert label(X)["f2"][22] == 1


def test_f2_keeps_solid_cluster_without_foot():
    p = label(target(0.5, 12.0))
    assert p["foot"][22] == 0 and p["pen"][22] == 0 and p["f2"][22] == 1


def test_f2_not_applicable_when_the_foot_is_below_the_lowest_beam():
    p = label(floating_plume(), spec=ml.LidarSpec(1.0, -5.0))
    assert p["f2"][22] == -1 and p["status"][22] == ml.CLEAN


def test_f3_one_match_is_enough_and_no_neighbour_is_not_applicable():
    X, empty = target(0.5, 12.0), (np.zeros(0), np.zeros(0))
    assert label(X)["f3"][22] == -1 and label(X)["status"][22] == ml.CLEAN
    assert label(X, [empty])["status"][22] == ml.SUSPECT
    assert label(X, [empty, neighbour(target(1.5, 13.5))])["f3"][22] == 1
    assert label(X, [neighbour(target(0.5, 15.8))])["f3"][22] == 0            # more than 3 m away
    assert label(X, [neighbour(target(5.0, 12.0))])["f3"][22] == 0            # more than 3 deg away
    assert label(X, [neighbour(target(0.5, 13.0, n=1))])["f3"][22] == 1       # one point is enough


@pytest.mark.parametrize("now, then", [((0.5, 39.8), (0.5, 40.5)), ((0.5, 3.2), (0.5, 2.5)),
                                       ((21.5, 12.0), (22.8, 12.0)), ((-21.5, 12.0), (-22.8, 12.0))])
def test_f3_object_leaving_the_sector_in_the_neighbour_sweep_keeps_its_match(now, then):
    X, Y = target(*now, spread=0.02), target(*then, spread=0.02)
    assert not ml.band(frame(Y), SEC).any()                                   # the unwidened band would lose it
    p, b = label(X, [neighbour(Y)]), int(pp.bin_index(np.array([now[0]]), SEC)[0])
    assert p["f3"][b] == 1 and p["status"][b] == ml.CLEAN


def test_neighbour_pool_limits():
    def n(theta, r, h):
        t = math.radians(theta)
        return len(ml.neighbour_pool(np.array([[r * math.sin(t), CAM_H - h, r * math.cos(t)]]), np.array([h]), SEC, RULE)[0])
    assert [n(24.9, 12, 1), n(25.1, 12, 1), n(-24.9, 12, 1), n(-25.1, 12, 1)] == [1, 0, 1, 0]
    assert [n(0, 1.1, 1), n(0, 0.9, 1), n(0, 42.9, 1), n(0, 43.1, 1)] == [1, 0, 1, 0]
    assert [n(0, 12, 0.36), n(0, 12, 0.34), n(0, 12, 2.14), n(0, 12, 2.16)] == [1, 0, 1, 0]


def test_neighbour_indices_time_gap_and_ends():
    t = np.array([0.0, 0.1, 0.2, 0.72, 0.82])
    assert [ml.neighbour_indices(t, i) for i in range(5)] == [[1], [0, 2], [1], [4], [3]]
    assert ml.neighbour_indices(np.arange(3.0), 1) == []                      # 1 Hz scene
    assert ml.neighbour_indices(np.array([0.0, 0.049999, 0.200011]), 1) == [0, 2]      # DDAD 10 Hz jitter
    assert ml.neighbour_indices(np.array([0.0, 0.5, 0.539]), 1) == []


def test_points_outside_roi_or_height_band_are_ignored():
    X = target(0.5, 12.0)
    assert label(np.vstack([target(0.5, 8.0, heights=(2.1, 2.5)), X]))["r_first"][22] > 11
    f = ml.prepare(X, CAM_H - X[:, 1], np.zeros(len(X), bool), np.zeros(3), SEC)
    p = ml.bin_profile(f, SEC, RULE, SPEC, [])
    assert p["status"][22] == ml.NONE and np.isnan(p["r_obs"][22])


def test_thin_pole_with_background_stays_clean():
    """A 10 cm pole from the road to 2 m: most beams next to it pass, but it touches the ground."""
    g = np.random.default_rng(3)
    wall = np.stack([g.uniform(-1, 1.5, 300), CAM_H - g.uniform(0.0, 4.0, 300), np.full(300, 25.0)], 1)
    X = np.vstack([target(0.5, 12.0, heights=(0.0, 2.0), n=25, spread=0.05), wall])
    p = label(X, [neighbour(X)], spec=ml.LidarSpec(17.5, -25.0))
    assert p["status"][22] == ml.CLEAN and abs(p["r_first"][22] - 12.05) < 0.1


def test_f3_oncoming_car_after_ego_compensation():
    """Ego motion removed, a 14 m/s car moves 1.4 m between sweeps (match); without it, at 28 m/s closing speed and
    0.15 s, 4.2 m (no match)."""
    X = target(0.5, 20.0)
    assert label(X, [neighbour(target(0.5, 21.4))])["f3"][22] == 1
    assert label(X, [neighbour(target(0.5, 24.2))])["f3"][22] == 0


def test_front_share_counts_nearer_returns_at_the_same_pixels():
    X = np.vstack([target(0.5, 20.0, n=30), target(0.5, 8.0, heights=(1.2, 1.3), n=10)])
    f = frame(X)
    uv, far = 500 * X[:, :2] / X[:, 2:], np.arange(30)
    assert ml.front_share(f, uv, far) > 0.1 and ml.front_share(frame(X[:30]), uv[:30], far) == 0.0


def test_blind_draw_strata_scene_spread_and_exclusion():
    pool = [(f"s{g}", f"{i:03d}", b) for g in range(5) for i in range(6) for b in (3, 4)]
    got = rs.draw(pool, 13, np.random.default_rng(0))
    n = np.unique([g for g, _, _ in got], return_counts=True)[1]
    assert len(got) == 13 and len({x[:2] for x in got}) == 13 and n.max() - n.min() <= 1
    arr = {"frame": np.array(["a", "b"]), "status": np.array([[1, 2, 0, 2], [1, 2, 2, 0]]),
           "r_first": np.array([[5.0, 10.0, NAN, 9.99], [12.0, 4.0, 30.0, NAN]])}
    P = rs.strata("s", arr, 10.0, {("s", "b")})
    assert P[("near", ml.CLEAN)] == [("s", "a", 0)] and P[("near", ml.SUSPECT)] == [("s", "a", 3)]
    assert P[("far", ml.SUSPECT)] == [("s", "a", 1)] and P[("far", ml.CLEAN)] == []


def test_filter_of_the_config_matches_the_rule_defaults():
    assert ml.Rule(**load_yaml(rs.REPO / "configs/experiments/m0_v1.yaml")["filter"]) == RULE


def test_blind_review_quota_of_the_config():
    q = load_yaml(rs.REPO / "configs/experiments/m0_v1.yaml")["blind_review"]["per_kind"]
    assert sum(q["near"].values()) == 30 and sum(q["far"].values()) == 30
    assert [2 * (q["near"][r] + q["far"][r]) for r in ("kitti", "ddad", "av2")] == [36, 40, 44]


# ---------------------------------------------------------------------------- truth regions and sampling

def test_truth_obstacle_is_occluded_to_r_max_whatever_r_obs():
    a, b = (ml.truth_intervals(ml.CLEAN, 10.0, o, SEC) for o in (10.2, 60.0))
    assert a == b == {"free": (3.0, 10.0), "occupied": (10.0, 11.0), "occluded": (11.0, 40.0)}
    assert ml.truth_intervals(ml.CLEAN, 39.5, 39.5, SEC)["occluded"] == (40.0, 40.0)


def test_truth_empty_bin_stops_at_r_obs_and_unscored_bins():
    assert ml.truth_intervals(ml.NONE, float("nan"), 18.0, SEC) == {"free": (3.0, 18.0)}
    assert ml.truth_intervals(ml.NONE, float("nan"), 80.0, SEC) == {"free": (3.0, 40.0)}
    assert ml.truth_intervals(ml.NONE, float("nan"), float("nan"), SEC) is None
    assert ml.truth_intervals(ml.SUSPECT, 5.0, 40.0, SEC) is None


def test_overtop_counts_road_cells_behind_the_obstacle():
    road = np.array([[0.1, CAM_H, 20.1], [0.1, CAM_H, 20.2], [0.1, CAM_H, 30.1]])
    f, r = frame(np.vstack([target(0.5, 10.0), road])), np.full(SEC.n_bins, np.nan)
    r[22] = 10.0
    assert ml.overtop_cells(f, r, SEC) == (2, 58)


def test_pick_frames():
    assert ml.pick_frames(5, 100) == [0, 1, 2, 3, 4]
    k = ml.pick_frames(149, 100)
    assert len(k) == 100 and k[0] == 0 and k[-1] == 148 and max(np.diff(k)) == 2


# ---------------------------------------------------------------------------- paths

@pytest.mark.parametrize("kappa", [0.04, -0.04, 0.0, 0.01])
def test_path_coords_round_trip(kappa):
    s, d = 12.0, 0.7
    if kappa == 0:
        x, z = d, s
    else:
        R = 1 / kappa
        x, z = R - (R - d) * math.cos(s * kappa), (R - d) * math.sin(s * kappa)
    ss, dd = pp.path_coords(np.array([x]), np.array([z]), kappa)
    assert np.allclose([ss[0], dd[0]], [s, d])


def test_fit_curvature_recovers_arc_and_falls_back():
    k, s = 0.02, np.linspace(1, 20, 20)
    k_hat, straight = pp.fit_curvature(np.stack([(1 - np.cos(k * s)) / k, np.sin(k * s) / k], 1))
    assert not straight and abs(k_hat - k) < 1e-9
    assert pp.fit_curvature(np.array([[0.0, 0.5], [0.0, 1.0]])) == (0.0, True)
    assert pp.fit_curvature(np.zeros((0, 2))) == (0.0, True)


def test_sector_exit_is_where_the_centre_line_crosses_the_edge():
    k = 0.04
    s = pp.sector_exit_m(k, SEC)
    x, z = (1 - math.cos(k * s)) / k, math.sin(k * s) / k
    assert abs(math.degrees(math.atan2(x, z)) - 22.0) < 1e-9 and pp.sector_exit_m(0.0, SEC) == float("inf")


def test_first_on_path_width_support_and_cut():
    X = np.vstack([target(0.0, 15.0), np.array([[0.0, 1.0, 8.0], [0.0, 1.0, 8.1]]), target(17.0, 9.0)])
    f = frame(X)
    use = ml.band(f, SEC)
    assert abs(ml.first_on_path(f, use, 0.0, 0.8, SEC) - 15.0) < 0.1          # two points at 8 m are not enough
    assert math.isnan(ml.first_on_path(frame(target(17.0, 9.0)), np.ones(60, bool), 0.0, 0.8, SEC))
    k = 2 * math.sin(math.radians(17.0)) / 9.0                                # the arc through the third target
    assert abs(ml.first_on_path(f, use, k, 0.8, SEC) - 2 * math.radians(17.0) / k) < 0.6
    x, z = (1 - math.cos(0.04 * 25)) / 0.04, math.sin(0.04 * 25) / 0.04       # on the arc but beyond the sector edge
    assert math.isnan(ml.first_on_path(frame(np.tile([x, 1.0, z], (5, 1))), np.ones(5, bool), 0.04, 0.8, SEC))
