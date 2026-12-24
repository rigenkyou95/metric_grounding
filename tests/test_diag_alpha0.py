"""Helpers of the post-hoc alpha'-0 diagnostics (scripts/diag_alpha0_*.py)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diag_alpha0_attribution as da  # noqa: E402
import diag_alpha0_ceiling as dc  # noqa: E402

NAN = float("nan")


def _toy():
    y = np.log([10.0, 10.0, 20.0, 40.0, 10.0])
    lr = np.log([12.0, 14.0, 20.0, 30.0, 1.0])
    lr[4] = np.nan                                            # missed obstacle in scene b
    return lr, y, np.array([1, 1, 1, 0, 1], bool), np.array(["a", "a", "b", "b", "b"])


def test_scene_shift_is_the_detected_obstacle_median():
    sh = dc.scene_shift(*_toy())
    assert sh[:2] == pytest.approx([(math.log(1.2) + math.log(1.4)) / 2] * 2)
    assert sh[2:] == pytest.approx([0.0] * 3)


def test_build_missed_modes():
    keep, fix, excl = (dc.build(*_toy(), missed=m)[1] for m in ("keep", "fix", "excl"))
    assert keep.s.tolist() == pytest.approx([0.0, math.log(4.0)])     # a missed frame is a claim of 40 m
    assert fix.s.tolist() == pytest.approx([0.0, 0.0])
    assert excl.s.tolist() == pytest.approx([0.0]) and excl.obstacle.size == 2
    with pytest.raises(ValueError):
        dc.build(*_toy(), missed="other")


def test_pool_lambda_is_the_smallest_valid_one():
    S = dc.build(*_toy())
    risk = lambda l: np.mean([np.mean(s.s > l) for s in S])  # noqa: E731
    for alpha in (0.0, 0.25, 0.5):
        lam = dc.pool_lambda(S, alpha)
        assert risk(lam) <= alpha
        assert lam == 0 or risk(lam - 1e-9) > alpha


def _frame(**kw):
    r = {"d_star_10": 10.0, "d_star_08": 10.0, "lambda": 0.3, "r_obj": 1.0} | {
        k: 30.0 for k in ("d_road", "d_rescaled", "d_oplane", "d_oscale", "d_oboth")}
    return r | kw


def test_cause_order():
    assert da.cause(_frame(), True) == "gt_suspect"
    assert da.cause(_frame(), False) == "fm_depth_at_obstacle"
    assert da.cause(_frame(d_star_08=NAN, d_oplane=10.0), False) == "corridor_edge"
    assert da.cause(_frame(d_oplane=10.0, d_oboth=10.0), False) == "road_plane"
    assert da.cause(_frame(d_oboth=10.0), False) == "frame_scale"
    assert da.cause(_frame(r_obj=0.1), False) == "support_or_height_rule"
    assert da.cause(_frame(r_obj=NAN), False) == "fm_depth_at_obstacle"


def test_empty_corridor_counts_as_dmax_and_suspect_scene_names():
    assert da.log_bound(NAN) == pytest.approx(math.log(40)) == da.log_bound(99.0)
    assert da.is_suspect("ddad", "ddad/000034") and not da.is_suspect("ddad", "ddad/000101")
    assert not da.is_suspect("kitti", "kitti/x")


def test_persistence_counts_stay_inside_the_scene():
    bad = np.array([0, 1, 1, 0, 0, 1], bool)
    good = np.array([1, 0, 0, 1, 1, 0], bool)
    y = np.array([3.0, 2.0, 1.0, 1.5, 1.0, 0.5])
    r = da.persistence(bad, good, y, np.array(list("aaaabb")), windows=(1, 2))
    assert (r["n"], r["runs"]) == (3, 2)
    assert r["prev_1"] == pytest.approx(2 / 3) and r["prev_2"] == pytest.approx(1.0)
    assert r["next_1"] == pytest.approx(1 / 3) and r["next_2"] == pytest.approx(2 / 3)
    assert r["next_closer_2"] == pytest.approx(1 / 3)          # y 1.5 < 2.0 but not < 1.0


def test_seconds_parses_kitti_and_ddad_stamps():
    assert da.seconds(["2011-09-26 13:02:25.594360375", "2011-09-26 13:02:26.594360375"]).tolist() == pytest.approx([0, 1])
    assert da.seconds(["2465-01-12T17:27:18.931470Z", "2465-01-12T17:27:19.031470Z"]).tolist() == pytest.approx([0, 0.1])


def test_av2_times_are_scene_relative():
    rows = [{"group": g, "frame": f} for g, f in (("a", "1000000000"), ("a", "1100000000"), ("b", "5000000000"))]
    assert da.frame_times("av2", rows).tolist() == pytest.approx([0.0, 0.1, 0.0])


def test_persistence_time_uses_seconds_not_frames():
    bad, good = np.array([1, 0, 0, 0], bool), np.array([0, 0, 0, 1], bool)
    y, scene = np.array([3.0, 3.0, 3.0, 1.0]), np.array(list("aaaa"))
    fast = da.persistence_time(bad, good, y, scene, np.arange(4) * 0.1)
    slow = da.persistence_time(bad, good, y, scene, np.arange(4) * 1.0)
    assert fast["next_1s"] == 1 and slow["next_1s"] == 0 and slow["next_2s"] == 0      # the good frame is 0.3 s / 3 s ahead
    assert slow["next_3s"] == slow["next_closer_3s"] == 1 and slow["prev_3s"] == 0
    assert fast["n_in_1hz_scenes"] == 0 and slow["n_in_1hz_scenes"] == 1
    back = da.persistence_time(bad[::-1], good[::-1], y, scene, np.arange(4) * 1.0)
    assert back["prev_2s"] == 0 and back["prev_3s"] == 1 and back["next_3s"] == 0
    with pytest.raises(ValueError):
        da.persistence_time(bad, good, y, scene, np.zeros(4))
