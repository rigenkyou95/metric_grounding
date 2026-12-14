import math

import numpy as np
import pytest

from metric_grounding.eval.crc import crc_threshold, scene_losses
from metric_grounding.eval.scene_monitor import (between_scene_share, crc_threshold_fast, crossfit_crc,
                                                 cumulative_median, first_n_split, within_scene_auroc)
from metric_grounding.eval.verifier_stats import auroc


def test_between_scene_share():
    assert between_scene_share([1, 1, 3, 3], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert between_scene_share([1, 3, 1, 3], ["a", "a", "b", "b"]) == pytest.approx(0.0)
    assert between_scene_share([0, 2, 2, 4], ["a", "a", "b", "b"]) == pytest.approx(0.5)


def test_within_scene_auroc_ignores_between_scene_ordering():
    # scene a: all scores low, scene b: all high; inside each scene the ranking is perfect
    scores = [0.1, 0.2, 0.9, 1.0]
    labels = [False, True, False, True]
    scenes = ["a", "a", "b", "b"]
    assert within_scene_auroc(scores, labels, scenes)["auroc"] == 1.0
    assert auroc(scores, labels) == 0.75


def test_within_scene_auroc_equals_pooled_for_one_scene():
    rng = np.random.default_rng(0)
    x = rng.random(50)
    y = rng.random(50) < 0.3
    out = within_scene_auroc(x, y, ["s"] * 50)
    assert out["auroc"] == pytest.approx(auroc(x, y)) and out["pairs"] == int(y.sum()) * int((~y).sum())


def test_within_scene_auroc_skips_single_class_scenes():
    out = within_scene_auroc([0.1, 0.2, 0.5, 0.4], [True, True, False, True], ["a", "a", "b", "b"])
    assert out["scenes_used"] == 1 and out["auroc"] == 0.0


def test_first_n_split():
    s, rest = first_n_split([0.3, np.nan, 0.1, 0.9, 0.2], [0, 1, 0, 1, 1], 3)
    assert s == pytest.approx(0.2) and rest.tolist() == [True, True]
    s, _ = first_n_split([np.nan, 1.0], [0, 0], 1)
    assert math.isnan(s)
    with pytest.raises(ValueError):
        first_n_split([0.1, 0.2], [0, 0], 2)


def test_cumulative_median_values_and_causality():
    x = np.array([3.0, np.nan, 1.0, 2.0, 10.0])
    assert np.allclose(cumulative_median(x), [3.0, 3.0, 2.0, 2.0, 2.5])
    assert np.isnan(cumulative_median([np.nan, 1.0])[0])
    rng = np.random.default_rng(3)
    y = rng.random(30)
    z = y.copy()
    z[20:] = rng.random(10) * 100                # change only frames > 19
    assert np.array_equal(cumulative_median(y)[:20], cumulative_median(z)[:20])


def test_crc_threshold_fast_equals_reference():
    rng = np.random.default_rng(7)
    for trial in range(40):
        n = int(rng.integers(3, 25))
        sc = [np.round(rng.random(int(rng.integers(1, 30))), 2) for _ in range(n)]   # rounding makes ties
        fl = [rng.random(x.size) < x for x in sc]
        for alpha in (0.02, 0.05, 0.1, 0.3, 0.9):
            assert crc_threshold_fast(sc, fl, alpha) == crc_threshold(sc, fl, alpha)


def test_crossfit_crc_one_fold_split_by_hand():
    rng = np.random.default_rng(1)
    sc = [rng.random(10) for _ in range(6)]
    fl = [x > 0.7 for x in sc]
    out = crossfit_crc(sc, fl, alpha=0.3, folds=2, repeats=1, seed=5)
    perm = np.random.default_rng(5).permutation(6)
    parts = np.array_split(perm, 2)
    losses, acc = [], 0
    for k in range(2):
        tr = [i for i in range(6) if i not in set(parts[k].tolist())]
        t = crc_threshold([sc[i] for i in tr], [fl[i] for i in tr], 0.3)
        ho = sorted(parts[k].tolist())
        losses += scene_losses(t, [sc[i] for i in ho], [fl[i] for i in ho]).tolist()
        acc += sum(int((sc[i] < t).sum()) for i in ho)
    assert out["loss_mean"] == pytest.approx(np.mean(losses)) and out["accepted_frac"] == pytest.approx(acc / 60)


def test_crossfit_crc_controls_risk_on_exchangeable_scenes():
    rng = np.random.default_rng(2)
    sc, fl = [], []
    for _ in range(80):
        x = rng.random(20)
        sc.append(x)
        fl.append(rng.random(20) < x)        # failure probability grows with the score
    out = crossfit_crc(sc, fl, alpha=0.1, folds=5, repeats=10, seed=0)
    assert out["loss_mean"] <= 0.1 + 0.02
    assert 0.0 < out["accepted_frac"] < 1.0
