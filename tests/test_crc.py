import numpy as np

from metric_grounding.eval.crc import acceptance, crc_threshold, scene_losses


def test_scene_losses_and_threshold():
    s = [np.array([0.1, 0.2, 0.9]), np.array([0.3, 0.8])]
    f = [np.array([False, False, True]), np.array([False, True])]
    assert scene_losses(np.inf, s, f).tolist() == [1 / 3, 1 / 2]
    # n=2: needs (2*R + 1)/3 <= 0.5 -> R <= 0.25; t = 0.9 gives losses (0, 0.5) -> R = 0.25
    t = crc_threshold(s, f, alpha=0.5)
    assert t == 0.9
    assert acceptance(t, s, f)["accepted_frac"] == 4 / 5
    assert crc_threshold(s, f, alpha=0.4) == 0.8     # R <= 0.1: only zero-loss thresholds
    # alpha too small for n=2 (B/(n+1) = 1/3): accept nothing
    assert crc_threshold(s, f, alpha=0.3) == -np.inf


def test_threshold_monotone_in_alpha():
    rng = np.random.default_rng(0)
    s = [rng.random(20) for _ in range(30)]
    f = [x + rng.normal(0, 0.3, 20) > 0.8 for x in s]
    ts = [crc_threshold(s, f, a) for a in (0.05, 0.1, 0.2)]
    assert ts[0] <= ts[1] <= ts[2]
    for a, t in zip((0.05, 0.1, 0.2), ts):
        n = len(s)
        assert (n * scene_losses(t, s, f).mean() + 1) / (n + 1) <= a + 1e-12
