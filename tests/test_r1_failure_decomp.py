import numpy as np
import pytest

from metric_grounding.eval.failure_decomp import (TYPE_CODES, affine_fit_inverse, affine_fit_relative, band_index,
                                                  dimed_summary, failure_types, frame_ladder)

BANDS = [(1.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0)]


def _gt(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return np.exp(rng.uniform(np.log(1.5), np.log(79.0), n))


def test_affine_fit_relative_recovers_exact_affine():
    g = _gt()
    p = (g - 3.0) / 0.7                         # g = 0.7 p + 3
    a, b = affine_fit_relative(p, g)
    assert a == pytest.approx(0.7, abs=1e-10) and b == pytest.approx(3.0, abs=1e-8)


def test_affine_fit_relative_matches_weighted_lstsq():
    rng = np.random.default_rng(1)
    g = _gt(500, 2)
    p = g * np.exp(rng.normal(0, 0.2, g.size)) + rng.normal(0, 1, g.size)
    p = np.abs(p) + 0.5
    a, b = affine_fit_relative(p, g)
    X = np.column_stack([p / g, 1.0 / g])       # residual (a p + b - g) / g = X @ [a, b] - 1
    ref = np.linalg.lstsq(X, np.ones(g.size), rcond=None)[0]
    assert a == pytest.approx(ref[0], rel=1e-9) and b == pytest.approx(ref[1], rel=1e-9, abs=1e-9)


def test_affine_fit_inverse_recovers_exact_inverse_affine():
    g = _gt()
    p = 2.0 / (1.0 / g - 0.004)                 # 1/g = 0.5 / p + 0.004
    p = p[p > 0]
    g = 1.0 / (0.5 / p + 0.004)
    a, b = affine_fit_inverse(p, g)
    assert a == pytest.approx(0.5, rel=1e-9) and b == pytest.approx(0.004, abs=1e-12)


def test_band_index_edges():
    g = np.array([1.0, 10.0, 10.0001, 20.0, 40.0, 79.9, 80.0, 90.0])
    assert band_index(g, BANDS).tolist() == [0, 0, 1, 1, 2, 3, 3, -1]


def test_ladder_pure_scale_error_is_fixed_by_scale():
    g = _gt()
    out = frame_ladder(0.8 * g, g, 1.0, 80.0, BANDS, 20)
    assert out["s_star"] == pytest.approx(1.25)
    assert out["abs_rel_raw"] == pytest.approx(0.2, abs=1e-3)   # clipping at 1 m changes a few pixels
    for k in ("scale", "affine", "affine_inv", "band_scale"):
        assert out[f"abs_rel_{k}"] < 1e-9 and out[f"delta1_{k}"] == 1.0


def test_ladder_affine_error_needs_affine_oracle():
    g = _gt()
    pred = 0.68 * g + 5.0                       # the MoGe-2 + fov shape found on DDAD dev
    out = frame_ladder(pred, g, 1.0, 80.0, BANDS, 20)
    assert out["abs_rel_scale"] > 0.1
    assert out["abs_rel_affine"] < 1e-9
    assert out["affine_a"] == pytest.approx(0.68 ** -1, rel=1e-9)
    assert out["abs_rel_band_scale"] < out["abs_rel_scale"]


def test_ladder_matches_e3_eval_scale_oracle():
    rng = np.random.default_rng(3)
    g = _gt(3000, 4)
    pred = g * np.exp(rng.normal(-0.1, 0.15, g.size))
    out = frame_ladder(pred, g, 1.0, 80.0, BANDS, 20)
    p, gc = np.clip(pred, 1, 80), np.clip(g, 1, 80)
    s = np.median(gc / p)
    assert out["s_star"] == s
    assert out["abs_rel_scale"] == float(np.mean(np.abs(np.clip(s * pred, 1, 80) - gc) / gc))
    assert out["abs_rel_raw"] == float(np.mean(np.abs(p - gc) / gc))


def test_band_with_few_pixels_falls_back_to_frame_scale():
    g = np.concatenate([np.full(5, 5.0), np.linspace(21, 39, 200)])
    pred = np.concatenate([np.full(5, 10.0), 0.5 * np.linspace(21, 39, 200)])
    out = frame_ladder(pred, g, 1.0, 80.0, BANDS, 20)
    assert out["band0_n"] == 5 and out["band1_n"] == 0 and np.isnan(out["band1_log_bias"])
    # band 0 keeps s* = 2 (5 px < 20): 10 m -> 20 m, AbsRel 3 on those pixels
    assert out["abs_rel_band_scale"] == pytest.approx(5 * 3.0 / 205)


def test_failure_types():
    codes = failure_types([True, True, True, False], [False, True, True, False], [False, False, True, False])
    assert codes.tolist() == [TYPE_CODES["scale"], TYPE_CODES["affine"], TYPE_CODES["structure"], TYPE_CODES["none"]]


def test_dimed_summary():
    out = dimed_summary([0.2, 0.4, 0.6, 0.1], [0.95, 0.6, 0.99, 0.3])
    assert out["failures"] == 3
    assert out["intact_share"] == pytest.approx(1 / 3) and out["fixed_share"] == pytest.approx(2 / 3)


def test_sigma_error_spearman_block_mapping():
    from metric_grounding.eval.failure_decomp import sigma_error_spearman
    rng = np.random.default_rng(5)
    h, w = 64, 96
    gt_full = np.exp(rng.uniform(0.5, 4.0, (h, w)))
    err_q = rng.random((h // 4, w // 4))                 # one log error per 4x4 block
    err_full = np.kron(err_q, np.ones((4, 4)))
    pred_full = gt_full * np.exp(err_full)                # error = +err (no clipping at these depths)
    idx = np.sort(rng.choice(h * w, 2000, replace=False))
    out = sigma_error_spearman(err_q.astype(np.float16), idx, w, pred_full.reshape(-1)[idx],
                               gt_full.reshape(-1)[idx], 0.5, 1e6, 1.0)
    assert out["sigma_rho_raw"] > 0.99 and out["sigma_n"] == 2000
    # a sigma that is constant inside the frame gives NaN, not an error
    flat = sigma_error_spearman(np.ones_like(err_q), idx, w, pred_full.reshape(-1)[idx],
                                gt_full.reshape(-1)[idx], 0.5, 1e6, 1.0)
    assert np.isnan(flat["sigma_rho_raw"])
