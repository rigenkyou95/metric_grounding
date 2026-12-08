import numpy as np
import pytest

from metric_grounding.geometry.robust_fit import HUBER_C, depth_from_fit, huber_fit


def _anchors(a=40.0, b=0.0, n=60, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    z = np.linspace(8.0, 40.0, n)
    x = 1.0 / z
    y = a * x + b + noise * rng.standard_normal(n)
    return x, y


def test_exact_scale_only():
    x, y = _anchors(a=40.0)
    f = huber_fit(x, y, affine=False)
    assert f.a == pytest.approx(40.0, rel=1e-12) and f.b == 0.0
    assert f.degenerate_scale and f.converged  # zero residuals -> OLS fallback


def test_exact_affine():
    x, y = _anchors(a=40.0, b=0.3)
    f = huber_fit(x, y, affine=True)
    assert f.a == pytest.approx(40.0, rel=1e-9)
    assert f.b == pytest.approx(0.3, abs=1e-9)


def test_affine_robust_to_outliers():
    x, y = _anchors(a=40.0, b=0.3, noise=0.01, n=100)
    y = y.copy()
    y[:10] += 3.0  # gross outliers
    f = huber_fit(x, y, affine=True)
    assert f.converged and not f.degenerate_scale
    assert f.a == pytest.approx(40.0, rel=0.02)
    assert f.b == pytest.approx(0.3, abs=0.02)
    assert f.delta == pytest.approx(HUBER_C * f.sigma)
    assert f.downweighted_frac >= 0.1


def test_threshold_fixed_from_initial_fit():
    # sigma comes from the initial residuals only; a known Gaussian noise level is recovered
    x, y = _anchors(a=40.0, b=0.0, noise=0.05, n=4000, seed=1)
    f = huber_fit(x, y, affine=False)
    assert f.sigma == pytest.approx(0.05, rel=0.1)


def test_scale_only_matches_median_ratio_start():
    x, y = _anchors(a=35.0, noise=0.0)
    y = y * np.linspace(0.99, 1.01, y.size)
    f = huber_fit(x, y, affine=False)
    assert f.a == pytest.approx(35.0, rel=0.01)


def test_too_few_points_and_nonfinite():
    x, y = _anchors(n=7)
    assert huber_fit(x, y, affine=True) is None
    x, y = _anchors(n=9)
    y = y.copy()
    y[0] = np.nan
    y[1] = np.inf
    assert huber_fit(x, y, affine=False) is None  # 7 finite points left
    assert huber_fit(x, y, affine=False, min_points=7).n == 7


def test_depth_from_fit():
    raw = np.array([[2.0, 0.5], [0.3, np.nan]])
    z = depth_from_fit(raw, a=40.0, b=0.5)
    assert z[0, 0] == pytest.approx(40.0 / 1.5)
    assert np.isnan(z[0, 1]) and np.isnan(z[1, 0]) and np.isnan(z[1, 1])
    assert depth_from_fit(np.array([4.0]), 40.0, 0.0)[0] == 10.0


def test_ols_exact_and_outlier_sensitivity():
    from metric_grounding.geometry.robust_fit import ols_fit
    x, y = _anchors(a=40.0, b=0.3)
    f = ols_fit(x, y, affine=True)
    assert f.a == pytest.approx(40.0, rel=1e-9) and f.b == pytest.approx(0.3, abs=1e-9)
    g = ols_fit(x, y - 0.3, affine=False)
    assert g.a == pytest.approx(40.0, rel=1e-12) and g.b == 0.0
    y2 = y.copy()
    y2[:10] += 3.0
    assert abs(ols_fit(x, y2, affine=True).b - 0.3) > 0.1  # OLS is pulled by outliers
    assert ols_fit(x[:7], y[:7], affine=True) is None


def test_anchor_cv_error():
    from metric_grounding.geometry.robust_fit import anchor_cv_error
    x, y = _anchors(a=40.0, b=0.3, n=50)
    assert anchor_cv_error(x, y, affine=True, method="ols") == pytest.approx(0.0, abs=1e-9)
    assert anchor_cv_error(x, y, affine=True, method="huber") == pytest.approx(0.0, abs=1e-9)
    assert anchor_cv_error(x, y, affine=False, method="ols") > 0.01  # wrong model form
    assert anchor_cv_error(x[:9], y[:9], affine=True, method="ols") is None
