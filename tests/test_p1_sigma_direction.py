"""Tests for the P1 sigma direction check (eval/sigma_direction.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metric_grounding.eval import sigma_direction as sd  # noqa: E402
from metric_grounding.eval.failure_decomp import sigma_error_spearman  # noqa: E402

BANDS = [(1, 10), (10, 20), (20, 40), (40, 80)]


def _frame(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    g = rng.uniform(2, 70, n)
    pred = g * np.exp(rng.normal(0.05, 0.1, n))
    return g, pred


def test_errors_hand_values():
    g = np.array([2.0, 4.0, 8.0])
    p = np.array([1.0, 4.0, 16.0])
    e = sd.frame_errors(p, g, 1.0, 80.0, 2.0)
    # median(g) / median(p) = 4 / 4 = 1
    assert e["align_m"] == 1.0
    assert np.allclose(e["e_lin"], [1.0, 0.0, 8.0])
    assert np.allclose(e["e_log_raw"], np.abs(np.log(p) - np.log(g)))
    assert np.allclose(e["e_log_s"], np.abs(np.log(np.clip(2 * p, 1, 80)) - np.log(g)))


def test_lookup_matches_quarter_blocks():
    sq = np.arange(12, dtype=np.float32).reshape(3, 4)
    width = 16
    idx = np.array([0, 3, 4, 15, 4 * width + 5, 11 * width + 15])
    s = sd.lookup_sigma(sq, idx, width)
    assert s.tolist() == [0, 0, 1, 3, 5, 11]


def test_reproduces_r1_correlations():
    """T0 logic: the full-frame correlations equal R1's sigma_error_spearman on the same pixels."""
    g, p = _frame(1)
    h, w = 64, 100
    idx = np.random.default_rng(2).choice(h * w, g.size, replace=False)
    sq = np.random.default_rng(3).normal(0, 1, (16, 25)).astype(np.float32)
    s_star = float(np.median(np.clip(g, 1, 80) / np.clip(p, 1, 80)))
    r1 = sigma_error_spearman(sq, idx, w, p, g, 1.0, 80.0, s_star)
    mine = sd.sigma_direction_frame(sd.lookup_sigma(sq, idx, w), p, g, 1.0, 80.0, s_star, BANDS)
    assert mine["rho_log_s"] == r1["sigma_rho_scaled"]
    assert mine["rho_log_raw"] == r1["sigma_rho_raw"]
    assert mine["n_sigma"] == r1["sigma_n"]


def test_sign_of_correlations():
    g, p = _frame(4)
    e = sd.frame_errors(p, g, 1.0, 80.0, 1.0)
    up = sd.sigma_direction_frame(e["e_lin"] + 1e-9 * np.arange(g.size), p, g, 1, 80, 1.0, BANDS)
    assert up["rho_lin"] == pytest.approx(1.0)
    down = sd.sigma_direction_frame(-g, p, g, 1, 80, 1.0, BANDS)
    assert down["rho_depth"] == pytest.approx(-1.0)


def test_bands_and_segments():
    g = np.array([5.0] * 60 + [15.0] * 10)
    p = g * 1.1
    s = np.r_[np.linspace(-1, 1, 60), np.full(10, 0.3)]
    out = sd.sigma_direction_frame(s, p, g, 1, 80, 1.0, BANDS, min_px=50)
    assert out["band0_n"] == 60 and out["band1_n"] == 10
    assert np.isnan(out["band1_rho_lin"])            # fewer than 50 pixels
    assert out["seg_le0_frac"] + out["seg_mid_frac"] + out["seg_gt05_frac"] == pytest.approx(1.0)
    assert out["seg_le0_frac"] == pytest.approx(30 / 70)
    assert out["seg_gt05_frac"] == pytest.approx(np.sum(s > 0.5) / 70)


def test_nonfinite_sigma_dropped():
    g, p = _frame(5, 200)
    s = np.random.default_rng(6).normal(size=200)
    s[:50] = np.nan
    out = sd.sigma_direction_frame(s, p, g, 1, 80, 1.0, BANDS)
    assert out["n_sigma"] == 150


def test_histograms_and_medians():
    g, p = _frame(7, 3000)
    s = np.random.default_rng(8).normal(0.2, 0.5, 3000)
    h = sd.frame_histograms(s, p, g, 1, 80, 1.0)
    assert h["e_lin"].sum() == 3000 and h["e_log_s"].sum() == 3000
    assert h["e_lin"].shape == (sd.SIGMA_EDGES.size - 1, sd.E_LIN_EDGES.size - 1)
    e = sd.frame_errors(p, g, 1, 80, 1.0)
    med = sd.hist_median(h["e_log_s"].sum(axis=0), sd.E_LOG_EDGES)
    assert abs(med - np.median(e["e_log_s"])) <= 0.01
    dc = sd.decile_curve(h["e_log_s"], sd.E_LOG_EDGES)
    assert len(dc["median_error"]) == 10
    assert sum(dc["share"]) == pytest.approx(1.0)
    assert all(abs(x - 0.1) < 0.02 for x in dc["share"])


def test_sign_changes_and_peaks():
    assert sd.sign_changes([1, 2, 3, 4]) == 0
    assert sd.sign_changes([4, 3, 2, 1]) == 0
    assert sd.sign_changes([1, 3, 2, 4]) == 2
    one = np.exp(-0.5 * ((np.arange(100) - 50) / 8.0) ** 2) * 1000
    assert sd.histogram_peaks(one) == 1
    two = one + np.exp(-0.5 * ((np.arange(100) - 85) / 4.0) ** 2) * 600
    assert sd.histogram_peaks(two) == 2
    shoulder = one + np.exp(-0.5 * ((np.arange(100) - 58) / 8.0) ** 2) * 600
    assert sd.histogram_peaks(shoulder) == 1
    assert sd.coarse(np.arange(10), 5).tolist() == [10, 35]


def test_verdict_rule():
    assert sd.direction_verdict([0.1, 0.2, 0.1, 0.0], [0.05, 0.1, 0.02, -0.1], [0.2, 0.3, 0.2, 0.1]).startswith("unc")
    assert sd.direction_verdict([-0.1, -0.2, -0.1, 0.1], [-0.2, -0.3, -0.2, 0.0], [-0.01, -0.1, -0.05, 0.2]).startswith("rev")
    # positive medians but a CI containing 0 in one band -> only 2 qualifying bands
    assert sd.direction_verdict([0.1, 0.2, 0.1, 0.0], [0.05, 0.1, -0.02, -0.1], [0.2, 0.3, 0.2, 0.1]) == "undetermined"
