"""Descriptive direction check of UniDepthV2's sigma (plan ``docs/p1/p1bc_plan.md`` Section 1.2; D-A20c note).

sigma = log(confidence) is stored at quarter resolution (``sigma_q``, INTER_AREA, factor 4); a full-resolution
pixel (y, x) reads block (y // 4, x // 4), exactly as ``eval.failure_decomp.sigma_error_spearman``.

Per frame, on the paired pixels (already selected by the caller), with p = clip(pred, lo, hi), g = clip(gt, lo, hi):
- ``e_lin`` = |p * median(g) / median(p) - g| (metres): the per-image median-aligned linear error, the form of the
  repository training loss (``unidepth/ops/losses/confidence.py`` L39-49);
- ``e_log_s`` = |log clip(s* pred, lo, hi) - log g| with the frame oracle scale s* (R1 ``sigma_rho_scaled``);
- ``e_log_raw`` = |log p - log g| (the paper form; R1 ``sigma_rho_raw``).
Spearman correlations of sigma with each error and with g, the same per depth band, and per sigma segment the pixel
share and median errors. Pooled 2-D histograms (sigma x error) are accumulated for decile curves and the sigma
histogram. Nothing here changes any frozen verdict.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

SIGMA_EDGES = np.round(np.arange(-8.0, 8.0 + 1e-9, 0.01), 2)      # logconfidence is clipped to [-8, 8]
E_LOG_EDGES = np.round(np.arange(0.0, 5.0 + 1e-9, 0.01), 2)        # |log error|, last bin open-ended
E_LIN_EDGES = np.round(np.arange(0.0, 80.0 + 1e-9, 0.1), 1)        # metres, last bin open-ended


def lookup_sigma(sigma_q: np.ndarray, idx: np.ndarray, width: int, factor: int = 4) -> np.ndarray:
    """sigma of the full-resolution flat indices ``idx`` read from the quarter-resolution map."""
    yy, xx = np.divmod(np.asarray(idx, dtype=np.int64), int(width))
    qy = np.minimum(yy // factor, sigma_q.shape[0] - 1)
    qx = np.minimum(xx // factor, sigma_q.shape[1] - 1)
    return np.asarray(sigma_q, dtype=np.float64)[qy, qx]


def frame_errors(pred: np.ndarray, gt: np.ndarray, lo: float, hi: float, s_star: float) -> Dict[str, np.ndarray]:
    p = np.clip(np.asarray(pred, dtype=np.float64), lo, hi)
    g = np.clip(np.asarray(gt, dtype=np.float64), lo, hi)
    m = float(np.median(g)) / float(np.median(p))
    return {"g": g,
            "e_lin": np.abs(p * m - g),
            "e_log_s": np.abs(np.log(np.clip(s_star * np.asarray(pred, dtype=np.float64), lo, hi)) - np.log(g)),
            "e_log_raw": np.abs(np.log(p) - np.log(g)),
            "align_m": np.float64(m)}


def _spearman(a: np.ndarray, b: np.ndarray, min_px: int) -> float:
    from scipy.stats import spearmanr

    if a.size < max(3, min_px) or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def sigma_direction_frame(sigma: np.ndarray, pred: np.ndarray, gt: np.ndarray, lo: float, hi: float,
                          s_star: float, bands: Sequence[Tuple[float, float]], cuts: Tuple[float, float] = (0.0, 0.5),
                          min_px: int = 50) -> Dict[str, float]:
    """Per-frame statistics; ``sigma``, ``pred``, ``gt`` are aligned 1-D arrays of the paired pixels.

    Pixels with non-finite sigma are dropped (counted in ``n_sigma``). The full-frame correlations ``rho_log_s``
    and ``rho_log_raw`` reproduce R1's ``sigma_rho_scaled`` / ``sigma_rho_raw`` (min 3 pixels, as R1);
    band correlations need ``min_px`` pixels in the band.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    ok = np.isfinite(sigma)
    e = frame_errors(np.asarray(pred)[ok], np.asarray(gt)[ok], lo, hi, s_star)
    s = sigma[ok]
    out: Dict[str, float] = {"n_sigma": int(ok.sum()), "align_m": float(e["align_m"])}
    out["rho_lin"] = _spearman(s, e["e_lin"], 3)
    out["rho_log_s"] = _spearman(s, e["e_log_s"], 3)
    out["rho_log_raw"] = _spearman(s, e["e_log_raw"], 3)
    out["rho_depth"] = _spearman(s, e["g"], 3)
    for k, (a, b) in enumerate(bands):
        m = (e["g"] >= a) & (e["g"] < b)
        out[f"band{k}_n"] = int(m.sum())
        out[f"band{k}_rho_lin"] = _spearman(s[m], e["e_lin"][m], min_px)
        out[f"band{k}_rho_log_s"] = _spearman(s[m], e["e_log_s"][m], min_px)
    c0, c1 = cuts
    segs = {"seg_le0": s <= c0, "seg_mid": (s > c0) & (s <= c1), "seg_gt05": s > c1}
    n = max(int(s.size), 1)
    for name, m in segs.items():
        out[f"{name}_frac"] = float(m.sum()) / n
        out[f"{name}_med_e_lin"] = float(np.median(e["e_lin"][m])) if m.any() else float("nan")
        out[f"{name}_med_e_log_s"] = float(np.median(e["e_log_s"][m])) if m.any() else float("nan")
    return out


def frame_histograms(sigma: np.ndarray, pred: np.ndarray, gt: np.ndarray, lo: float, hi: float,
                     s_star: float) -> Dict[str, np.ndarray]:
    """2-D counts (sigma bin x error bin) for e_lin and e_log_s; values beyond the last edge go to the last bin."""
    sigma = np.asarray(sigma, dtype=np.float64)
    ok = np.isfinite(sigma)
    e = frame_errors(np.asarray(pred)[ok], np.asarray(gt)[ok], lo, hi, s_star)
    si = np.clip(np.searchsorted(SIGMA_EDGES, sigma[ok], side="right") - 1, 0, SIGMA_EDGES.size - 2)
    out = {}
    for key, edges in (("e_lin", E_LIN_EDGES), ("e_log_s", E_LOG_EDGES)):
        ei = np.clip(np.searchsorted(edges, e[key], side="right") - 1, 0, edges.size - 2)
        h = np.zeros((SIGMA_EDGES.size - 1, edges.size - 1), dtype=np.int64)
        np.add.at(h, (si, ei), 1)
        out[key] = h
    return out


def hist_median(counts: np.ndarray, edges: np.ndarray) -> float:
    """Median of a 1-D histogram, linearly interpolated inside the bin; NaN if empty."""
    c = np.asarray(counts, dtype=np.float64)
    tot = c.sum()
    if tot <= 0:
        return float("nan")
    cum = np.cumsum(c)
    k = int(np.searchsorted(cum, tot / 2.0))
    prev = cum[k - 1] if k > 0 else 0.0
    frac = (tot / 2.0 - prev) / c[k] if c[k] > 0 else 0.0
    return float(edges[k] + frac * (edges[k + 1] - edges[k]))


def decile_curve(h2d: np.ndarray, err_edges: np.ndarray) -> Dict[str, list]:
    """Pooled sigma deciles (snapped to the 0.01 sigma bins) and the median error in each decile."""
    marg = h2d.sum(axis=1).astype(np.float64)
    cum = np.cumsum(marg) / marg.sum()
    cuts = [int(np.searchsorted(cum, q)) for q in np.arange(0.1, 1.0, 0.1)]
    bounds = [0] + [c + 1 for c in cuts] + [marg.size]
    med, lo_e, hi_e, share = [], [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        med.append(hist_median(h2d[a:b].sum(axis=0), err_edges))
        lo_e.append(float(SIGMA_EDGES[a]))
        hi_e.append(float(SIGMA_EDGES[b]))
        share.append(float(marg[a:b].sum() / marg.sum()))
    return {"sigma_lo": lo_e, "sigma_hi": hi_e, "share": share, "median_error": med}


def sign_changes(values: Sequence[float]) -> int:
    """Number of sign changes of successive differences (ignoring exact zeros): 0 = monotone."""
    d = np.diff(np.asarray(values, dtype=np.float64))
    s = np.sign(d[np.isfinite(d) & (d != 0)])
    return int(np.sum(s[1:] != s[:-1])) if s.size > 1 else 0


def histogram_peaks(counts: np.ndarray, min_rel_height: float = 0.05, max_dip: float = 0.5) -> int:
    """Number of separated peaks of a 1-D histogram (declared rule, plan 1.2 item 6).

    A peak is a local maximum with height >= ``min_rel_height`` x the global maximum; two neighbouring peaks count
    as separate only if the minimum between them is below ``max_dip`` x the smaller of the two.
    """
    c = np.asarray(counts, dtype=np.float64)
    if c.size < 3 or c.max() <= 0:
        return int(c.max() > 0)
    cand = [i for i in range(c.size)
            if c[i] >= min_rel_height * c.max()
            and (i == 0 or c[i] > c[i - 1]) and (i == c.size - 1 or c[i] >= c[i + 1])]
    peaks = []
    for i in cand:
        if peaks and c[peaks[-1]:i + 1].min() >= max_dip * min(c[peaks[-1]], c[i]):
            if c[i] > c[peaks[-1]]:
                peaks[-1] = i
            continue
        peaks.append(i)
    return len(peaks)


def coarse(counts_1d: np.ndarray, factor: int = 5) -> np.ndarray:
    """Sum ``factor`` neighbouring fine bins (0.01 -> 0.05 for sigma)."""
    c = np.asarray(counts_1d)
    n = (c.size // factor) * factor
    return c[:n].reshape(-1, factor).sum(axis=1)


def direction_verdict(band_medians: Sequence[float], band_lo: Sequence[float], band_hi: Sequence[float],
                      need: int = 3) -> str:
    """Plan 1.2 reading rule on the band medians of rho_lin and their scene-bootstrap CI."""
    pos = sum(1 for m, a in zip(band_medians, band_lo) if np.isfinite(m) and m > 0 and a > 0)
    neg = sum(1 for m, b in zip(band_medians, band_hi) if np.isfinite(m) and m < 0 and b < 0)
    if pos >= need:
        return "uncertainty (larger sigma = larger aligned error)"
    if neg >= need:
        return "reversed (larger sigma = smaller aligned error)"
    return "undetermined"
