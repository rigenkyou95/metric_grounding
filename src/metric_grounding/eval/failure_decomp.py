"""R1 failure decomposition (evaluation side; ``docs/r1/r1_ddad_plan.md`` step A).

Per frame, on already-paired pixels (GT in range, finite positive prediction in every variant):
an oracle ladder of GT-fitted corrections, each followed by clipping to the evaluation range
``[lo, hi]`` and by AbsRel / delta1 against the clipped GT:

- ``scale``: s* = median(gt / pred) on clipped values (the E3 evaluation's ``s_star``);
- ``affine``: depth-space affine ``a * pred + b`` minimising ``sum(((a p + b - g) / g)^2)``
  (relative error; closed form, weights 1 / g^2);
- ``affine_inv``: inverse-depth affine ``1 / (a / p + b)`` minimising
  ``sum(((a / p + b) g - 1)^2)`` (relative error in inverse depth); a non-positive fitted inverse
  depth maps to the upper bound before clipping (sensitivity row);
- ``band_scale``: one median scale per GT depth band; a band with fewer than ``min_band_px``
  pixels uses the frame s*.

As in the E3 evaluation, every correction is fitted on the clipped prediction and applied to the
raw prediction before clipping.

Failure types for one label (frame level): a failing frame is ``scale`` if the scale oracle fixes
it, else ``affine`` if the depth-space affine oracle fixes it, else ``structure``.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

Band = Tuple[float, float]
TYPE_CODES = {"none": 0, "scale": 1, "affine": 2, "structure": 3}


def _metrics(pred_fixed: np.ndarray, g: np.ndarray, lo: float, hi: float) -> Tuple[float, float]:
    p = np.clip(pred_fixed, lo, hi)
    return float(np.mean(np.abs(p - g) / g)), float(np.mean(np.maximum(p / g, g / p) < 1.25))


def affine_fit_relative(p: np.ndarray, g: np.ndarray) -> Tuple[float, float]:
    """``(a, b)`` minimising ``sum(((a p + b - g) / g)^2)``."""
    p = np.asarray(p, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    w = 1.0 / (g * g)
    A = np.array([[np.sum(w * p * p), np.sum(w * p)], [np.sum(w * p), np.sum(w)]])
    rhs = np.array([np.sum(w * p * g), np.sum(w * g)])
    a, b = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return float(a), float(b)


def affine_fit_inverse(p: np.ndarray, g: np.ndarray) -> Tuple[float, float]:
    """``(a, b)`` minimising ``sum(((a / p + b) g - 1)^2)``."""
    p = np.asarray(p, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    x, w = 1.0 / p, g * g                      # residual (a x + b - 1/g) * g
    A = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
    rhs = np.array([np.sum(w * x / g), np.sum(w / g)])
    a, b = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return float(a), float(b)


def band_index(g: np.ndarray, bands: Sequence[Band]) -> np.ndarray:
    """Band number of every pixel (``lo_k < g <= hi_k``, first band also includes its lower edge); -1 outside."""
    out = np.full(g.shape, -1, dtype=np.int64)
    for k, (b0, b1) in enumerate(bands):
        sel = ((g > b0) if k else (g >= b0)) & (g <= b1) & (out < 0)
        out[sel] = k
    return out


def frame_ladder(pred: np.ndarray, gt: np.ndarray, lo: float, hi: float, bands: Sequence[Band],
                 min_band_px: int) -> Dict[str, float]:
    """Oracle ladder and per-band statistics of one frame (``pred``, ``gt`` = paired raw values)."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    p, g = np.clip(pred, lo, hi), np.clip(gt, lo, hi)
    out: Dict[str, float] = {}
    out["abs_rel_raw"], out["delta1_raw"] = _metrics(pred, g, lo, hi)
    s = float(np.median(g / p))
    out["s_star"] = s
    out["abs_rel_scale"], out["delta1_scale"] = _metrics(s * pred, g, lo, hi)
    a, b = affine_fit_relative(p, g)
    out["affine_a"], out["affine_b"] = a, b
    out["abs_rel_affine"], out["delta1_affine"] = _metrics(a * pred + b, g, lo, hi)
    ai, bi = affine_fit_inverse(p, g)
    inv = ai / pred + bi
    d_inv = np.where(inv > 0, 1.0 / np.where(inv > 0, inv, 1.0), hi)
    out["affine_inv_a"], out["affine_inv_b"] = ai, bi
    out["abs_rel_affine_inv"], out["delta1_affine_inv"] = _metrics(d_inv, g, lo, hi)
    k = band_index(g, bands)
    scaled = s * pred
    for j in range(len(bands)):
        sel = k == j
        n = int(sel.sum())
        out[f"band{j}_n"] = n
        if n:
            lr = np.log(p[sel]) - np.log(g[sel])
            out[f"band{j}_log_bias"] = float(np.median(lr))
            out[f"band{j}_abs_rel"] = float(np.mean(np.abs(p[sel] - g[sel]) / g[sel]))
        else:
            out[f"band{j}_log_bias"] = out[f"band{j}_abs_rel"] = float("nan")
        if n >= min_band_px:
            scaled[sel] = float(np.median(g[sel] / p[sel])) * pred[sel]
    out["abs_rel_band_scale"], out["delta1_band_scale"] = _metrics(scaled, g, lo, hi)
    return out


def failure_types(fail_raw, fail_scale, fail_affine) -> np.ndarray:
    """Type code per frame (``TYPE_CODES``) from the label applied to raw / scale / affine metrics."""
    fr = np.asarray(fail_raw, dtype=bool)
    fs = np.asarray(fail_scale, dtype=bool)
    fa = np.asarray(fail_affine, dtype=bool)
    out = np.zeros(fr.shape, dtype=np.int64)
    out[fr & ~fs] = TYPE_CODES["scale"]
    out[fr & fs & ~fa] = TYPE_CODES["affine"]
    out[fr & fs & fa] = TYPE_CODES["structure"]
    return out


def dimed_summary(delta1_raw, delta1_scale, fail_below: float = 0.5, intact_at: float = 0.9) -> Dict[str, float]:
    """DIMED (arXiv 2611.20518) pooled numbers: failures = delta1 < 0.5; among them the share with
    scale-aligned delta1 >= 0.9 (structure intact) and >= 0.5 (fixed by the scale)."""
    d = np.asarray(delta1_raw, dtype=np.float64)
    ds = np.asarray(delta1_scale, dtype=np.float64)
    f = d < fail_below
    n = int(f.sum())
    return {"failures": n, "frames": int(d.size),
            "intact_share": float((ds[f] >= intact_at).mean()) if n else float("nan"),
            "fixed_share": float((ds[f] >= fail_below).mean()) if n else float("nan")}


def sigma_error_spearman(sigma_q: np.ndarray, idx: np.ndarray, width: int, pred: np.ndarray, gt: np.ndarray,
                         lo: float, hi: float, s_star: float, factor: int = 4) -> Dict[str, float]:
    """R1 option O1 (E3 plan C2 development check): per-pixel Spearman correlation of UniDepthV2's sigma with
    the pixel error, on the paired pixels of one frame.

    ``sigma_q`` is the quarter-resolution map of ``verify.signals.quarter_map`` (INTER_AREA, factor 4); a
    full-resolution pixel (y, x) reads block (y // 4, x // 4). ``idx`` = flat full-resolution indices of the
    paired pixels, ``pred`` / ``gt`` = their raw values. Errors: ``|log p - log g|`` (raw) and
    ``|log clip(s* pred) - log g|`` (after the frame oracle scale), both on clipped values.
    """
    from scipy.stats import spearmanr

    yy, xx = np.divmod(np.asarray(idx, dtype=np.int64), int(width))
    qy = np.minimum(yy // factor, sigma_q.shape[0] - 1)
    qx = np.minimum(xx // factor, sigma_q.shape[1] - 1)
    sig = np.asarray(sigma_q, dtype=np.float64)[qy, qx]
    pred = np.asarray(pred, dtype=np.float64)
    g = np.clip(np.asarray(gt, dtype=np.float64), lo, hi)
    e_raw = np.abs(np.log(np.clip(pred, lo, hi)) - np.log(g))
    e_s = np.abs(np.log(np.clip(s_star * pred, lo, hi)) - np.log(g))
    ok = np.isfinite(sig)
    if ok.sum() < 3 or np.ptp(sig[ok]) == 0:
        return {"sigma_rho_raw": float("nan"), "sigma_rho_scaled": float("nan"), "sigma_n": int(ok.sum())}
    return {"sigma_rho_raw": float(spearmanr(sig[ok], e_raw[ok])[0]),
            "sigma_rho_scaled": float(spearmanr(sig[ok], e_s[ok])[0]), "sigma_n": int(ok.sum())}
