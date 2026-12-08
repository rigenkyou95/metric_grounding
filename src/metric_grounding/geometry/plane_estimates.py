"""Single-frame road-plane estimators of E-A1 (Blueprint A plan Section 3; T5).

- **M2** (depth-plane, P3): robust plane fit of the raw DA V2 output on road pixels,
  ``raw = c^T r`` (``geometry/depth_plane_fit.fit_raw_plane``), decomposed with b = 0 and a
  known camera height: ``n = c / |c|``, ``a = H |c|`` (``decompose_b0``). Depth ``a * D_rel``.
- **M2-band**: M2 on the road pixels of the rows whose road depth under the nominal camera
  (height H, pitch 0) lies in a given range.
- **M2-McC** (decision D-A9): in the style of McCraith, Neumann & Vedaldi (arXiv 2009.07714).
  Road pixels are back-projected with the relative depth ``D_rel = 1 / clip(raw)``,
  ``X = D_rel * r``; a plane ``n^T X = c`` is fitted by least median of squares (LMedS) of the
  orthogonal residuals, refined by one Rousseeuw reweighting step; scale ``s = H / c``.
  Depth ``s * D_rel``. Scale-only.

Conventions (``geometry/plane.py``): camera +X right, +Y down, +Z forward; the road normal
points from the camera to the road (``n_y > 0``); ``n = (sin psi cos phi, cos psi cos phi,
sin phi)``. Pixel rays use the intrinsics of the image the masks and raw output belong to.

Notation (D-A10): ``a``, ``b`` are the E1 names of the DA V2 scale gamma and shift delta.
No ground truth is used in this module.
"""

from __future__ import annotations

import math
import zlib
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from metric_grounding.geometry.alignment import rel_from_raw
from metric_grounding.geometry.depth_plane_fit import (decompose_b0, fit_raw_plane,
                                                       road_samples)
from metric_grounding.geometry.plane import pitch_roll_from_normal

MAD_TO_SIGMA = 1.4826
ROUSSEEUW_CUTOFF = 2.5


def nominal_band_rows(fy: float, cy: float, height: float, z_min: float, z_max: float,
                      n_rows: int) -> np.ndarray:
    """Boolean (n_rows,) selector of rows whose nominal road depth is in [z_min, z_max].

    Nominal camera: height ``height``, pitch 0, roll 0, so ``Z = height * fy / (v - cy)``
    for ``v > cy``; the band is ``cy + height fy / z_max <= v <= cy + height fy / z_min``.
    """
    v = np.arange(n_rows, dtype=np.float64)
    lo = cy + height * fy / z_max
    hi = cy + height * fy / z_min
    return (v >= lo) & (v <= hi)


def estimate_m2(raw: np.ndarray, road_mask: np.ndarray, intr: Mapping[str, float],
                height: float, min_road_pixels: int, stride: int = 1,
                row_select: Optional[np.ndarray] = None) -> Dict[str, object]:
    """M2 (or M2-band with ``row_select``) for one frame.

    Returns a flat dict: ``valid`` (int), ``reason``, ``n_pixels``, the fit coefficients and
    their standard deviations, ``a``, ``pitch_rad``, ``roll_rad`` (with first-order standard
    deviations from the fit covariance, which treats pixels as independent).
    """
    mask = np.asarray(road_mask) > 0
    if row_select is not None:
        mask = mask & np.asarray(row_select, dtype=bool)[:, None]
    rays, vals, _ = road_samples(raw, mask, intr["fx"], intr["fy"], intr["cx"], intr["cy"],
                                 stride=stride)
    out: Dict[str, object] = {"n_pixels": int(len(vals)), "valid": 0}
    if len(vals) < min_road_pixels:
        out["reason"] = "too_few_road_pixels"
        return out
    fit = fit_raw_plane(rays, vals)
    if fit is None:
        out["reason"] = "fit_failed"
        return out
    out.update(fit.as_dict(prefix="fit_"))
    dec = decompose_b0(fit.c, height, cov_c=fit.cov)
    out["a"] = float(dec["a"])
    out["pitch_rad"] = float(dec["pitch_rad"])
    out["roll_rad"] = float(dec["roll_rad"])
    sd = np.sqrt(np.maximum(np.diag(dec["cov"]), 0.0))
    out["a_std"], out["pitch_std_rad"], out["roll_std_rad"] = (float(s) for s in sd)
    if not dec["valid"]:
        out["reason"] = "plane_not_below_camera"
        return out
    out["valid"] = 1
    out["reason"] = "ok"
    return out


def frame_seed(seed: int, frame_id: str) -> np.random.Generator:
    """Per-frame generator ``default_rng([seed, crc32(frame_id)])``."""
    return np.random.default_rng([int(seed), zlib.crc32(frame_id.encode("utf-8"))])


def _orient(n: np.ndarray, c: float):
    """Orient a plane ``n^T X = c`` so that ``n_y > 0``; returns ``(n, c)``."""
    if n[1] < 0 or (n[1] == 0 and c < 0):
        return -n, -c
    return n, c


def _pca_plane(X: np.ndarray):
    """Orthogonal least-squares plane through points X (N, 3): ``(n, c)`` with |n| = 1."""
    m = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - m, full_matrices=False)
    n = vt[-1]
    return n, float(n @ m)


def lmeds_plane(X: np.ndarray, rng: np.random.Generator, samples: int,
                chunk: int = 50) -> Dict[str, object]:
    """LMedS plane through points X (N, 3) with the McCraith-style rules of E-A1.

    For ``samples`` random 3-point subsets (drawn without replacement inside a subset), the
    plane through the three points is a hypothesis; it is admissible if the points are not
    collinear and, after orienting ``n_y > 0``, its distance ``c > 0``. The admissible
    hypothesis with the smallest median squared orthogonal residual wins (ties: the earlier
    one). Refinement: ``sigma = 1.4826 (1 + 5 / (N - 3)) sqrt(med)``, then one orthogonal
    least-squares (PCA) fit on the points with ``|r| <= 2.5 sigma`` (same orientation rule).

    Returns ``n``, ``c``, ``lmeds_med_sq``, ``sigma``, ``inliers``, ``admissible`` (number of
    admissible hypotheses), ``valid`` and ``reason``.
    """
    X = np.asarray(X, dtype=np.float64)
    N = X.shape[0]
    out: Dict[str, object] = {"valid": 0, "admissible": 0}
    if N < 4:
        out["reason"] = "too_few_points"
        return out
    idx = np.stack([rng.choice(N, size=3, replace=False) for _ in range(samples)])
    p0, p1, p2 = X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    length = np.linalg.norm(nrm, axis=1)
    scale = np.maximum(np.linalg.norm(p1 - p0, axis=1) * np.linalg.norm(p2 - p0, axis=1),
                       1e-300)
    ok = length > 1e-12 * scale
    nrm = np.where(ok[:, None], nrm / np.where(length > 0, length, 1.0)[:, None], 0.0)
    cs = np.einsum("ij,ij->i", nrm, p0)
    flip = (nrm[:, 1] < 0) | ((nrm[:, 1] == 0) & (cs < 0))
    nrm[flip] *= -1.0
    cs[flip] *= -1.0
    ok &= cs > 0
    out["admissible"] = int(ok.sum())
    if not ok.any():
        out["reason"] = "no_admissible_hypothesis"
        return out
    best_med, best_i = np.inf, -1
    cand = np.nonzero(ok)[0]
    for s in range(0, len(cand), chunk):
        ii = cand[s:s + chunk]
        r = X @ nrm[ii].T - cs[ii][None, :]
        med = np.median(r * r, axis=0)
        j = int(np.argmin(med))
        if med[j] < best_med:
            best_med, best_i = float(med[j]), int(ii[j])
    n0, c0 = nrm[best_i], float(cs[best_i])
    sigma = MAD_TO_SIGMA * (1.0 + 5.0 / (N - 3)) * math.sqrt(best_med)
    r = X @ n0 - c0
    inl = np.abs(r) <= ROUSSEEUW_CUTOFF * sigma
    out.update({"lmeds_med_sq": best_med, "sigma": float(sigma), "inliers": int(inl.sum()),
                "lmeds_n": n0, "lmeds_c": c0})
    if inl.sum() < 3:
        out["reason"] = "too_few_inliers"
        return out
    n, c = _orient(*_pca_plane(X[inl]))
    if not c > 0:
        out["reason"] = "refined_plane_not_below_camera"
        return out
    out.update({"n": n, "c": float(c), "valid": 1, "reason": "ok"})
    return out


def estimate_m2_mcc(raw: np.ndarray, road_mask: np.ndarray, intr: Mapping[str, float],
                    height: float, min_road_pixels: int, raw_clip_min: float,
                    samples: int, seed: int, frame_id: str,
                    stride: int = 1) -> Dict[str, object]:
    """M2-McC for one frame: LMedS plane in relative-depth space, ``s = H / c``."""
    rays, vals, _ = road_samples(raw, road_mask, intr["fx"], intr["fy"], intr["cx"],
                                 intr["cy"], stride=stride)
    out: Dict[str, object] = {"n_pixels": int(len(vals)), "valid": 0}
    ok = np.isfinite(vals) & (vals > 0)
    rays, vals = rays[ok], vals[ok]
    if len(vals) < min_road_pixels:
        out["reason"] = "too_few_road_pixels"
        return out
    d_rel = rel_from_raw(vals, raw_clip_min=raw_clip_min).astype(np.float64)  # as M0
    X = rays * d_rel[:, None]
    res = lmeds_plane(X, frame_seed(seed, frame_id), samples)
    out.update({k: res[k] for k in ("admissible", "reason") if k in res})
    for k in ("lmeds_med_sq", "sigma", "inliers", "lmeds_c"):
        if k in res:
            out[k] = res[k]
    if not res["valid"]:
        return out
    n, c = res["n"], res["c"]
    phi, psi = pitch_roll_from_normal(n)
    out.update({"valid": 1, "nx": float(n[0]), "ny": float(n[1]), "nz": float(n[2]),
                "c": float(c), "s": float(height / c), "pitch_rad": float(phi),
                "roll_rad": float(psi)})
    return out


def flatten(prefix: str, d: Mapping[str, object], skip: Sequence[str] = ()) -> Dict[str, object]:
    """Prefix the keys of ``d`` (numpy scalars converted to Python numbers)."""
    out = {}
    for k, v in d.items():
        if k in skip:
            continue
        if isinstance(v, np.generic):
            v = v.item()
        out[f"{prefix}{k}"] = v
    return out
