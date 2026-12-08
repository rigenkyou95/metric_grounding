"""Spatial road term: robust plane fit of the raw relative-depth output (plan Section 2.2).

Model on road pixels, with DA V2 raw output ``raw = a / Z + b`` (``geometry/robust_fit.py``)
and the road plane ``1 / Z = g^T r`` (``geometry/plane.py``):

    raw(p) = a g^T r(p) + b = c_x xbar + c_y ybar + c_0,
    c = a g + b e_z,   e_z = (0, 0, 1).

``fit_raw_plane`` estimates ``c`` with the Huber procedure of ``robust_fit.huber_fit``
extended to three regressors. The high-breakdown start of the 1-D version (median ratio /
Siegel repeated median) is replaced by a least-absolute-deviations start (IRLS, fixed
iteration count, deterministic); every other step is the same:
``sigma = 1.4826 MAD(r0)`` held fixed, ``delta = 1.345 sigma``, IRLS with weights
``min(1, delta / |r|)``.

Decompositions:
- ``decompose_b0`` (P3): assumes b = 0 and a known H; ``n = c / |c|``, ``a = H |c|``.
- ``solve_ab_given_n`` (P5): n known (e.g. from the flow homography) and H known;
  ``a = H (c_x n_x + c_y n_y) / (n_x^2 + n_y^2)``, ``b = c_0 - a n_z / H``.
- ``shift_bias_b0`` (P1): what ``decompose_b0`` returns when the true b is not zero.

Notation (docs/decisions.md D-A10): ``a`` and ``b`` here are the E1 names of the DA V2 scale and
shift; the Blueprint A state writes them gamma and delta.

No ground truth is used here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np

from metric_grounding.geometry.plane import (normal_from_pitch_roll, normal_jacobian,
                                             pitch_roll_from_normal, rays_from_pixels)

HUBER_C = 1.345
MAD_TO_SIGMA = 1.4826
L1_START_ITERS = 50


@dataclass(frozen=True)
class RawPlaneFit:
    c: np.ndarray            # (3,) coefficients (c_x, c_y, c_0)
    cov: np.ndarray          # (3, 3) Huber sandwich covariance, assumes independent pixels
    n: int
    sigma: float             # fixed residual scale from the L1 start
    delta: float
    iterations: int
    converged: bool
    degenerate_scale: bool
    downweighted_frac: float

    def as_dict(self, prefix: str = "") -> Dict[str, object]:
        d = asdict(self)
        c, cov = d.pop("c"), d.pop("cov")
        out = {f"{prefix}{k}": v for k, v in d.items()}
        for i, name in enumerate(("cx", "cy", "c0")):
            out[f"{prefix}{name}"] = float(c[i])
            out[f"{prefix}{name}_std"] = float(math.sqrt(max(cov[i, i], 0.0)))
        return out


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return coef


def _l1_start(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef = _wls(X, y, np.ones(len(y)))
    for _ in range(L1_START_ITERS):
        r = np.abs(y - X @ coef)
        floor = max(1e-12, 1e-6 * float(np.median(r)))
        coef = _wls(X, y, 1.0 / np.maximum(r, floor))
    return coef


def fit_raw_plane(rays: np.ndarray, raw: np.ndarray, min_points: int = 30,
                  tol: float = 1e-10, max_iter: int = 200) -> Optional[RawPlaneFit]:
    """Huber fit of ``raw = c^T r`` on road pixels; None if too few finite points.

    ``rays``: (N, 3) normalized rays; ``raw``: (N,) raw output (only finite, > 0 used).
    The covariance treats pixels as independent. DA V2 errors are spatially correlated, so
    it is a lower bound unless the pixels are subsampled at the correlation length.
    """
    X = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(raw, dtype=np.float64).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("rays and raw must have the same length")
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y) & (y > 0)
    X, y = X[ok], y[ok]
    n = int(y.size)
    if n < min_points or np.linalg.matrix_rank(X) < 3:
        return None
    coef = _l1_start(X, y)
    r0 = y - X @ coef
    sigma = float(MAD_TO_SIGMA * np.median(np.abs(r0 - np.median(r0))))
    degenerate = not sigma > 0
    delta = HUBER_C * sigma
    w = np.ones(n)
    it, converged = 0, False
    for it in range(1, max_iter + 1):
        if not degenerate:
            r = np.abs(y - X @ coef)
            w = np.minimum(1.0, delta / np.maximum(r, 1e-300))
        new = _wls(X, y, w)
        change = float(np.max(np.abs(new - coef)) / max(float(np.max(np.abs(new))), 1e-12))
        coef = new
        if degenerate or change < tol:
            converged = True
            break
    r = y - X @ coef
    p = 3
    if degenerate:
        psi = r
        m = 1.0
    else:
        psi = np.clip(r, -delta, delta)
        m = float(np.mean(np.abs(r) <= delta))
    s2 = float(np.sum(psi ** 2)) / max(n - p, 1)
    cov = (s2 / max(m, 1e-12) ** 2) * np.linalg.inv(X.T @ X)
    down = 0.0 if degenerate else float(np.mean(np.abs(r) > delta))
    return RawPlaneFit(c=coef, cov=cov, n=n, sigma=sigma, delta=delta, iterations=it,
                       converged=converged, degenerate_scale=degenerate,
                       downweighted_frac=down)


def road_samples(raw: np.ndarray, road_mask: np.ndarray, fx: float, fy: float, cx: float,
                 cy: float, stride: int = 1, min_row: Optional[int] = None):
    """Rays and raw values of road-mask pixels on a ``stride`` grid (rows/cols % stride == 0).

    ``min_row``: optional first image row (inclusive), e.g. to exclude pixels near the horizon.
    Returns ``(rays (N, 3), raw (N,), uv (N, 2) as (col, row))``.
    """
    raw = np.asarray(raw)
    mask = np.asarray(road_mask) > 0
    if raw.shape != mask.shape:
        raise ValueError(f"shape mismatch: raw {raw.shape}, mask {mask.shape}")
    sel = np.zeros_like(mask)
    sel[::stride, ::stride] = True
    sel &= mask
    if min_row is not None:
        sel[:int(min_row)] = False
    v, u = np.nonzero(sel)
    rays = rays_from_pixels(u, v, fx, fy, cx, cy)
    return rays, raw[v, u].astype(np.float64), np.stack([u, v], axis=1)


def decompose_b0(c: np.ndarray, height: float,
                 cov_c: Optional[np.ndarray] = None) -> Dict[str, object]:
    """P3: ``(a, phi, psi)`` from ``c`` assuming b = 0 and known H.

    ``valid`` is False when ``c_y <= 0`` (the plane would not lie below the camera, or a <= 0).
    With ``cov_c`` the first-order covariance of ``(a, phi, psi)`` is returned as ``cov``.
    """
    c = np.asarray(c, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    phi, psi = pitch_roll_from_normal(c)
    out: Dict[str, object] = {"a": height * norm, "pitch_rad": phi, "roll_rad": psi,
                              "normal": c / norm, "valid": bool(c[1] > 0)}
    J = decompose_b0_jacobian(c, height)
    out["jacobian"] = J
    if cov_c is not None:
        out["cov"] = J @ np.asarray(cov_c, dtype=np.float64) @ J.T
    return out


def decompose_b0_jacobian(c: np.ndarray, height: float) -> np.ndarray:
    """``d (a, phi, psi) / d c``, shape (3, 3)."""
    c = np.asarray(c, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    e_z = np.array([0.0, 0.0, 1.0])
    da = height * c / norm
    sin_phi = c[2] / norm
    cos_phi = math.sqrt(max(1.0 - sin_phi ** 2, 1e-300))
    dphi = (e_z / norm - c[2] * c / norm ** 3) / cos_phi
    rxy = c[0] ** 2 + c[1] ** 2
    dpsi = np.array([c[1], -c[0], 0.0]) / rxy
    return np.vstack([da, dphi, dpsi])


def solve_ab_given_n(c: np.ndarray, normal: np.ndarray, height: float,
                     cov_c: Optional[np.ndarray] = None) -> Dict[str, object]:
    """P5: ``(a, b)`` from ``c`` with a known unit normal and known H.

    Returns ``a``, ``b``, ``J_c = d(a, b)/dc`` (2x3), ``J_n = d(a, b)/dn`` (2x3, n treated as a
    free 3-vector) and, with ``cov_c``, the covariance contribution of ``c`` as ``cov``.
    """
    c = np.asarray(c, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    s = n[0] ** 2 + n[1] ** 2
    if not s > 0:
        raise ValueError("normal has no in-image component (n_x = n_y = 0)")
    q = c[0] * n[0] + c[1] * n[1]
    a = height * q / s
    b = c[2] - a * n[2] / height
    da_dc = height * np.array([n[0], n[1], 0.0]) / s
    db_dc = np.array([0.0, 0.0, 1.0]) - (n[2] / height) * da_dc
    da_dn = height * (np.array([c[0], c[1], 0.0]) * s
                      - q * np.array([2 * n[0], 2 * n[1], 0.0])) / s ** 2
    db_dn = -(n[2] / height) * da_dn - (a / height) * np.array([0.0, 0.0, 1.0])
    out: Dict[str, object] = {"a": float(a), "b": float(b),
                              "J_c": np.vstack([da_dc, db_dc]),
                              "J_n": np.vstack([da_dn, db_dn])}
    if cov_c is not None:
        out["cov"] = out["J_c"] @ np.asarray(cov_c, dtype=np.float64) @ out["J_c"].T
    return out


def solve_ab_given_pitch_roll(c: np.ndarray, pitch_rad: float, roll_rad: float,
                              height: float, cov_c: Optional[np.ndarray] = None,
                              cov_pr: Optional[np.ndarray] = None) -> Dict[str, object]:
    """P5 with the normal given as (phi, psi); ``cov_pr`` (2x2) adds the normal's uncertainty."""
    n = normal_from_pitch_roll(pitch_rad, roll_rad)
    out = solve_ab_given_n(c, n, height, cov_c=cov_c)
    J_pr = out["J_n"] @ normal_jacobian(pitch_rad, roll_rad)
    out["J_pr"] = J_pr
    cov = np.zeros((2, 2))
    if cov_c is not None:
        cov = cov + out["cov"]
    if cov_pr is not None:
        cov = cov + J_pr @ np.asarray(cov_pr, dtype=np.float64) @ J_pr.T
    if cov_c is not None or cov_pr is not None:
        out["cov"] = cov
    return out


def raw_plane_coefficients(a: float, b: float, pitch_rad: float, roll_rad: float,
                           height: float) -> np.ndarray:
    """Forward model ``c = a n(phi, psi) / H + b e_z``."""
    return (a / height) * normal_from_pitch_roll(pitch_rad, roll_rad) + np.array([0, 0, b])


def shift_bias_b0(a: float, b: float, pitch_rad: float, roll_rad: float,
                  height: float) -> Dict[str, float]:
    """P1: the ``decompose_b0`` output for true ``(a, b, phi, psi, H)`` with b != 0.

    ``exact_*`` come from decomposing the forward model; ``first_order_dsin_pitch`` is
    ``eps cos^2(phi)`` with ``eps = H b / a`` (written eta in the docs, D-A10), to first order
    in eps at zero roll; the plan writes it as ``Delta(sin phi) ~ H b / a`` for small phi.
    """
    c = raw_plane_coefficients(a, b, pitch_rad, roll_rad, height)
    dec = decompose_b0(c, height)
    eps = height * b / a
    return {"exact_pitch_rad": float(dec["pitch_rad"]),
            "exact_roll_rad": float(dec["roll_rad"]),
            "exact_a": float(dec["a"]),
            "exact_dsin_pitch": math.sin(dec["pitch_rad"]) - math.sin(pitch_rad),
            "first_order_dsin_pitch": eps * math.cos(pitch_rad) ** 2,
            "eps": eps}
