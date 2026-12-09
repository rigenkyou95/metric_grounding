"""Road-plane homography between two frames (plan Section 2.3, P4 and P6).

Conventions: frame t-1 -> frame t motion ``X_t = R X_{t-1} + T``; road plane of frame t-1
``n^T X = H`` with unit normal n (``geometry/plane.py``). For road points

    X_t = (R + T g^T) X_{t-1},   g = n / H,
    G = R + t n^T,               t = T / H   (translation in units of the camera height).

``G`` acts on normalized rays ``r = (xbar, ybar, 1)``. From road correspondences alone it gives
R, n and t (P4), never |T| in metres (P2). Degenerate cases (P6): |t| -> 0 or pure rotation
(n unobservable).

Pipeline (``estimate_plane_motion``): normalized DLT (optionally inside a seeded RANSAC) ->
SVD decomposition (Ma, Soatto, Kosecka & Sastry, "An Invitation to 3-D Vision", Alg. 5.2)
-> disambiguation by positive depth (``n^T r > 0`` on the correspondences) and "road below
the camera" (largest ``n_y``) -> Gauss-Newton refinement of (R, t, phi, psi) on the transfer
error in frame t with Huber weights and an analytic Jacobian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from metric_grounding.geometry.plane import (normal_from_pitch_roll, normal_jacobian,
                                             pitch_roll_from_normal)

HUBER_C = 1.345
MAD_TO_SIGMA = 1.4826


# --------------------------------------------------------------------------- SO(3) helpers
def skew(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def skew_batch(w: np.ndarray) -> np.ndarray:
    """``skew`` of every row of ``w`` (N, 3) -> (N, 3, 3); element-wise equal to ``skew``."""
    w = np.asarray(w, dtype=np.float64)
    S = np.zeros((w.shape[0], 3, 3))
    S[:, 0, 1], S[:, 0, 2] = -w[:, 2], w[:, 1]
    S[:, 1, 0], S[:, 1, 2] = w[:, 2], -w[:, 0]
    S[:, 2, 0], S[:, 2, 1] = -w[:, 1], w[:, 0]
    return S


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues formula."""
    w = np.asarray(w, dtype=np.float64)
    th = float(np.linalg.norm(w))
    K = skew(w)
    if th < 1e-12:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * K @ K


def so3_log(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    cos_th = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(cos_th)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-8:
        return 0.5 * v
    if abs(math.pi - th) < 1e-6:
        raise ValueError("rotation angle close to pi; not expected between video frames")
    return th / (2 * math.sin(th)) * v


# --------------------------------------------------------------------------- forward model
def plane_homography(R: np.ndarray, t: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """``G = R + t n^T`` (t = T / H)."""
    return np.asarray(R, dtype=np.float64) + np.outer(t, normal)


def to_homogeneous(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] == 3:
        return x
    return np.concatenate([x, np.ones(x.shape[:-1] + (1,))], axis=-1)


def apply_homography(G: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Map normalized points (N, 2) or rays (N, 3) of frame t-1 to normalized points (N, 2)."""
    p = to_homogeneous(x0) @ np.asarray(G, dtype=np.float64).T
    return p[:, :2] / p[:, 2:3]


# --------------------------------------------------------------------------- DLT
def _conditioning(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=0)
    d = float(np.mean(np.linalg.norm(x - m, axis=1)))
    s = math.sqrt(2.0) / max(d, 1e-12)
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1.0]])


def estimate_homography_dlt(x0: np.ndarray, x1: np.ndarray,
                            weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Conditioned (weighted) DLT; ``x0``, ``x1``: (N, 2) normalized points, N >= 4.

    The result is scaled so that its second singular value is 1 and ``(G x0) . x1 > 0`` for
    most points (positive depth ratio), as the decomposition requires.
    """
    x0 = np.asarray(x0, dtype=np.float64)[:, :2]
    x1 = np.asarray(x1, dtype=np.float64)[:, :2]
    if x0.shape != x1.shape or x0.shape[0] < 4:
        raise ValueError("need >= 4 correspondences of equal shape")
    T0, T1 = _conditioning(x0), _conditioning(x1)
    p0 = to_homogeneous(x0) @ T0.T
    p1 = to_homogeneous(x1) @ T1.T
    n = x0.shape[0]
    A = np.zeros((2 * n, 9))
    A[0::2, 0:3] = p0
    A[0::2, 6:9] = -p1[:, 0:1] * p0
    A[1::2, 3:6] = p0
    A[1::2, 6:9] = -p1[:, 1:2] * p0
    if weights is not None:
        sw = np.sqrt(np.repeat(np.asarray(weights, dtype=np.float64), 2))
        A = A * sw[:, None]
    if A.shape[0] < 9:  # minimal sample: pad so that the last right-singular vector is the null vector
        A = np.vstack([A, np.zeros((9 - A.shape[0], 9))])
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Gc = Vt[-1].reshape(3, 3)
    G = np.linalg.inv(T1) @ Gc @ T0
    return normalize_homography(G, x0, x1)


def normalize_homography(G: np.ndarray, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """Scale ``G`` to unit second singular value with positive depth ratio on the points."""
    G = np.asarray(G, dtype=np.float64)
    G = G / np.linalg.svd(G, compute_uv=False)[1]
    lam = np.sum((to_homogeneous(x0) @ G.T) * to_homogeneous(x1), axis=1)
    if np.median(lam) < 0:
        G = -G
    return G


def transfer_error(G: np.ndarray, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """Euclidean transfer error ``|x1 - pi(G x0)|`` in normalized units, shape (N,)."""
    return np.linalg.norm(np.asarray(x1, dtype=np.float64)[:, :2] - apply_homography(G, x0),
                          axis=1)


def estimate_homography_ransac(x0: np.ndarray, x1: np.ndarray, threshold: float,
                               n_iter: int = 500, seed: int = 0,
                               min_inlier_frac: float = 0.0) -> Dict[str, object]:
    """Seeded 4-point RANSAC + DLT on all inliers. ``threshold`` in normalized units."""
    x0 = np.asarray(x0, dtype=np.float64)[:, :2]
    x1 = np.asarray(x1, dtype=np.float64)[:, :2]
    n = x0.shape[0]
    rng = np.random.default_rng(seed)
    best = None
    best_count = -1
    for _ in range(n_iter):
        idx = rng.choice(n, size=4, replace=False)
        try:
            G = estimate_homography_dlt(x0[idx], x1[idx])
        except (np.linalg.LinAlgError, ValueError):
            continue
        with np.errstate(all="ignore"):
            inl = transfer_error(G, x0, x1) < threshold
        cnt = int(np.sum(inl))
        if cnt > best_count:
            best_count, best = cnt, inl
    if best is None or best_count < max(4, int(min_inlier_frac * n)):
        return {"G": None, "inliers": np.zeros(n, dtype=bool)}
    G = estimate_homography_dlt(x0[best], x1[best])
    inl = transfer_error(G, x0, x1) < threshold
    if inl.sum() >= 4:
        G = estimate_homography_dlt(x0[inl], x1[inl])
    return {"G": G, "inliers": inl}


# --------------------------------------------------------------------------- decomposition
@dataclass
class PlaneMotion:
    R: np.ndarray
    t: np.ndarray            # T / H
    normal: np.ndarray
    pitch_rad: float
    roll_rad: float
    flags: List[str] = field(default_factory=list)
    extra: Dict[str, object] = field(default_factory=dict)


def decompose_homography(G: np.ndarray, degenerate_tol: float = 1e-9) -> List[PlaneMotion]:
    """All (up to 4) solutions ``(R, t, n)`` with ``G = R + t n^T``.

    ``G`` must already be normalized (second singular value 1, positive depth sign), e.g. by
    :func:`normalize_homography`. Returns an empty list if ``sigma1^2 - sigma3^2 <
    degenerate_tol`` (pure rotation or t -> 0: the normal is not observable, P6).
    """
    G = np.asarray(G, dtype=np.float64)
    evals, V = np.linalg.eigh(G.T @ G)
    order = np.argsort(evals)[::-1]
    evals, V = evals[order], V[:, order]
    if np.linalg.det(V) < 0:
        V = -V
    s1, s3 = float(evals[0]), float(evals[2])
    if s1 - s3 < degenerate_tol:
        return []
    v1, v2, v3 = V[:, 0], V[:, 1], V[:, 2]
    k = math.sqrt(s1 - s3)
    a1 = math.sqrt(max(1.0 - s3, 0.0))
    a3 = math.sqrt(max(s1 - 1.0, 0.0))
    sols = []
    for u in ((a1 * v1 + a3 * v3) / k, (a1 * v1 - a3 * v3) / k):
        U = np.column_stack([v2, u, np.cross(v2, u)])
        Gv2, Gu = G @ v2, G @ u
        W = np.column_stack([Gv2, Gu, np.cross(Gv2, Gu)])
        R = W @ U.T
        N = np.cross(v2, u)
        t = (G - R) @ N
        for sgn in (1.0, -1.0):
            Ns, ts = sgn * N, sgn * t
            phi, psi = pitch_roll_from_normal(Ns) if Ns[1] != 0 or Ns[0] != 0 else (0.0, 0.0)
            sols.append(PlaneMotion(R=R, t=ts, normal=Ns, pitch_rad=phi, roll_rad=psi))
    return sols


def select_solution(sols: List[PlaneMotion], x0: np.ndarray,
                    min_positive_frac: float = 0.9) -> Optional[PlaneMotion]:
    """Positive depth (``n^T r > 0`` on >= ``min_positive_frac`` of the points), then largest
    ``n_y`` (road below the camera). The runner-up ``n_y`` is stored in ``extra``.
    """
    rays = to_homogeneous(np.asarray(x0, dtype=np.float64)[:, :2])
    ok = [s for s in sols if np.mean(rays @ s.normal > 0) >= min_positive_frac
          and s.normal[1] > 0]
    if not ok:
        return None
    ok.sort(key=lambda s: -s.normal[1])
    best = ok[0]
    best.extra["n_candidates"] = len(ok)
    best.extra["runner_up_ny"] = float(ok[1].normal[1]) if len(ok) > 1 else None
    return best


# --------------------------------------------------------------------------- refinement
def transfer_residuals(R0: np.ndarray, theta: np.ndarray, x0: np.ndarray,
                       x1: np.ndarray) -> np.ndarray:
    """Residuals ``x1 - pi(G(theta) x0)`` flattened (2N,).

    ``theta = (w (3), t (3), phi, psi)`` with ``R = exp([w]x) R0`` (left perturbation).
    """
    R = so3_exp(theta[:3]) @ R0
    n = normal_from_pitch_roll(theta[6], theta[7])
    p = to_homogeneous(x0) @ (R + np.outer(theta[3:6], n)).T
    return (np.asarray(x1, dtype=np.float64)[:, :2] - p[:, :2] / p[:, 2:3]).reshape(-1)


def transfer_jacobian(R0: np.ndarray, theta: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Analytic ``d residuals / d theta`` (2N, 8), exact for ``theta[:3] = 0``.

    For ``w != 0`` the rotation block uses the left-perturbation Jacobian at the current
    rotation, which is what Gauss-Newton with re-linearization needs.
    """
    R = so3_exp(theta[:3]) @ R0
    t = np.asarray(theta[3:6], dtype=np.float64)
    n = normal_from_pitch_roll(theta[6], theta[7])
    dn = normal_jacobian(theta[6], theta[7])                      # (3, 2)
    r = to_homogeneous(x0)                                        # (N, 3)
    Rr = r @ R.T                                                  # (N, 3)
    p = Rr + np.outer(r @ n, t)                                   # (N, 3)
    N = r.shape[0]
    dp = np.zeros((N, 3, 8))
    # d(R r)/dw = -[R r]x  (left perturbation)
    dp[:, :, 0:3] = -skew_batch(Rr)
    dp[:, :, 3:6] = (r @ n)[:, None, None] * np.eye(3)[None]
    dp[:, :, 6:8] = t[None, :, None] * (r @ dn)[:, None, :]
    pz = p[:, 2]
    dpi = np.zeros((N, 2, 3))
    dpi[:, 0, 0] = 1 / pz
    dpi[:, 1, 1] = 1 / pz
    dpi[:, 0, 2] = -p[:, 0] / pz ** 2
    dpi[:, 1, 2] = -p[:, 1] / pz ** 2
    J = -np.einsum("nij,njk->nik", dpi, dp)
    return J.reshape(2 * N, 8)


def refine_plane_motion(x0: np.ndarray, x1: np.ndarray, init: PlaneMotion,
                        max_iter: int = 50, tol: float = 1e-12,
                        noise_sigma: Optional[float] = None) -> PlaneMotion:
    """Huber-weighted Gauss-Newton on (w, t, phi, psi); returns a new :class:`PlaneMotion`.

    The residual scale is ``1.4826 MAD`` of the initial residual components unless
    ``noise_sigma`` (normalized units) is given. ``extra["cov"]`` is the (8, 8) covariance
    ``sigma^2 (J^T W J)^-1`` of (w, t, phi, psi), treating correspondences as independent.
    """
    x0 = np.asarray(x0, dtype=np.float64)[:, :2]
    x1 = np.asarray(x1, dtype=np.float64)[:, :2]
    R0 = np.asarray(init.R, dtype=np.float64)
    theta = np.concatenate([np.zeros(3), init.t, [init.pitch_rad, init.roll_rad]])
    res = transfer_residuals(R0, theta, x0, x1)
    sigma = float(noise_sigma) if noise_sigma is not None else \
        float(MAD_TO_SIGMA * np.median(np.abs(res - np.median(res))))
    delta = HUBER_C * sigma if sigma > 0 else np.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        res = transfer_residuals(R0, theta, x0, x1)
        J = transfer_jacobian(R0, theta, x0)
        w = np.minimum(1.0, delta / np.maximum(np.abs(res), 1e-300))
        JtW = J.T * w
        step = np.linalg.solve(JtW @ J, -JtW @ res)
        theta = theta + step
        R0 = so3_exp(theta[:3]) @ R0
        theta[:3] = 0.0
        if float(np.max(np.abs(step))) < tol:
            converged = True
            break
    res = transfer_residuals(R0, theta, x0, x1)
    J = transfer_jacobian(R0, theta, x0)
    w = np.minimum(1.0, delta / np.maximum(np.abs(res), 1e-300))
    info = (J.T * w) @ J
    s = sigma if sigma > 0 else float(np.sqrt(np.mean(res ** 2)))
    cov = s ** 2 * np.linalg.inv(info)
    n = normal_from_pitch_roll(theta[6], theta[7])
    out = PlaneMotion(R=R0, t=theta[3:6].copy(), normal=n, pitch_rad=float(theta[6]),
                      roll_rad=float(theta[7]), flags=list(init.flags),
                      extra=dict(init.extra))
    out.extra.update({"cov": cov, "sigma": s, "iterations": it, "converged": converged,
                      "rms": float(np.sqrt(np.mean(res ** 2)))})
    return out


def estimate_plane_motion(x0: np.ndarray, x1: np.ndarray, *,
                          ransac_threshold: Optional[float] = None,
                          ransac_iters: int = 500, seed: int = 0,
                          min_translation: float = 0.02,
                          noise_sigma: Optional[float] = None) -> Optional[PlaneMotion]:
    """Full flow-plane estimate (P4) from road correspondences in normalized coordinates.

    Flags: ``small_translation`` if ``|t| < min_translation`` (in units of H; the normal is
    then weakly observable, P6). Returns None if the homography is degenerate or no solution
    passes the disambiguation.
    """
    x0 = np.asarray(x0, dtype=np.float64)[:, :2]
    x1 = np.asarray(x1, dtype=np.float64)[:, :2]
    inliers = np.ones(x0.shape[0], dtype=bool)
    if ransac_threshold is not None:
        rs = estimate_homography_ransac(x0, x1, ransac_threshold, ransac_iters, seed)
        if rs["G"] is None:
            return None
        G, inliers = rs["G"], rs["inliers"]
    else:
        G = estimate_homography_dlt(x0, x1)
    sols = decompose_homography(G)
    if not sols:
        return None
    best = select_solution(sols, x0[inliers])
    if best is None:
        return None
    best.extra["inlier_frac"] = float(inliers.mean())
    out = refine_plane_motion(x0[inliers], x1[inliers], best, noise_sigma=noise_sigma)
    if float(np.linalg.norm(out.t)) < min_translation:
        out.flags.append("small_translation")
    return out
