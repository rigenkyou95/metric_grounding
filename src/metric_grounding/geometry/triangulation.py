"""Two-view triangulation with known motion (plan Section 2.3, P7).

Motion convention as in ``geometry/homography.py``: ``X_t = R X_{t-1} + T``. Points are
normalized image coordinates (``K^-1`` applied). With metric ``T`` (for example
``T = t * H`` from the flow homography and a known camera height) the depths are metric.

For each correspondence the depths ``(Z0, Z1)`` minimize ``|Z1 r1 - (Z0 R r0 + T)|^2``
(midpoint-type linear least squares, closed form 2x2).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _rays(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] == 3:
        return x
    return np.concatenate([x, np.ones(x.shape[:-1] + (1,))], axis=-1)


def triangulate(x0: np.ndarray, x1: np.ndarray, R: np.ndarray,
                T: np.ndarray) -> Dict[str, np.ndarray]:
    """Depths of correspondences in both frames.

    Returns ``z0`` (camera-Z depth in frame t-1), ``z1`` (in frame t), ``X0`` (N, 3) points
    in frame t-1 (``z0 * r0``), ``residual`` (gap between the two rays at the solution) and
    ``valid`` (both depths positive and finite, i.e. cheirality).
    """
    r0 = _rays(x0)
    r1 = _rays(x1)
    a = r0 @ np.asarray(R, dtype=np.float64).T                 # R r0, (N, 3)
    b = -r1
    T = np.asarray(T, dtype=np.float64)
    # per-point least squares [R r0, -r1] [z0, z1]^T = -T via batched pseudo-inverse (SVD;
    # better conditioned than the 2x2 normal equations for small parallax)
    A = np.stack([a, b], axis=2)                                # (N, 3, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.einsum("nij,j->ni", np.linalg.pinv(A), -T)
    z0, z1 = z[:, 0], z[:, 1]
    gap = z0[:, None] * a + z1[:, None] * b + T[None, :]
    valid = np.isfinite(z0) & np.isfinite(z1) & (z0 > 0) & (z1 > 0)
    return {"z0": z0, "z1": z1, "X0": z0[:, None] * r0,
            "residual": np.linalg.norm(gap, axis=1), "valid": valid}


def parallax_angle(x0: np.ndarray, x1: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Angle (rad) between the rotated ray ``R r0`` and ``r1``; small near the focus of
    expansion and for distant points (weak triangulation)."""
    a = _rays(x0) @ np.asarray(R, dtype=np.float64).T
    b = _rays(x1)
    cosang = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.arccos(np.clip(cosang, -1.0, 1.0))


def project(X: np.ndarray) -> np.ndarray:
    """Normalized image coordinates of camera-frame points (N, 3) -> (N, 2)."""
    X = np.asarray(X, dtype=np.float64)
    return X[:, :2] / X[:, 2:3]
