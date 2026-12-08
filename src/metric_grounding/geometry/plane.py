"""Road plane in the camera frame (Blueprint A, plan Section 2.1).

Conventions (CLAUDE.md Section 5): camera +Z forward, +Y down, +X right; pitch phi positive =
camera rotated downward.

The road plane is ``n^T X = H`` with ``n`` the unit normal pointing from the camera to the road
and ``H > 0`` the camera height. The **plane inverse-depth vector** is ``g = n / H``; for a
pixel with normalized ray ``r = K^-1 [u, v, 1]^T = (xbar, ybar, 1)`` the road point on that
ray has depth ``Z = 1 / (g^T r)``.

Parametrization of ``n`` by pitch phi and roll psi:

    n(phi, psi) = (sin(psi) cos(phi), cos(psi) cos(phi), sin(phi))

This is a unit vector for every (phi, psi). At psi = 0 it is ``(0, cos phi, sin phi)``, which
gives the Camera-Z anchor formula ``Z = H cos(alpha) / sin(phi + alpha)``
(``geometry/anchors.camera_z_depth``). Roll sign: **positive psi means that, on one image row,
road points to the right of the principal point (xbar > 0) are nearer** (``g_x > 0``).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def normal_from_pitch_roll(pitch_rad: float, roll_rad: float = 0.0) -> np.ndarray:
    """Unit road normal ``n(phi, psi)`` (float64, shape (3,))."""
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    return np.array([sr * cp, cr * cp, sp], dtype=np.float64)


def normal_jacobian(pitch_rad: float, roll_rad: float = 0.0) -> np.ndarray:
    """``d n / d (phi, psi)``, shape (3, 2)."""
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    return np.array([[-sr * sp, cr * cp],
                     [-cr * sp, -sr * cp],
                     [cp, 0.0]], dtype=np.float64)


def pitch_roll_from_normal(n: np.ndarray) -> Tuple[float, float]:
    """Inverse of :func:`normal_from_pitch_roll` (n is normalized first).

    ``phi = asin(n_z)`` in [-pi/2, pi/2] and ``psi = atan2(n_x, n_y)``. Requires the normal
    to point to the road side (``n_y > 0`` for |psi| < 90 deg); not checked here.
    """
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    phi = math.asin(max(-1.0, min(1.0, float(n[2]))))
    psi = math.atan2(float(n[0]), float(n[1]))
    return phi, psi


def plane_vector(pitch_rad: float, roll_rad: float, height: float) -> np.ndarray:
    """``g = n(phi, psi) / H``."""
    if not height > 0:
        raise ValueError(f"camera height must be positive, got {height}")
    return normal_from_pitch_roll(pitch_rad, roll_rad) / float(height)


def plane_params_from_vector(g: np.ndarray) -> Tuple[float, float, float]:
    """``(phi, psi, H)`` from ``g``: ``H = 1 / |g|``, ``n = g H``."""
    g = np.asarray(g, dtype=np.float64)
    norm = float(np.linalg.norm(g))
    if not norm > 0:
        raise ValueError("plane vector must be non-zero")
    phi, psi = pitch_roll_from_normal(g / norm)
    return phi, psi, 1.0 / norm


def rays_from_pixels(u: np.ndarray, v: np.ndarray, fx: float, fy: float, cx: float,
                     cy: float) -> np.ndarray:
    """Normalized rays ``(xbar, ybar, 1)`` of pixels (u = column, v = row); shape (..., 3)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    xb = (u - cx) / fx
    yb = (v - cy) / fy
    return np.stack([xb, yb, np.ones_like(xb)], axis=-1)


def inverse_depth_on_plane(g: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """``1 / Z = g^T r`` for rays of shape (..., 3). Non-positive values: ray misses the road."""
    return np.asarray(rays, dtype=np.float64) @ np.asarray(g, dtype=np.float64)


def depth_on_plane(g: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """Camera-Z depth of the road point on each ray; NaN where ``g^T r <= 0``."""
    inv = inverse_depth_on_plane(g, rays)
    out = np.full(inv.shape, np.nan)
    ok = inv > 0
    out[ok] = 1.0 / inv[ok]
    return out


def horizon_line(g: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Horizon of the plane as a homogeneous pixel line ``l`` (``l^T [u, v, 1] = 0``).

    The horizon is the set of rays with ``g^T r = 0``; with ``r = K^-1 p`` this is
    ``l = K^-T g``. The line is scaled so that ``l[1] = 1`` when possible, so at zero roll it
    reads ``v = -l[2]`` (equal to ``anchors.horizon_row``).
    """
    K_inv_T = np.array([[1.0 / fx, 0.0, 0.0],
                        [0.0, 1.0 / fy, 0.0],
                        [-cx / fx, -cy / fy, 1.0]], dtype=np.float64)
    line = K_inv_T @ np.asarray(g, dtype=np.float64)
    if abs(line[1]) > 1e-300:
        line = line / line[1]
    return line
