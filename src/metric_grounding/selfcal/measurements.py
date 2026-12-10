"""Measurement models of the M5 filter (T9; config ``t9_selfcal_dev.yaml``, section ``m5``).

Every model works on the (possibly augmented) state vector

    x = (l, phi, psi)              without temporal coupling,
    x = (l, phi, psi, l_prev)      with temporal coupling (stochastic clone of l_{t-1}),

and returns ``z`` (measured), ``h(x)``, the analytic Jacobian ``J = dh/dx`` (tests compare it
with finite differences) and the noise covariance ``R``.

- :class:`RoadMeasurement` (P3): ``z = c`` (raw-plane coefficients of the road fit),
  ``h(x) = exp(l) n(phi, psi) / H``.
- :class:`FlowMeasurement` (P4): ``z = (phi_M4, psi_M4)``, ``h(x) = (phi, psi)``.
- :class:`TemporalMeasurement` (P8): ``z`` = median per-point estimate of ``l_t - l_{t-1}``
  evaluated at the filter's estimate ``lbar`` of ``l_{t-1}``;
  ``h(x) = l - l_prev + k (lbar - l_prev)`` with ``k = dz/dl_prev`` at ``lbar``.

No ground truth is used here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from metric_grounding.geometry.depth_plane_fit import decompose_b0, decompose_b0_jacobian
from metric_grounding.geometry.plane import normal_from_pitch_roll, normal_jacobian

IDX_L, IDX_PHI, IDX_PSI, IDX_LPREV = 0, 1, 2, 3


def road_h(x: np.ndarray, height: float) -> np.ndarray:
    """``exp(l) n(phi, psi) / H``."""
    return math.exp(float(x[IDX_L])) / height * normal_from_pitch_roll(float(x[IDX_PHI]),
                                                                       float(x[IDX_PSI]))


def road_jacobian(x: np.ndarray, height: float, dim: int) -> np.ndarray:
    """``d road_h / dx``, shape (3, dim)."""
    J = np.zeros((3, dim))
    g = math.exp(float(x[IDX_L])) / height
    J[:, IDX_L] = road_h(x, height)
    J[:, IDX_PHI:IDX_PSI + 1] = g * normal_jacobian(float(x[IDX_PHI]), float(x[IDX_PSI]))
    return J


def state_from_road(c: np.ndarray, height: float) -> np.ndarray:
    """``(l, phi, psi)`` of a road fit by ``decompose_b0`` (P3); ``l = log(H |c|)``."""
    dec = decompose_b0(np.asarray(c, dtype=np.float64), height)
    return np.array([math.log(dec["a"]), dec["pitch_rad"], dec["roll_rad"]])


def state_from_road_jacobian(c: np.ndarray, height: float) -> np.ndarray:
    """``d (l, phi, psi) / dc`` (3x3): ``decompose_b0_jacobian`` with ``dl = da / a``."""
    c = np.asarray(c, dtype=np.float64)
    J = decompose_b0_jacobian(c, height).copy()
    J[0] /= height * float(np.linalg.norm(c))
    return J


class Measurement:
    """Base class: ``z``, ``R``, ``h(x)``, ``jacobian(x)``, block dimension ``d``, ``name``."""
    name = "measurement"
    z: np.ndarray
    R: np.ndarray

    @property
    def d(self) -> int:
        return int(self.z.size)

    def h(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def jacobian(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass
class RoadNoise:
    s_l: float
    s_phi: float
    s_psi: float


class RoadMeasurement(Measurement):
    """Road raw-plane coefficients ``c`` with ``R = G diag(s^2) G^T + cov_c``.

    ``G = dh/dx`` at the decomposition of ``c`` itself (fixed for the frame), so the model error
    ``diag(s_l^2, s_phi^2, s_psi^2)`` is expressed in the state space.
    """
    name = "road"

    def __init__(self, c: np.ndarray, cov_c: np.ndarray, height: float, noise: RoadNoise,
                 dim: int):
        self.z = np.asarray(c, dtype=np.float64).reshape(3)
        self.cov_c = np.asarray(cov_c, dtype=np.float64).reshape(3, 3)
        self.height = float(height)
        self.dim = int(dim)
        x_c = state_from_road(self.z, self.height)
        G = road_jacobian(x_c, self.height, 3)
        self.R = G @ np.diag([noise.s_l ** 2, noise.s_phi ** 2, noise.s_psi ** 2]) @ G.T \
            + self.cov_c
        self.R = 0.5 * (self.R + self.R.T)
        self.x_c = x_c

    def h(self, x):
        return road_h(x, self.height)

    def jacobian(self, x):
        return road_jacobian(x, self.height, self.dim)


class FlowMeasurement(Measurement):
    """Flow-plane pitch and roll of frame t (one gap); radians."""

    def __init__(self, pitch_rad: float, roll_rad: float, std_pitch_rad: float,
                 std_roll_rad: float, s_phi: float, s_psi: float, kappa: float, dim: int,
                 gap: int = 1):
        self.name = f"flow_g{gap}"
        self.z = np.array([pitch_rad, roll_rad], dtype=np.float64)
        self.R = np.diag([s_phi ** 2 + (kappa * std_pitch_rad) ** 2,
                          s_psi ** 2 + (kappa * std_roll_rad) ** 2])
        self.dim = int(dim)

    def h(self, x):
        return np.array([x[IDX_PHI], x[IDX_PSI]], dtype=np.float64)

    def jacobian(self, x):
        J = np.zeros((2, self.dim))
        J[0, IDX_PHI] = 1.0
        J[1, IDX_PSI] = 1.0
        return J


@dataclass(frozen=True)
class DeltaTable:
    """Median (and MAD) of the per-point ``l_t - l_{t-1}`` estimates over a grid of ``l_prev``."""
    log_gamma: np.ndarray   # (G,) increasing
    median: np.ndarray      # (G,)
    mad: np.ndarray         # (G,)
    n_points: int

    def at(self, lbar: float):
        """``(z, slope)`` at ``lbar`` (linear interpolation; clamped outside the grid)."""
        g = self.log_gamma
        lb = min(max(float(lbar), float(g[0])), float(g[-1]))
        i = int(np.clip(np.searchsorted(g, lb) - 1, 0, len(g) - 2))
        w = (lb - g[i]) / (g[i + 1] - g[i])
        z = float((1 - w) * self.median[i] + w * self.median[i + 1])
        slope = float((self.median[i + 1] - self.median[i]) / (g[i + 1] - g[i]))
        return z, slope


class TemporalMeasurement(Measurement):
    """P8 scale coupling between frames t-1 and t (needs the augmented state, dim 4)."""
    name = "temporal"

    def __init__(self, table: DeltaTable, lbar: float, s_delta: float, dim: int):
        if dim < 4:
            raise ValueError("temporal coupling needs the augmented state (dim 4)")
        self.lbar = float(lbar)
        z, self.slope = table.at(self.lbar)
        self.z = np.array([z])
        self.R = np.array([[s_delta ** 2]])
        self.dim = int(dim)

    def h(self, x):
        return np.array([x[IDX_L] - x[IDX_LPREV] + self.slope * (self.lbar - x[IDX_LPREV])])

    def jacobian(self, x):
        J = np.zeros((1, self.dim))
        J[0, IDX_L] = 1.0
        J[0, IDX_LPREV] = -1.0 - self.slope
        return J


def delta_points(raw_t: np.ndarray, raw_s: np.ndarray, m: np.ndarray, h_tz: float,
                 log_gamma_s: np.ndarray) -> np.ndarray:
    """Per-point ``l_t - l_s`` estimates (P8) for each ``l_s`` of the grid; shape (G, N).

    ``gamma_s / raw_s = gamma_t m / raw_t + H t_z``  =>
    ``l_t - l_s = log(raw_t / m) + log(1 / raw_s - H t_z exp(-l_s))``.
    Entries whose logarithm argument is not positive are NaN.
    """
    raw_t = np.asarray(raw_t, dtype=np.float64)
    raw_s = np.asarray(raw_s, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    lg = np.asarray(log_gamma_s, dtype=np.float64)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(m > 0, raw_t / m, np.nan)
        b = 1.0 / raw_s[None, :] - float(h_tz) * np.exp(-lg)
        out = np.log(a)[None, :] + np.log(np.where(b > 0, b, np.nan))
    return out


def delta_table(raw_t, raw_s, m, h_tz, log_gamma_s) -> Optional[DeltaTable]:
    """:class:`DeltaTable` from per-point values (NaN-aware median and MAD)."""
    D = delta_points(raw_t, raw_s, m, h_tz, log_gamma_s)
    if D.shape[1] == 0:
        return None
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(D, axis=1)
        mad = np.nanmedian(np.abs(D - med[:, None]), axis=1)
    n = int(np.min(np.sum(np.isfinite(D), axis=1)))
    if not np.all(np.isfinite(med)):
        return None
    return DeltaTable(log_gamma=np.asarray(log_gamma_s, dtype=np.float64), median=med, mad=mad,
                      n_points=n)
