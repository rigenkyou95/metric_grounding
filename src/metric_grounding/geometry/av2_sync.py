"""LiDAR-camera time matching and ego-motion compensation for AV2 (plan ``docs/alpha/alpha0_plan.md`` v2.1, 5.3).

A sweep at t_L is paired with the nearest camera frame t_C; pairs with |t_C - t_L| > max_dt are dropped. A point
X_ego(t_L) maps to the camera at t_C by
    X_cam = T_cam<-ego · T_ego(t_C)<-city · T_city<-ego(t_L) · X_ego(t_L),
with ``city_SE3_egovehicle`` interpolated in time (translation linear, rotation slerp). Same chain as the av2-api
``project_lidar_to_img_motion_compensated``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..data.av2_sensor import quat_wxyz_to_matrix, se3


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float) / np.linalg.norm(q0), np.asarray(q1, float) / np.linalg.norm(q1)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def interp_pose(ts: np.ndarray, q: np.ndarray, t: np.ndarray, at: int, max_gap_ns: int = 200_000_000) -> np.ndarray:
    """4x4 city <- ego at time ``at`` (ns). Raises if ``at`` is outside the pose range or the bracketing gap is
    larger than ``max_gap_ns``."""
    ts = np.asarray(ts, dtype=np.int64)
    i = int(np.searchsorted(ts, at, side="left"))
    if i < len(ts) and ts[i] == at:
        return se3(quat_wxyz_to_matrix(q[i]), t[i])
    if i == 0 or i == len(ts):
        raise ValueError(f"time {at} outside the pose range [{ts[0]}, {ts[-1]}]")
    t0, t1 = int(ts[i - 1]), int(ts[i])
    if t1 - t0 > max_gap_ns:
        raise ValueError(f"pose gap {t1 - t0} ns around {at}")
    a = (at - t0) / (t1 - t0)
    return se3(quat_wxyz_to_matrix(slerp(q[i - 1], q[i], a)), (1 - a) * t[i - 1] + a * t[i])


def match_nearest(t_lidar: np.ndarray, t_cam: np.ndarray, max_dt_ns: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every sweep: index of the nearest camera frame, signed dt = t_C - t_L (ns), and ``ok`` (|dt| <= max)."""
    t_cam = np.asarray(t_cam, dtype=np.int64)
    t_lidar = np.asarray(t_lidar, dtype=np.int64)
    j = np.clip(np.searchsorted(t_cam, t_lidar), 1, len(t_cam) - 1)
    left, right = t_cam[j - 1], t_cam[j]
    idx = np.where(np.abs(t_lidar - left) <= np.abs(right - t_lidar), j - 1, j)
    if len(t_cam) == 1:
        idx = np.zeros_like(t_lidar)
    dt = t_cam[idx] - t_lidar
    return idx, dt, np.abs(dt) <= int(max_dt_ns)


def lidar_to_camera(X_ego: np.ndarray, T_city_ego_tL: np.ndarray, T_city_ego_tC: np.ndarray,
                    T_ego_cam: np.ndarray) -> np.ndarray:
    """(N, 3) egovehicle points at t_L -> camera coordinates at t_C."""
    T = np.linalg.inv(T_ego_cam) @ np.linalg.inv(T_city_ego_tC) @ T_city_ego_tL
    X = np.asarray(X_ego, dtype=np.float64)
    return X @ T[:3, :3].T + T[:3, 3]
