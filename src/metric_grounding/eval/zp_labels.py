"""Evaluation-side labels of the Zp pre-check (plan ``docs/z/zp_plan.md`` v2, Section 2.3). Reads ground truth;
never imported by a method entry point (``utils/gt_guard`` blocks the ``eval`` package there).

Pose convention: ``T_world_cam`` maps camera coordinates to world coordinates (cam2world). The pose of view j in
the reference camera frame is ``T_ref_j = inv(T_world_ref) @ T_world_j`` (maps j-camera points to reference-camera
points); its translation is the centre of camera j in the reference frame. With the latest frame as reference and
forward motion, older frames sit at negative Z.

KITTI chain (OXTS -> IMU -> Velodyne -> rectified cam2): ``T_world_imu`` from the devkit ``convertOxtsToPose``
(Mercator translation with the scale of the first packet, R = Rz(yaw) Ry(pitch) Rx(roll)); ``T_cam2_imu = T_c2_c0r
@ R_rect_00 @ Tr_velo_to_cam @ T_velo_imu`` where ``T_c2_c0r`` translates by K^-1 p4 of ``P_rect_02`` (as
``x0_eval.kitti_velo_to_cam2``); ``T_world_cam2 = T_world_imu @ inv(T_cam2_imu)``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..data.kitti_calib import read_calib_file
from ..data.oxts import field, mercator_positions

PathLike = Union[str, Path]


# ------------------------------------------------------------------------------------------------ rotations

def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).ravel()
    return T


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> rotation matrix (normalised first)."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n > 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], dtype=np.float64)


# ------------------------------------------------------------------------------------------------ KITTI chain

def oxts_world_imu(packets: np.ndarray) -> np.ndarray:
    """(N, 4, 4) IMU-to-world poses of the devkit ``convertOxtsToPose`` (no normalisation to the first pose;
    relative poses are unaffected)."""
    t = mercator_positions(packets)
    roll, pitch, yaw = field(packets, "roll"), field(packets, "pitch"), field(packets, "yaw")
    return np.stack([homogeneous(rot_z(float(yw)) @ rot_y(float(p)) @ rot_x(float(r)), t[i])
                     for i, (r, p, yw) in enumerate(zip(roll, pitch, yaw))])


def read_imu_to_velo(path: PathLike) -> np.ndarray:
    """4x4 IMU -> Velodyne transform from ``calib_imu_to_velo.txt``."""
    d = read_calib_file(path)
    return homogeneous(np.asarray(d["R"]).reshape(3, 3), np.asarray(d["T"]).reshape(3))


def kitti_cam2_from_imu(calib, T_velo_imu: np.ndarray) -> np.ndarray:
    """4x4 IMU -> rectified image_02 camera frame (``calib``: ``data.kitti_calib.KittiCalib``)."""
    P = np.asarray(calib.P_rect_02, dtype=np.float64)
    T_c2_c0r = homogeneous(np.eye(3), np.linalg.solve(P[:, :3], P[:, 3]))
    return T_c2_c0r @ calib.R_rect_00_h @ calib.Tr_velo_to_cam_h @ np.asarray(T_velo_imu, dtype=np.float64)


def kitti_world_cam2(packets: np.ndarray, calib, T_velo_imu: np.ndarray) -> np.ndarray:
    """(N, 4, 4) cam2-to-world poses of a drive's OXTS packets."""
    T_c_i = kitti_cam2_from_imu(calib, T_velo_imu)
    return oxts_world_imu(packets) @ np.linalg.inv(T_c_i)


# ------------------------------------------------------------------------------------------------ pose errors

def relative_pose(T_world_ref: np.ndarray, T_world_j: np.ndarray) -> np.ndarray:
    """Pose of camera j in the reference camera frame (j-camera points -> reference-camera points)."""
    return np.linalg.inv(np.asarray(T_world_ref, dtype=np.float64)) @ np.asarray(T_world_j, dtype=np.float64)


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    """Angle of R_pred^T R_gt in degrees; NaN when either matrix has a non-finite entry."""
    Rp, Rg = np.asarray(R_pred, dtype=np.float64), np.asarray(R_gt, dtype=np.float64)
    if not (np.all(np.isfinite(Rp)) and np.all(np.isfinite(Rg))):
        return float("nan")
    c = (np.trace(Rp.T @ Rg) - 1.0) / 2.0
    return float(math.degrees(math.acos(min(1.0, max(-1.0, c)))))


def translation_direction_error_deg(t_pred: np.ndarray, t_gt: np.ndarray, min_gt_norm: float) -> float:
    """Angle between predicted and true translation (scale-free).

    NaN only when the true translation is not evaluable (|t_gt| < ``min_gt_norm`` or non-finite). When the vehicle
    did move but the prediction is zero or non-finite (translation collapse), the error is 180 degrees: it counts
    as evaluable and as a failure."""
    a, b = np.asarray(t_pred, dtype=np.float64).ravel(), np.asarray(t_gt, dtype=np.float64).ravel()
    nb = float(np.linalg.norm(b)) if np.all(np.isfinite(b)) else float("nan")
    if not nb >= min_gt_norm:
        return float("nan")
    na = float(np.linalg.norm(a)) if np.all(np.isfinite(a)) else float("nan")
    if not (math.isfinite(na) and na > 0):
        return 180.0
    return float(math.degrees(math.acos(min(1.0, max(-1.0, float(a @ b) / (na * nb))))))


def window_pose_errors(T_pred_rel: Sequence[np.ndarray], T_gt_rel: Sequence[np.ndarray],
                       min_gt_norm: float) -> Dict[str, float]:
    """Window pose label (plan 2.3): max rotation error over the non-reference views; max translation-direction
    error over the views with a true translation >= ``min_gt_norm`` (NaN when there is none)."""
    if len(T_pred_rel) != len(T_gt_rel) or not T_pred_rel:
        raise ValueError("need matching, non-empty pose lists")
    if not all(np.all(np.isfinite(g)) for g in T_gt_rel):
        raise ValueError("non-finite ground-truth pose")
    eR = [rotation_error_deg(p[:3, :3], g[:3, :3]) for p, g in zip(T_pred_rel, T_gt_rel)]
    eR = [180.0 if not math.isfinite(e) else e for e in eR]          # a non-finite prediction is a failure
    et = [translation_direction_error_deg(p[:3, 3], g[:3, 3], min_gt_norm) for p, g in zip(T_pred_rel, T_gt_rel)]
    et_ok = [e for e in et if math.isfinite(e)]
    return {"e_R_max_deg": float(max(eR)), "e_t_max_deg": float(max(et_ok)) if et_ok else float("nan"),
            "n_t_evaluable": len(et_ok),
            "gt_trans_max_m": float(max(np.linalg.norm(g[:3, 3]) for g in T_gt_rel))}


# ------------------------------------------------------------------------------------------------ depth labels

def valid_pairs(pred: np.ndarray, gt: np.ndarray, lo: float = 1.0, hi: float = 80.0) -> np.ndarray:
    """1 < gt < 80 m (strict) and finite positive prediction (CLAUDE.md Section 6)."""
    return np.isfinite(gt) & (gt > lo) & (gt < hi) & np.isfinite(pred) & (pred > 0)


def window_scale(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray], lo: float = 1.0, hi: float = 80.0,
                 min_pixels: int = 50) -> float:
    """s* of a window: median of gt / pred over the valid pixels of all frames (frames with fewer than
    ``min_pixels`` valid pixels are left out); NaN when no frame qualifies."""
    r = []
    for p, g in zip(preds, gts):
        m = valid_pairs(p, g, lo, hi)
        if m.sum() >= min_pixels:
            r.append(g[m].astype(np.float64) / p[m].astype(np.float64))
    return float(np.median(np.concatenate(r))) if r else float("nan")


def window_structure_absrel(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray], s: float, lo: float = 1.0,
                            hi: float = 80.0, min_pixels: int = 50) -> Dict[str, float]:
    """Structure label: mean over frames of AbsRel(clip(s * pred), clip(gt)) with one scale s for the window
    (clip to [lo, hi] for both); per-frame values in ``per_frame`` (NaN for frames below ``min_pixels``)."""
    per = []
    for p, g in zip(preds, gts):
        m = valid_pairs(p, g, lo, hi)
        if m.sum() < min_pixels or not math.isfinite(s):
            per.append(float("nan"))
            continue
        pc = np.clip(s * p[m].astype(np.float64), lo, hi)
        gc = np.clip(g[m].astype(np.float64), lo, hi)
        per.append(float(np.mean(np.abs(pc - gc) / gc)))
    ok = [x for x in per if math.isfinite(x)]
    return {"abs_rel": float(np.mean(ok)) if ok else float("nan"), "n_frames": len(ok), "per_frame": per}


def window_median(values: Sequence[Optional[float]], min_count: int) -> float:
    """Median of the finite values; NaN when fewer than ``min_count`` (Zp-B: >= 4 usable frames)."""
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return float(np.median(v)) if len(v) >= min_count else float("nan")


def anchor_terms(H_cal: float, c_fm: float, c_lidar: float, s_star: float) -> Dict[str, float]:
    """Zp-B identity log(s_anchor / s*) = log(H_cal / c_lidar) - log(s* c_fm / c_lidar), s_anchor = H_cal / c_fm."""
    vals = (H_cal, c_fm, c_lidar, s_star)
    if not all(math.isfinite(x) and x > 0 for x in vals):
        nan = float("nan")
        return {"log_anchor_err": nan, "log_dataset_const": nan, "log_geom_bias": nan}
    return {"log_anchor_err": math.log(H_cal / c_fm / s_star), "log_dataset_const": math.log(H_cal / c_lidar),
            "log_geom_bias": math.log(s_star * c_fm / c_lidar)}
