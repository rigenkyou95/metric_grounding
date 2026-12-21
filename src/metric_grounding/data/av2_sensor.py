"""AV2 Sensor TRAIN reader for alpha'-0 (plan ``docs/alpha/alpha0_plan.md`` v2.1 Section 5, D-A34.3).

Data: the ``ring_front_center`` images and LiDAR sweeps of the 100 city-stratified train logs
(``av2_sensor_train_alpha0``) and the train metadata of D-A31.6 (``av2_sensor_train_meta``). Any path with a ``val``
or ``test`` component, and any log that is not one of the 100 sampled logs, is refused (D-A31.3, D-A34.3).

Conventions (av2-api): quaternions (qw, qx, qy, qz); ``city_SE3_egovehicle`` maps egovehicle -> city;
``egovehicle_SE3_sensor`` maps sensor -> egovehicle; LiDAR sweep points (x, y, z) are in the egovehicle frame at the
sweep timestamp; file names are nanosecond timestamps. Camera intrinsics carry radial distortion (k1, k2, k3); the
method undistorts each image to a pinhole image with the same K (:func:`undistort_maps`).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np

PathLike = Union[str, Path]
FORBIDDEN_PARTS = ("val", "test")


def check_train(path: PathLike) -> Path:
    p = Path(path)
    bad = [x for x in p.parts if x.lower() in FORBIDDEN_PARTS]
    if bad:
        raise PermissionError(f"alpha'-0 may not read {p}: forbidden component(s) {bad} (D-A31.3)")
    return p


def sampled_logs(sample_csv: PathLike) -> List[str]:
    """Sorted log ids with selected == 1."""
    with open(check_train(sample_csv), newline="", encoding="utf-8") as f:
        logs = sorted(r["log_id"] for r in csv.DictReader(f) if r["selected"] == "1")
    if len(logs) != 100:
        raise ValueError(f"{sample_csv}: {len(logs)} selected logs, expected 100")
    return logs


def check_log(log_id: str, allowed: Sequence[str]) -> str:
    if log_id not in set(allowed):
        raise PermissionError(f"{log_id} is not one of the sampled alpha'-0 logs")
    return log_id


def timestamps(directory: PathLike, suffix: str) -> np.ndarray:
    """Sorted int64 timestamps from the file names of a sensor directory (no file is opened)."""
    d = check_train(directory)
    ts = sorted(int(p.name[: -len(suffix)]) for p in d.iterdir() if p.name.endswith(suffix))
    return np.asarray(ts, dtype=np.int64)


def camera_dir(data_root: PathLike, log_id: str, camera: str = "ring_front_center") -> Path:
    return check_train(Path(data_root) / log_id / "sensors" / "cameras" / camera)


def lidar_dir(data_root: PathLike, log_id: str) -> Path:
    return check_train(Path(data_root) / log_id / "sensors" / "lidar")


def _read_feather(path: PathLike):
    import pandas as pd

    return pd.read_feather(check_train(path))


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def se3(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def load_camera_calib(meta_root: PathLike, log_id: str, camera: str = "ring_front_center") -> Dict[str, object]:
    """Intrinsics (fx, fy, cx, cy, k1, k2, k3, width, height) and ``T_ego_cam`` (4x4, camera -> egovehicle)."""
    d = check_train(Path(meta_root) / log_id / "calibration")
    k = _read_feather(d / "intrinsics.feather")
    e = _read_feather(d / "egovehicle_SE3_sensor.feather")
    k, e = k[k["sensor_name"] == camera], e[e["sensor_name"] == camera]
    if len(k) != 1 or len(e) != 1:
        raise ValueError(f"{log_id}: expected one calibration row for {camera}")
    k, e = k.iloc[0], e.iloc[0]
    T = se3(quat_wxyz_to_matrix([e["qw"], e["qx"], e["qy"], e["qz"]]), [e["tx_m"], e["ty_m"], e["tz_m"]])
    return {"fx": float(k["fx_px"]), "fy": float(k["fy_px"]), "cx": float(k["cx_px"]), "cy": float(k["cy_px"]),
            "k1": float(k["k1"]), "k2": float(k["k2"]), "k3": float(k["k3"]),
            "width": int(k["width_px"]), "height": int(k["height_px"]), "T_ego_cam": T}


def load_poses(meta_root: PathLike, log_id: str):
    """(timestamps (P,), quaternions wxyz (P, 4), translations (P, 3)) of city_SE3_egovehicle, sorted, unique."""
    p = _read_feather(Path(meta_root) / log_id / "city_SE3_egovehicle.feather")
    p = p.sort_values("timestamp_ns", kind="mergesort").drop_duplicates("timestamp_ns")
    return (p["timestamp_ns"].to_numpy(np.int64), p[["qw", "qx", "qy", "qz"]].to_numpy(np.float64),
            p[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64))


def load_lidar(path: PathLike) -> np.ndarray:
    """(N, 3) float64 egovehicle-frame points of one sweep."""
    d = _read_feather(path)
    return d[["x", "y", "z"]].to_numpy(np.float64)


def undistort_maps(calib: Dict[str, object]):
    """cv2.remap maps from the distorted image to a pinhole image with the same K (radial k1, k2, k3)."""
    import cv2

    K = np.array([[calib["fx"], 0.0, calib["cx"]], [0.0, calib["fy"], calib["cy"]], [0.0, 0.0, 1.0]])
    dist = np.array([calib["k1"], calib["k2"], 0.0, 0.0, calib["k3"]])
    return cv2.initUndistortRectifyMap(K, dist, None, K, (int(calib["width"]), int(calib["height"])), cv2.CV_32FC1)


def undistort(img: np.ndarray, maps) -> np.ndarray:
    import cv2

    return cv2.remap(img, maps[0], maps[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def ground_plane_camera(T_ego_cam: np.ndarray, ground_z_ego: float):
    """``(n, c)`` of the plane z_ego = ground_z_ego in camera coordinates, with n the downward unit normal and
    c = n . X for points X on the plane (``verify/x0_corridor.heights_above_plane`` convention)."""
    R, t = T_ego_cam[:3, :3], T_ego_cam[:3, 3]
    n = R.T @ np.array([0.0, 0.0, -1.0])            # ego down direction in camera coordinates
    p_cam = R.T @ (np.array([0.0, 0.0, float(ground_z_ego)]) - t)
    return n, float(n @ p_cam)
