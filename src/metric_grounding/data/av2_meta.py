"""Reader for the AV2 Sensor TRAIN metadata downloaded under D-A31.6 (gamma-0a, plan docs/gamma/gamma0a_plan.md).

Only four files per log are read: ``annotations.feather``, ``city_SE3_egovehicle.feather``,
``calibration/egovehicle_SE3_sensor.feather`` and ``calibration/intrinsics.feather``. The AV2 val / test splits are
the reserved unseen test set and must never be read before a main line is pre-registered (D-A31.3), and images /
LiDAR are not part of gamma-0a: any path that contains a ``val``, ``test`` or ``sensors`` component is refused.

Conventions (av2-api ``geometry/se3.py``, ``structures/cuboid.py``): quaternions are (qw, qx, qy, qz);
``city_SE3_egovehicle`` maps egovehicle points to the city frame; ``egovehicle_SE3_sensor`` maps sensor points to
the egovehicle frame; cuboid (tx, ty, tz) is the geometric centre in the egovehicle frame at the lidar timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np

PathLike = Union[str, Path]

FORBIDDEN_PARTS = ("val", "test", "sensors")
ANNOTATIONS = "annotations.feather"
POSES = "city_SE3_egovehicle.feather"
EXTRINSICS = "calibration/egovehicle_SE3_sensor.feather"
INTRINSICS = "calibration/intrinsics.feather"


def check_allowed(path: PathLike) -> Path:
    """Return ``path`` as a Path; raise if any component is ``val``, ``test`` or ``sensors`` (case-insensitive)."""
    p = Path(path)
    bad = [part for part in p.parts if part.lower() in FORBIDDEN_PARTS]
    if bad:
        raise PermissionError(f"gamma-0a may not read {p}: forbidden path component(s) {bad} (D-A31.3 / D-A31.6)")
    return p


def list_logs(root: PathLike) -> List[str]:
    """Sorted log ids (sub-directory names) under the train metadata root."""
    r = check_allowed(root)
    return sorted(d.name for d in r.iterdir() if d.is_dir())


@dataclass
class LogMeta:
    """Arrays of one log. Shapes: N annotation rows, P pose rows."""

    log_id: str
    ann_ts: np.ndarray        # (N,) int64 ns
    track: np.ndarray         # (N,) object (track_uuid)
    category: np.ndarray      # (N,) object
    lwh: np.ndarray           # (N, 3) length, width, height [m]
    q_obj: np.ndarray         # (N, 4) wxyz, egovehicle <- object
    t_obj: np.ndarray         # (N, 3) centre in egovehicle frame [m]
    n_pts: np.ndarray         # (N,) int64 num_interior_pts
    pose_ts: np.ndarray       # (P,) int64 ns, sorted
    pose_q: np.ndarray        # (P, 4) wxyz, city <- egovehicle
    pose_t: np.ndarray        # (P, 3) [m]
    cam_q: np.ndarray         # (4,) wxyz, egovehicle <- camera
    cam_t: np.ndarray         # (3,) [m]
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def _read(path: Path):
    import pandas as pd  # pyarrow backend; available in the env that runs gamma-0a

    return pd.read_feather(check_allowed(path))


def load_log(root: PathLike, log_id: str, camera: str = "ring_front_center") -> LogMeta:
    """Load the four metadata files of one train log."""
    d = check_allowed(Path(root) / log_id)
    ann = _read(d / ANNOTATIONS)
    pose = _read(d / POSES).sort_values("timestamp_ns", kind="mergesort")
    ext = _read(d / EXTRINSICS)
    intr = _read(d / INTRINSICS)
    e = ext[ext["sensor_name"] == camera]
    k = intr[intr["sensor_name"] == camera]
    if len(e) != 1 or len(k) != 1:
        raise ValueError(f"{log_id}: expected one calibration row for {camera}, got {len(e)} / {len(k)}")
    e, k = e.iloc[0], k.iloc[0]
    return LogMeta(
        log_id=log_id,
        ann_ts=ann["timestamp_ns"].to_numpy(np.int64),
        track=ann["track_uuid"].to_numpy(object),
        category=ann["category"].to_numpy(object),
        lwh=ann[["length_m", "width_m", "height_m"]].to_numpy(np.float64),
        q_obj=ann[["qw", "qx", "qy", "qz"]].to_numpy(np.float64),
        t_obj=ann[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64),
        n_pts=ann["num_interior_pts"].to_numpy(np.int64),
        pose_ts=pose["timestamp_ns"].to_numpy(np.int64),
        pose_q=pose[["qw", "qx", "qy", "qz"]].to_numpy(np.float64),
        pose_t=pose[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64),
        cam_q=np.array([e["qw"], e["qx"], e["qy"], e["qz"]], np.float64),
        cam_t=np.array([e["tx_m"], e["ty_m"], e["tz_m"]], np.float64),
        fx=float(k["fx_px"]), fy=float(k["fy_px"]), cx=float(k["cx_px"]), cy=float(k["cy_px"]),
        width=int(k["width_px"]), height=int(k["height_px"]),
    )
