"""KITTI raw calibration (calib_cam_to_cam.txt, calib_velo_to_cam.txt).

Parsing follows the legacy ``read_calib_file`` / ``load_kitti_calib``
(highway_perception_v2/scripts/kitti/kitti_lidar_to_depth.py L41-94): every ``key: values``
line whose values all parse as floats becomes a float64 vector; other lines are kept as
strings. All matrices are float64.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import numpy as np

PathLike = Union[str, Path]


def read_calib_file(path: PathLike) -> Dict[str, Union[np.ndarray, str]]:
    data: Dict[str, Union[np.ndarray, str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if not value:
                continue
            try:
                data[key] = np.array([float(x) for x in value.split()], dtype=np.float64)
            except ValueError:
                data[key] = value
    return data


@dataclass(frozen=True)
class KittiCalib:
    """Calibration of the left colour camera (image_02) and the Velodyne."""

    P_rect_02: np.ndarray       # (3, 4) projection, rectified cam0 frame -> image_02 pixels
    R_rect_00: np.ndarray       # (3, 3) rectifying rotation of the reference camera
    R_velo_to_cam: np.ndarray   # (3, 3)
    T_velo_to_cam: np.ndarray   # (3,)

    @property
    def R_rect_00_h(self) -> np.ndarray:
        """R_rect_00 embedded in a 4x4 homogeneous matrix."""
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.R_rect_00
        return m

    @property
    def Tr_velo_to_cam_h(self) -> np.ndarray:
        """[R | T] Velodyne -> unrectified cam0, 4x4 homogeneous."""
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.R_velo_to_cam
        m[:3, 3] = self.T_velo_to_cam
        return m

    def intrinsics(self) -> Dict[str, float]:
        """fx, fy, cx, cy of image_02 from P_rect_02 (as used by the geometry candidate)."""
        P = self.P_rect_02
        return {"fx": float(P[0, 0]), "fy": float(P[1, 1]),
                "cx": float(P[0, 2]), "cy": float(P[1, 2])}


def load_kitti_calib(date_dir: PathLike) -> KittiCalib:
    """Load image_02 / Velodyne calibration from a KITTI raw date directory."""
    date_dir = Path(date_dir)
    cam_path = date_dir / "calib_cam_to_cam.txt"
    velo_path = date_dir / "calib_velo_to_cam.txt"
    for p in (cam_path, velo_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    cam = read_calib_file(cam_path)
    velo = read_calib_file(velo_path)
    for key, src in (("P_rect_02", cam), ("R_rect_00", cam), ("R", velo), ("T", velo)):
        if key not in src or not isinstance(src[key], np.ndarray):
            raise KeyError(f"{key} missing or not numeric in calibration")
    return KittiCalib(
        P_rect_02=cam["P_rect_02"].reshape(3, 4),
        R_rect_00=cam["R_rect_00"].reshape(3, 3),
        R_velo_to_cam=velo["R"].reshape(3, 3),
        T_velo_to_cam=velo["T"].reshape(3),
    )
