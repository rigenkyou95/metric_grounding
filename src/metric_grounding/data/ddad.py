"""DDAD (TRI-ML) data layer for E3-DDAD: scene files, calibration, front-camera frames, LiDAR depth.

Format, checked on the downloaded scenes on 2026-12-12 [verified]:
- ``<scene>/scene_<sha>.json``: ``data`` = one datum per sensor and sample (``id.name`` = LIDAR or
  CAMERA_0x; ``datum.image`` / ``datum.point_cloud`` with ``filename`` and world ``pose``),
  ``samples`` = list of synchronised samples (``datum_keys``, ``calibration_key``). The list
  order is the order the official DGP loader iterates, and is not time order.
- ``<scene>/calibration/<key>.json``: ``names``, ``intrinsics`` (fx, fy, cx, cy, skew) and
  ``extrinsics`` (sensor -> vehicle; the vehicle frame has its origin on the ground below the
  rear axle, z up; the LIDAR extrinsic is the identity).
- LiDAR ``.npz``: ``data`` = (N, 4) float64, X Y Z INTENSITY in the LiDAR frame.

The ground-truth projection replicates TRI DGP ``get_depth_from_point_cloud`` and
``generate_depth_map`` (dgp master 1e06dc9, ``dgp/utils/annotation.py``, ``dgp/utils/camera.py``):
X_C = T_CW · T_WL · X_L with the datum poses, pixel = ``cv2.projectPoints`` with zero distortion
truncated by ``astype(int)``, kept if both coordinates >= 0 and inside the image and Z > 0; when
several points hit one pixel, the last one in point order wins; float32 depth.

Method-side code may use images, intrinsics and the camera extrinsics (calibration, available in a
deployed car). Datum poses and LiDAR are evaluation-side only (CLAUDE.md 6).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

CAMERA = "CAMERA_01"
LIDAR = "LIDAR"


def quat_to_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Rotation matrix of a (not necessarily normalised) quaternion (w, x, y, z)."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(pose: dict) -> np.ndarray:
    """4x4 transform from a DGP pose dict {rotation: {qw,qx,qy,qz}, translation: {x,y,z}}."""
    r, t = pose["rotation"], pose["translation"]
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(r["qw"], r["qx"], r["qy"], r["qz"])
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return T


@dataclass
class Calibration:
    intrinsics: Dict[str, dict]      # name -> {fx, fy, cx, cy, skew}
    extrinsics: Dict[str, np.ndarray]  # name -> 4x4 sensor -> vehicle


def load_calibration(path: Path) -> Calibration:
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    names = c["names"]
    return Calibration({n: c["intrinsics"][i] for i, n in enumerate(names)},
                       {n: pose_matrix(c["extrinsics"][i]) for i, n in enumerate(names)})


def camera_geometry(T_vehicle_cam: np.ndarray) -> dict:
    """Camera height above the vehicle ground origin and pitch / roll w.r.t. the vehicle z-up frame.

    Camera frame: +Z forward, +Y down (OpenCV). Pitch > 0 = optical axis below the vehicle's
    horizontal plane (CLAUDE.md 5). Roll = rotation of the camera x axis out of that plane
    (> 0 when the right side of the image points down).
    """
    R = T_vehicle_cam[:3, :3]
    z_axis, x_axis = R[:, 2], R[:, 0]
    pitch = math.atan2(-z_axis[2], math.hypot(z_axis[0], z_axis[1]))
    roll = math.asin(float(np.clip(-x_axis[2], -1.0, 1.0)))
    return {"height_m": float(T_vehicle_cam[2, 3]), "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll)}


@dataclass
class FrameRecord:
    scene: str
    sample_idx: int                 # position in the scene's ``samples`` list (DGP order)
    timestamp: str                  # camera datum timestamp
    image: str                      # path relative to the scene directory
    lidar: str                      # evaluation side only
    calibration_key: str
    T_world_cam: np.ndarray         # evaluation side only
    T_world_lidar: np.ndarray       # evaluation side only
    width: int
    height: int


def scene_json_path(scene_dir: Path) -> Path:
    files = sorted(p for p in Path(scene_dir).glob("scene_*.json") if p.is_file())
    if len(files) != 1:
        raise RuntimeError(f"{scene_dir}: expected one scene json, found {len(files)}")
    return files[0]


def scene_frames(scene_dir: Path, camera: str = CAMERA) -> List[FrameRecord]:
    """Front-camera frames of a scene, in DGP sample order."""
    scene_dir = Path(scene_dir)
    s = json.loads(scene_json_path(scene_dir).read_text(encoding="utf-8"))
    by_key = {d["key"]: d for d in s["data"]}
    out = []
    for i, smp in enumerate(s["samples"]):
        cams = [by_key[k] for k in smp["datum_keys"] if by_key[k]["id"]["name"] == camera]
        lids = [by_key[k] for k in smp["datum_keys"] if by_key[k]["id"]["name"] == LIDAR]
        if len(cams) != 1 or len(lids) != 1:
            raise RuntimeError(f"{scene_dir.name} sample {i}: {len(cams)} {camera}, {len(lids)} LIDAR")
        img, pc = cams[0]["datum"]["image"], lids[0]["datum"]["point_cloud"]
        out.append(FrameRecord(scene_dir.name, i, cams[0]["id"]["timestamp"], img["filename"],
                               pc["filename"], smp["calibration_key"], pose_matrix(img["pose"]),
                               pose_matrix(pc["pose"]), int(img["width"]), int(img["height"])))
    return out


def load_lidar(path: Path) -> np.ndarray:
    with np.load(path) as z:
        return np.asarray(z["data"], dtype=np.float64)[:, :3]


def project_lidar_dgp(points_lidar: np.ndarray, T_world_lidar: np.ndarray, T_world_cam: np.ndarray,
                      intr: dict, height: int, width: int) -> np.ndarray:
    """Float32 depth map (camera Z) of LiDAR points, replicating DGP ``generate_depth_map``."""
    import cv2

    X_w = points_lidar @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
    T_cw = np.linalg.inv(T_world_cam)
    X_c = X_w @ T_cw[:3, :3].T + T_cw[:3, 3]
    K = np.array([[intr["fx"], intr.get("skew", 0.0), intr["cx"]], [0.0, intr["fy"], intr["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    uv, _ = cv2.projectPoints(X_c, np.zeros(3), np.zeros(3), K, np.zeros(5))
    uv = uv.reshape(-1, 2).astype(int)
    z = X_c[:, 2]
    in_view = (uv >= 0).all(axis=1) & (uv[:, 0] < width) & (uv[:, 1] < height) & (z > 0)
    depth = np.zeros((height, width), dtype=np.float32)
    depth[uv[in_view, 1], uv[in_view, 0]] = z[in_view]
    return depth
