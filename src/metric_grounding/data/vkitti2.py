"""Virtual KITTI 2 (v2.0.3) reader for alpha'-0 (plan ``docs/alpha/alpha0_plan.md`` v2.1 Section 5, D-A34.3).

Layout under ``vkitti2_root``: ``textgt/<Scene>/<variant>/{intrinsic,extrinsic,pose,bbox,info,colors}.txt``,
``rgb/<Scene>/<variant>/frames/rgb/Camera_<c>/rgb_<frame:05d>.jpg`` and
``depth/<Scene>/<variant>/frames/depth/Camera_<c>/depth_<frame:05d>.png`` (16-bit, centimetres; 65535 = far / sky).

``extrinsic.txt`` rows are world -> camera 4x4 matrices per frame and camera; world Y points down (checked on
Scene01/clone: the downward camera axis is ~(0.02, 1.00, 0.07) in world coordinates). ``pose.txt`` gives the
world position of every object's 3D box; its world_space_Y is the box bottom, i.e. the road height under it.
The method side reads only ``intrinsic.txt`` and ``extrinsic.txt`` (calibration) and the images; depth and the object
files are evaluation-side (``ALPHA0_EVAL_ONLY``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import numpy as np

PathLike = Union[str, Path]
ALPHA0_EVAL_ONLY = ("pose.txt", "bbox.txt", "info.txt", "colors.txt")


def _rows(path: Path) -> List[List[str]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.split() for ln in lines[1:] if ln.strip()]


def frame_ids(root: PathLike, scene: str, variant: str, camera: int = 0) -> List[int]:
    return sorted({int(r[0]) for r in _rows(Path(root) / "textgt" / scene / variant / "extrinsic.txt")
                   if int(r[1]) == camera})


def intrinsics(root: PathLike, scene: str, variant: str, camera: int = 0) -> Dict[int, Dict[str, float]]:
    out = {}
    for r in _rows(Path(root) / "textgt" / scene / variant / "intrinsic.txt"):
        if int(r[1]) == camera:
            out[int(r[0])] = {"fx": float(r[2]), "fy": float(r[3]), "cx": float(r[4]), "cy": float(r[5])}
    return out


def extrinsics(root: PathLike, scene: str, variant: str, camera: int = 0) -> Dict[int, np.ndarray]:
    """frame -> 4x4 world -> camera."""
    out = {}
    for r in _rows(Path(root) / "textgt" / scene / variant / "extrinsic.txt"):
        if int(r[1]) == camera:
            out[int(r[0])] = np.array([float(x) for x in r[2:18]]).reshape(4, 4)
    return out


def rgb_path(root: PathLike, scene: str, variant: str, frame: int, camera: int = 0) -> Path:
    return Path(root) / "rgb" / scene / variant / "frames" / "rgb" / f"Camera_{camera}" / f"rgb_{frame:05d}.jpg"


def depth_path(root: PathLike, scene: str, variant: str, frame: int, camera: int = 0) -> Path:
    return (Path(root) / "depth" / scene / variant / "frames" / "depth" / f"Camera_{camera}"
            / f"depth_{frame:05d}.png")


def load_depth(path: PathLike, scale_m: float = 0.01, invalid: int = 65535) -> np.ndarray:
    """Depth in metres (float32), NaN where the PNG holds ``invalid``."""
    import cv2

    d = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if d is None or d.dtype != np.uint16:
        raise ValueError(f"{path}: not a 16-bit depth PNG")
    z = d.astype(np.float32) * float(scale_m)
    z[d == invalid] = np.nan
    return z


def camera_centre_world(T_cam_world: np.ndarray) -> np.ndarray:
    R, t = T_cam_world[:3, :3], T_cam_world[:3, 3]
    return -R.T @ t


def world_down_in_camera(T_cam_world: np.ndarray) -> np.ndarray:
    """World down axis (+Y) in camera coordinates: the road normal ``n`` of a level road
    (``verify/x0_corridor`` convention, n points down)."""
    n = T_cam_world[:3, :3] @ np.array([0.0, 1.0, 0.0])
    return n / np.linalg.norm(n)


def height_from_objects(root: PathLike, scene: str, variant: str, camera: int = 0,
                        max_dist_m: float = 30.0) -> Dict[str, float]:
    """Evaluation-side calibration check (plan 6.3 d): camera height = median over frames and nearby objects of
    (object box bottom world Y - camera centre world Y). Reads ``pose.txt``."""
    ext = extrinsics(root, scene, variant, camera)
    vals = []
    for r in _rows(Path(root) / "textgt" / scene / variant / "pose.txt"):
        f, c = int(r[0]), int(r[1])
        if c != camera or f not in ext:
            continue
        cam_z = float(r[15])
        if not 0 < cam_z <= max_dist_m:
            continue
        vals.append(float(r[8]) - camera_centre_world(ext[f])[1])
    v = np.asarray(vals)
    return {"h_objects_m": float(np.median(v)) if v.size else float("nan"), "n": int(v.size),
            "iqr_m": float(np.subtract(*np.percentile(v, [75, 25]))) if v.size else float("nan")}
