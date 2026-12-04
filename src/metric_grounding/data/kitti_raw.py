"""KITTI raw file access: Velodyne scans, image sizes, image/scan matching.

Frame matching follows the legacy ``collect_matched_files``
(kitti_lidar_to_depth.py L208-238): image and scan are paired by filename stem, and frames
without a scan are skipped (e.g. 4 frames of 2011_09_26_drive_0009_sync).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def load_velodyne_bin(path: PathLike) -> np.ndarray:
    """Velodyne scan as float32 (N, 4): x, y, z, reflectance."""
    points = np.fromfile(path, dtype=np.float32)
    if points.size % 4 != 0:
        raise ValueError(f"invalid Velodyne file size: {path}")
    return points.reshape(-1, 4)


def png_size(path: PathLike) -> Tuple[int, int]:
    """(height, width) of a PNG from its IHDR chunk, without decoding the image."""
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != _PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise ValueError(f"not a PNG file: {path}")
    width, height = struct.unpack(">II", head[16:24])
    return int(height), int(width)


def drive_dirs(kitti_raw_root: PathLike, sequence: str) -> Tuple[Path, Path]:
    """(date_dir, drive_dir) for a sequence name such as 2011_09_26_drive_0005_sync."""
    date = sequence[:10]
    date_dir = Path(kitti_raw_root) / date
    return date_dir, date_dir / sequence


def matched_frames(drive_dir: PathLike, camera: str = "image_02") -> List[str]:
    """Sorted stems that have both ``<camera>/data/<stem>.png`` and a Velodyne scan."""
    drive_dir = Path(drive_dir)
    image_dir = drive_dir / camera / "data"
    velo_dir = drive_dir / "velodyne_points" / "data"
    for d in (image_dir, velo_dir):
        if not d.is_dir():
            raise FileNotFoundError(d)
    images = {p.stem for p in image_dir.glob("*.png")}
    scans = {p.stem for p in velo_dir.glob("*.bin")}
    stems = sorted(images & scans)
    if not stems:
        raise RuntimeError(f"no matched image/Velodyne frames in {drive_dir}")
    return stems
