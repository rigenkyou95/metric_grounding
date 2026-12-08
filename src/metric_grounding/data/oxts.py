"""KITTI raw OXTS (GPS/IMU) reader. **Evaluation side only.**

CLAUDE.md Section 6: OXTS is never used inside an estimation method. Allowed users:
evaluation entry points (travelled distance for drift, validation of ``|T/H|``), explicitly
named ``oracle_*`` analyses, and the ``odo_*`` variant (M6), which may read the vehicle speed
only, and only when enabled by ``--odo``. Method entry points forbid the ``oxts`` directory
with the GT guard (``data.sequences.ground_truth_dirs``).

Field order follows ``oxts/dataformat.txt`` of the KITTI raw devkit (30 values per line).
Positions use the devkit's Mercator projection (``latToScale`` / ``latlonToMercator``) with
the scale of the first packet's latitude.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np

from metric_grounding.data.sequences import drive_dir, read_timestamps

PathLike = Union[str, Path]

OXTS_FIELDS = (
    "lat", "lon", "alt", "roll", "pitch", "yaw",
    "vn", "ve", "vf", "vl", "vu",
    "ax", "ay", "az", "af", "al", "au",
    "wx", "wy", "wz", "wf", "wl", "wu",
    "pos_accuracy", "vel_accuracy", "navstat", "numsats", "posmode", "velmode", "orimode",
)
FIELD_INDEX = {name: i for i, name in enumerate(OXTS_FIELDS)}
EARTH_RADIUS_M = 6378137.0  # KITTI devkit value


def read_oxts_file(path: PathLike) -> np.ndarray:
    """One OXTS packet as float64 (30,)."""
    values = Path(path).read_text(encoding="utf-8").split()
    if len(values) != len(OXTS_FIELDS):
        raise ValueError(f"{path}: expected {len(OXTS_FIELDS)} values, got {len(values)}")
    return np.array([float(v) for v in values], dtype=np.float64)


def read_oxts_drive(kitti_raw_root: PathLike, drive: str) -> Tuple[Tuple[str, ...], np.ndarray,
                                                                       np.ndarray]:
    """``(frames, packets (N, 30) float64, timestamps (N,) float64 s)`` of a drive.

    Frames are the contiguous stems 0..N-1 of ``oxts/data``; the timestamp file must have N
    lines.
    """
    d = drive_dir(kitti_raw_root, drive) / "oxts"
    frames = sorted(p.stem for p in (d / "data").glob("*.txt"))
    if frames != [f"{i:010d}" for i in range(len(frames))] or not frames:
        raise ValueError(f"{drive}: OXTS frames missing or not contiguous from 0")
    packets = np.stack([read_oxts_file(d / "data" / f"{f}.txt") for f in frames])
    ts = read_timestamps(d / "timestamps.txt")
    if ts.shape[0] != len(frames):
        raise ValueError(f"{drive}: {ts.shape[0]} OXTS timestamps for {len(frames)} packets")
    return tuple(frames), packets, ts


def field(packets: np.ndarray, name: str) -> np.ndarray:
    return np.asarray(packets, dtype=np.float64)[..., FIELD_INDEX[name]]


def ground_speed(packets: np.ndarray) -> np.ndarray:
    """Speed parallel to the earth surface, ``hypot(vf, vl)`` in m/s (the ``odo_*`` input)."""
    return np.hypot(field(packets, "vf"), field(packets, "vl"))


def distance_from_speed(speed: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Cumulative travelled distance (m) by trapezoidal integration; 0 at the first packet."""
    speed = np.asarray(speed, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if speed.shape != ts.shape or speed.ndim != 1:
        raise ValueError("speed and timestamps must be 1-D arrays of equal length")
    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError("timestamps must be strictly increasing")
    seg = 0.5 * (speed[1:] + speed[:-1]) * dt
    return np.concatenate([[0.0], np.cumsum(seg)])


def mercator_positions(packets: np.ndarray) -> np.ndarray:
    """(N, 3) east/north/up positions in metres (KITTI devkit Mercator, scale of packet 0)."""
    lat, lon, alt = field(packets, "lat"), field(packets, "lon"), field(packets, "alt")
    scale = math.cos(math.radians(float(lat[0])))
    mx = scale * np.radians(lon) * EARTH_RADIUS_M
    my = scale * EARTH_RADIUS_M * np.log(np.tan(np.radians(90.0 + lat) / 2.0))
    return np.stack([mx, my, alt], axis=-1)


def distance_from_positions(packets: np.ndarray, planar: bool = True) -> np.ndarray:
    """Cumulative path length (m) of the Mercator positions; ``planar`` ignores altitude."""
    p = mercator_positions(packets)
    if planar:
        p = p[:, :2]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def summarize_speed(packets: np.ndarray) -> Dict[str, float]:
    s = ground_speed(packets)
    return {"speed_min": float(s.min()), "speed_median": float(np.median(s)),
            "speed_max": float(s.max())}
