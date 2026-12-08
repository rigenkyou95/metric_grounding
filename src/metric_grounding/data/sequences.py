"""KITTI raw drives as image sequences (Blueprint A, protocol ``kitti_seq_v1``).

A drive is the sorted list of its ``image_02`` frames (all frames, also those without a
Velodyne scan: causal methods run through them, CLAUDE.md Section 6.1). Image timestamps come
from ``image_02/timestamps.txt``, one line per frame in frame order.

Method-side code may use :func:`list_drive_frames` (it opens only ``image_02/timestamps.txt``
and lists the image directory). Velodyne presence is looked up only on request
(``with_velodyne=True``), which evaluation code uses. :func:`ground_truth_dirs` gives the
directories a method entry point must forbid with ``utils.gt_guard.GroundTruthGuard``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from metric_grounding.utils.hashing import sha256_lines

PathLike = Union[str, Path]


def drive_dir(kitti_raw_root: PathLike, drive: str) -> Path:
    """``<root>/<date>/<drive>`` for a drive name such as 2011_09_26_drive_0005_sync."""
    if len(drive) < 10 or not drive.endswith("_sync"):
        raise ValueError(f"not a KITTI raw sync drive name: {drive!r}")
    return Path(kitti_raw_root) / drive[:10] / drive


def parse_kitti_timestamp(line: str) -> float:
    """Seconds since the Unix epoch (UTC assumed) of ``YYYY-MM-DD HH:MM:SS.fffffffff``.

    The fraction has up to 9 digits; it is parsed as an integer number of nanoseconds and
    added to the whole seconds, so no digit is lost before the final float64 conversion
    (float64 resolves about 0.2 microseconds at 1.3e9 s, far below the 10 Hz frame period).
    """
    s = line.strip()
    whole, _, frac = s.partition(".")
    t = _dt.datetime.strptime(whole, "%Y-%m-%d %H:%M:%S").replace(tzinfo=_dt.timezone.utc)
    if frac and not frac.isdigit():
        raise ValueError(f"malformed timestamp {line!r}")
    ns = int((frac + "000000000")[:9]) if frac else 0
    return float(int(t.timestamp())) + ns * 1e-9


def read_timestamps(path: PathLike) -> np.ndarray:
    """float64 seconds since the epoch, one per non-empty line."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return np.array([parse_kitti_timestamp(l) for l in lines], dtype=np.float64)


@dataclass(frozen=True)
class DriveFrames:
    drive: str
    date: str
    frames: Tuple[str, ...]                  # 10-digit stems, sorted
    timestamps: np.ndarray = field(repr=False)  # float64 seconds since epoch, per frame
    has_velodyne: Optional[Tuple[bool, ...]] = None  # None unless requested

    def __len__(self) -> int:
        return len(self.frames)

    def frame_ids(self) -> List[str]:
        return [f"{self.drive}/{f}" for f in self.frames]

    def frames_sha256(self) -> str:
        """``sha256_lines`` of ``<drive>/<frame>`` over all frames in order."""
        return sha256_lines(self.frame_ids())

    def velodyne_frames(self) -> List[str]:
        if self.has_velodyne is None:
            raise RuntimeError("Velodyne presence was not loaded (with_velodyne=False)")
        return [f for f, v in zip(self.frames, self.has_velodyne) if v]

    def velodyne_frames_sha256(self) -> str:
        return sha256_lines(f"{self.drive}/{f}" for f in self.velodyne_frames())


def list_drive_frames(kitti_raw_root: PathLike, drive: str, camera: str = "image_02",
                      with_velodyne: bool = False) -> DriveFrames:
    """All frames of ``camera`` in a drive, with timestamps.

    Frame stems must be the contiguous indices 0..N-1 (KITTI raw sync drives), and the
    timestamp file must have exactly N lines; otherwise a ``ValueError`` is raised.
    """
    d = drive_dir(kitti_raw_root, drive)
    image_dir = d / camera / "data"
    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)
    frames = sorted(p.stem for p in image_dir.glob("*.png"))
    if not frames:
        raise RuntimeError(f"no images in {image_dir}")
    expected = [f"{i:010d}" for i in range(len(frames))]
    if frames != expected:
        raise ValueError(f"{drive}: {camera} frames are not contiguous from 0")
    ts = read_timestamps(d / camera / "timestamps.txt")
    if ts.shape[0] != len(frames):
        raise ValueError(f"{drive}: {ts.shape[0]} timestamps for {len(frames)} frames")
    has_velo = None
    if with_velodyne:
        velo_dir = d / "velodyne_points" / "data"
        scans = {p.stem for p in velo_dir.glob("*.bin")} if velo_dir.is_dir() else set()
        extra = scans - set(frames)
        if extra:
            raise ValueError(f"{drive}: Velodyne scans without image: {sorted(extra)[:5]}")
        has_velo = tuple(f in scans for f in frames)
    return DriveFrames(drive=drive, date=drive[:10], frames=tuple(frames), timestamps=ts,
                       has_velodyne=has_velo)


def causal_pairs(n_frames: int, gap: int) -> List[Tuple[int, int]]:
    """Frame-index pairs ``(t - gap, t)`` for ``t = gap .. n_frames - 1`` (past frame first).

    Only past frames are paired with frame t, so a method that uses these pairs at frame t
    sees frames <= t only.
    """
    if gap < 1:
        raise ValueError("gap must be >= 1")
    return [(t - gap, t) for t in range(gap, n_frames)]


def pair_time_deltas(frames: DriveFrames, pairs: Sequence[Tuple[int, int]]) -> np.ndarray:
    """``timestamp[t] - timestamp[s]`` for each pair ``(s, t)``, float64 seconds."""
    idx = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return frames.timestamps[idx[:, 1]] - frames.timestamps[idx[:, 0]]


def ground_truth_dirs(kitti_raw_root: PathLike, drive: str,
                      include_oxts: bool = True) -> List[Path]:
    """Directories of a drive that a method entry point must not open.

    Velodyne always; OXTS unless the caller is the explicitly enabled ``odo_*`` variant
    (CLAUDE.md Section 6), which passes ``include_oxts=False`` and then reads only the speed
    through ``data/oxts.py``.
    """
    d = drive_dir(kitti_raw_root, drive)
    dirs = [d / "velodyne_points"]
    if include_oxts:
        dirs.append(d / "oxts")
    return dirs


# ---------------------------------------------------------------- protocol helpers

def protocol_drives(protocol: Dict, split: str) -> List[str]:
    """Drive names of ``split`` ("test" or "dev") in a ``kitti_seq_v1`` protocol dict."""
    splits = protocol["splits"]
    if split not in splits:
        raise KeyError(f"split {split!r} not in protocol (have {sorted(splits)})")
    drives = list(splits[split]["drives"])
    if len(set(drives)) != len(drives):
        raise ValueError(f"duplicate drives in split {split!r}")
    return drives


def check_disjoint_splits(protocol: Dict) -> None:
    """Raise if a drive is in more than one split."""
    seen: Dict[str, str] = {}
    for name in protocol["splits"]:
        for d in protocol_drives(protocol, name):
            if d in seen:
                raise ValueError(f"{d} is in both {seen[d]!r} and {name!r}")
            seen[d] = name
