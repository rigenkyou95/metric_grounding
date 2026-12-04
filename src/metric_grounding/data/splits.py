"""KITTI split files in the monodepth2 format: ``<date>/<drive> <frame index> <side>``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Union

PathLike = Union[str, Path]


@dataclass(frozen=True)
class SplitEntry:
    index: int          # line number (0-based) = position in gt_depths.npz
    date: str           # 2011_09_26
    drive: str          # 2011_09_26_drive_0009_sync
    frame: str          # 10-digit stem, e.g. 0000000016
    side: str           # "l" (image_02) or "r" (image_03)


def read_split_file(path: PathLike) -> List[SplitEntry]:
    entries = []
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, line in enumerate(lines):
        folder, frame, side = line.split()
        date, drive = folder.split("/")
        if not drive.startswith(date) or side not in ("l", "r"):
            raise ValueError(f"malformed split line {i}: {line!r}")
        entries.append(SplitEntry(i, date, drive, f"{int(frame):010d}", side))
    return entries


def select_subset(entries: Sequence[SplitEntry], exclude_drives: Sequence[str]) -> List[SplitEntry]:
    """Entries whose drive is not excluded (order and ``index`` preserved)."""
    excluded = set(exclude_drives)
    unknown = excluded - {e.drive for e in entries}
    if unknown:
        raise ValueError(f"excluded drives not in the split: {sorted(unknown)}")
    return [e for e in entries if e.drive not in excluded]
