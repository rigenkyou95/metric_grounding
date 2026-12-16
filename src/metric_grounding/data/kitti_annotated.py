"""KITTI official annotated depth (``data_depth_annotated.zip``; evaluation side only).

Members: ``{train|val}/<drive>/proj_depth/groundtruth/image_02/<frame>.png``, 16-bit PNG, depth in metres =
value / 256, value 0 = no depth. The first and last 5 frames of every drive have no annotation.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np

PathLike = Union[str, Path]
MEMBER = "{split}/{drive}/proj_depth/groundtruth/image_02/{frame}.png"


def decode_depth_png(data: bytes) -> np.ndarray:
    """Depth (float32, metres; 0 = invalid) from the bytes of one annotated PNG."""
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16 or img.ndim != 2:
        raise ValueError("expected a single-channel 16-bit PNG")
    return img.astype(np.float32) / 256.0


class AnnotatedDepth:
    """Reader of the annotated depth zip; ``depth(drive, frame)`` is None where no annotation exists."""

    def __init__(self, zip_path: PathLike):
        self.path = Path(zip_path)
        self._zip = zipfile.ZipFile(self.path)
        self.split: Dict[str, str] = {}
        for n in self._zip.namelist():
            parts = n.split("/")
            if len(parts) == 6 and parts[2] == "proj_depth" and parts[3] == "groundtruth" and parts[4] == "image_02":
                self.split.setdefault(parts[1], parts[0])
        self._names = set(self._zip.namelist())

    def member(self, drive: str, frame: str) -> Optional[str]:
        s = self.split.get(drive)
        if s is None:
            return None
        m = MEMBER.format(split=s, drive=drive, frame=frame)
        return m if m in self._names else None

    def read_bytes(self, drive: str, frame: str) -> Optional[bytes]:
        m = self.member(drive, frame)
        return None if m is None else self._zip.read(m)

    def depth(self, drive: str, frame: str) -> Optional[np.ndarray]:
        b = self.read_bytes(drive, frame)
        return None if b is None else decode_depth_png(b)

    def close(self) -> None:
        self._zip.close()
