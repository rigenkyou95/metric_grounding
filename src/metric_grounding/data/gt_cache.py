"""Sparse storage of LiDAR depth maps (GT cache, Blueprint A plan Section 4.4).

Evaluation-side data: a method must never open these files (GT guard).

One ``.npz`` per drive and projection holds every frame's non-zero pixels in row-major order:

- ``frames``: (F,) unicode frame stems; ``shape``: (2,) int64 image (H, W);
- ``offsets``: (F + 1,) int64, frame i owns entries ``offsets[i]:offsets[i+1]``;
- ``rows``, ``cols``: uint16 pixel coordinates; ``depth``: float32 metres (> 0).

:func:`dense` rebuilds the exact float32 map (zeros elsewhere), so a cached map is bitwise
identical to the projection it came from as long as that projection has no negative values
(both monodepth2 and legacy_v1 maps are >= 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]


def to_sparse(depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, cols, values)`` of the non-zero pixels of a float32 map, row-major."""
    if depth.dtype != np.float32 or depth.ndim != 2:
        raise ValueError("expected a 2-D float32 depth map")
    if depth.shape[0] > 65535 or depth.shape[1] > 65535:
        raise ValueError("image too large for uint16 coordinates")
    if np.any(depth < 0) or not np.all(np.isfinite(depth)):
        raise ValueError("depth map has negative or non-finite values")
    r, c = np.nonzero(depth)
    return r.astype(np.uint16), c.astype(np.uint16), depth[r, c]


def save_sparse_maps(path: PathLike, frames: Sequence[str], maps: Sequence[np.ndarray]) -> None:
    """Write maps (all the same shape) to a new ``.npz``; refuses to overwrite."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if len(frames) != len(maps) or not maps:
        raise ValueError("need one map per frame and at least one frame")
    shape = maps[0].shape
    rows, cols, vals, offsets = [], [], [], [0]
    for m in maps:
        if m.shape != shape:
            raise ValueError("all maps must have the same shape")
        r, c, v = to_sparse(m)
        rows.append(r)
        cols.append(c)
        vals.append(v)
        offsets.append(offsets[-1] + len(v))
    with open(path, "xb") as f:
        np.savez(f, frames=np.array(list(frames)), shape=np.array(shape, dtype=np.int64),
                 offsets=np.array(offsets, dtype=np.int64), rows=np.concatenate(rows),
                 cols=np.concatenate(cols), depth=np.concatenate(vals))


@dataclass
class SparseMaps:
    frames: List[str]
    shape: Tuple[int, int]
    offsets: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    depth: np.ndarray

    def __post_init__(self):
        self._index: Dict[str, int] = {f: i for i, f in enumerate(self.frames)}
        if len(self._index) != len(self.frames):
            raise ValueError("duplicate frames in GT cache")

    def __contains__(self, frame: str) -> bool:
        return frame in self._index

    def dense(self, frame: str) -> np.ndarray:
        i = self._index[frame]
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        out = np.zeros(self.shape, dtype=np.float32)
        out[self.rows[a:b].astype(np.int64), self.cols[a:b].astype(np.int64)] = self.depth[a:b]
        return out


def load_sparse_maps(path: PathLike) -> SparseMaps:
    with np.load(path, allow_pickle=False) as z:
        return SparseMaps(frames=[str(f) for f in z["frames"]],
                          shape=tuple(int(s) for s in z["shape"]), offsets=z["offsets"],
                          rows=z["rows"], cols=z["cols"], depth=z["depth"])
