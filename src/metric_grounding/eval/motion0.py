"""motion0 (D-A38), evaluation side: LiDAR cells, static labels, control-row errors and the scene statistic.

Everything here reads ground truth and is never imported by the estimation stage.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def cells_from_sparse(idx: np.ndarray, depth: np.ndarray, shape: Sequence[int], road: np.ndarray, fx: float, cx: float,
                      cell_px: int, min_points: int, max_spread: float) -> Tuple[List[dict], List[np.ndarray]]:
    """Cells of one frame that pass the point-count, depth-spread and road rules.

    ``idx`` are flat pixel indices of the LiDAR points, ``road`` is a bool image. Only full ``cell_px`` cells count.
    Returns the cell rows (``row``, ``col``, ``n``, ``z``, ``u``, ``lateral``) and, per cell, the positions of its
    points in ``idx``.
    """
    h, w = int(shape[0]), int(shape[1])
    v, u = np.divmod(np.asarray(idx, dtype=np.int64), w)
    r, c = v // cell_px, u // cell_px
    ok = (r < h // cell_px) & (c < w // cell_px)
    pos = np.flatnonzero(ok)
    key = r[pos] * (w // cell_px) + c[pos]
    order = np.argsort(key, kind="stable")
    pos, key = pos[order], key[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if key.size else np.array([], dtype=int)
    rows, members = [], []
    for s, e in zip(starts, np.r_[starts[1:], key.size]):
        if e - s < min_points:
            continue
        p = pos[s:e]
        d = depth[p].astype(np.float64)
        p10, z, p90 = np.percentile(d, [10, 50, 90])
        if (p90 - p10) / z > max_spread or road[v[p], u[p]].any():
            continue
        um = float(np.median(u[p]))
        rows.append({"row": int(r[p[0]]), "col": int(c[p[0]]), "n": int(p.size), "z": float(z), "u": um,
                     "lateral": abs(um - cx) / fx * float(z)})
        members.append(p)
    return rows, members


def cell_group(z: float, lateral: float, groups: Mapping[str, Mapping]) -> Optional[str]:
    """Name of the group a cell belongs to: closed depth range, half-open lateral range; None if it is in no group."""
    for name, g in groups.items():
        if g["z"][0] <= z <= g["z"][1] and g["lateral"][0] <= lateral < g["lateral"][1]:
            return name
    return None


def cell_error(pred_z: np.ndarray, gt_z: np.ndarray, scale: float) -> float:
    """|exp(m) - 1| with m the median over the cell's points of log(prediction * scale / truth)."""
    m = np.median(np.log(np.asarray(pred_z, dtype=np.float64) * scale / np.asarray(gt_z, dtype=np.float64)))
    return float(abs(np.exp(m) - 1.0))


def oracle_near_scale(pred_z: np.ndarray, gt_z: np.ndarray, z_range: Sequence[float]) -> float:
    """exp(-median(log(prediction / truth))) over the LiDAR points whose true depth lies in ``z_range``."""
    gt = np.asarray(gt_z, dtype=np.float64)
    m = (gt >= z_range[0]) & (gt <= z_range[1])
    if not m.any():
        return float("nan")
    return float(np.exp(-np.median(np.log(np.asarray(pred_z, dtype=np.float64)[m] / gt[m]))))


def backproject(u: np.ndarray, v: np.ndarray, z: np.ndarray, intr: Mapping[str, float]) -> np.ndarray:
    """Camera coordinates of pixel centres (truncated pixel index + 0.5) at depth z."""
    return np.stack([(u + 0.5 - intr["cx"]) / intr["fx"] * z, (v + 0.5 - intr["cy"]) / intr["fy"] * z, z], axis=1)


def points_have_return(points: np.ndarray, viewpoint: np.ndarray, tree, box: Mapping[str, float]) -> np.ndarray:
    """For every point, whether the other sweep (``tree``: cKDTree) has a return in a box around it.

    All coordinates are in one frame with z up. The box axes are the horizontal direction away from ``viewpoint``
    (range), the horizontal direction across it (lateral) and the vertical.
    """
    points = np.asarray(points, dtype=np.float64)
    d = points[:, :2] - np.asarray(viewpoint, dtype=np.float64)[:2]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lat, ver, rng = float(box["lateral"]), float(box["vertical"]), float(box["range"])
    near = tree.query_ball_point(points, float(np.sqrt(lat ** 2 + ver ** 2 + rng ** 2)) + 1e-9)
    out = np.zeros(len(points), dtype=bool)
    for i, cand in enumerate(near):
        if cand:
            q = tree.data[cand] - points[i]
            along, across = q[:, 0] * d[i, 0] + q[:, 1] * d[i, 1], -q[:, 0] * d[i, 1] + q[:, 1] * d[i, 0]
            out[i] = bool(((np.abs(along) <= rng) & (np.abs(across) <= lat) & (np.abs(q[:, 2]) <= ver)).any())
    return out


def is_static(hit: Mapping[int, bool], long_offsets: Sequence[int], min_hits: int) -> bool:
    """Static when at least ``min_hits`` sweeps hit and at least one of them is a long-offset sweep."""
    return sum(bool(x) for x in hit.values()) >= min_hits and any(hit.get(o, False) for o in long_offsets)


def scene_medians(scene: np.ndarray, err: np.ndarray, min_cells: int) -> Dict[str, float]:
    """Median error of every scene with at least ``min_cells`` cells."""
    scene, err = np.asarray(scene), np.asarray(err, dtype=np.float64)
    out = {}
    for s in np.unique(scene):
        e = err[scene == s]
        if e.size >= min_cells:
            out[str(s)] = float(np.median(e))
    return out


def scene_stat(scene: np.ndarray, err: np.ndarray, min_cells: int) -> Tuple[float, int]:
    """Mean over scenes of the scene median error, and the number of scenes that count."""
    m = scene_medians(scene, err, min_cells)
    return (float(np.mean(list(m.values()))) if m else float("nan")), len(m)


def scene_coverage(scene: np.ndarray, covered: np.ndarray, min_cells: int) -> Tuple[float, int]:
    """Mean over scenes (at least ``min_cells`` cells before the coverage filter) of the share of covered cells."""
    scene, covered = np.asarray(scene), np.asarray(covered, dtype=bool)
    v = [covered[scene == s].mean() for s in np.unique(scene) if (scene == s).sum() >= min_cells]
    return (float(np.mean(v)) if v else float("nan")), len(v)
