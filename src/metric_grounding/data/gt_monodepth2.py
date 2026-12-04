"""``monodepth2`` LiDAR ground truth: the standard Eigen-split GT generation.

Port of ``generate_depth_map(calib_dir, velo_filename, cam=2, vel_depth=True)`` from
monodepth2 ``kitti_utils.py`` (SHA256 f149bd94...b03c), as called by ``export_gt_depth.py
--split eigen`` (SHA256 1567cb13...2f3c), followed by its ``.astype(np.float32)``.
Behaviour reproduced exactly, including the parts that differ from ``legacy_v1``:

- depth is the Velodyne **x** coordinate (``vel_depth=True``), not camera Z;
- points with ``x >= 0`` are kept (no test on the camera-frame depth);
- projection ``P_rect_02 @ R_rect_00 @ [R|T]``, composed first, then applied to the
  homogeneous points (reflectance replaced by 1);
- pixel = ``round(u) - 1``, ``round(v) - 1`` (numpy round-half-to-even), kept if inside
  the image; the image size is ``S_rect_02`` from the calibration, not the PNG;
- all points are written by fancy indexing (last write wins), then every group of points
  sharing a linear index ``row * (W - 1) + col - 1`` (monodepth2 ``sub2ind``; the ``W - 1``
  is a quirk of the original and also merges pixel ``(r, W-1)`` with ``(r+1, 0)``) writes the
  group minimum at the pixel of its first point;
- negative depths are set to 0; the float64 map is cast to float32.

Evaluation-side code: it reads LiDAR and must never be used inside an estimation method.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np

from metric_grounding.data.kitti_calib import KittiCalib, read_calib_file

PathLike = Union[str, Path]


def rect_image_size(date_dir: PathLike, cam: int = 2) -> Tuple[int, int]:
    """(height, width) of the rectified image from ``S_rect_0<cam>`` in calib_cam_to_cam."""
    cam2cam = read_calib_file(Path(date_dir) / "calib_cam_to_cam.txt")
    s = cam2cam[f"S_rect_0{cam}"]
    h, w = s[::-1].astype(np.int32)
    return int(h), int(w)


def project_velodyne_monodepth2(points: np.ndarray, calib: KittiCalib,
                                im_shape: Tuple[int, int]) -> np.ndarray:
    """float32 (H, W) depth map (Velodyne x, metres; 0 = no point) as in monodepth2."""
    if points.ndim != 2 or points.shape[1] != 4 or points.dtype != np.float32:
        raise ValueError("expected float32 Velodyne points of shape (N, 4)")
    h, w = int(im_shape[0]), int(im_shape[1])

    p_velo2im = np.dot(np.dot(calib.P_rect_02, calib.R_rect_00_h), calib.Tr_velo_to_cam_h)

    velo = points.copy()
    velo[:, 3] = 1.0  # homogeneous, as load_velodyne_points
    velo = velo[velo[:, 0] >= 0, :]

    pts = np.dot(p_velo2im, velo.T).T
    pts[:, :2] = pts[:, :2] / pts[:, 2][..., np.newaxis]
    pts[:, 2] = velo[:, 0]

    pts[:, 0] = np.round(pts[:, 0]) - 1
    pts[:, 1] = np.round(pts[:, 1]) - 1
    keep = (pts[:, 0] >= 0) & (pts[:, 1] >= 0) & (pts[:, 0] < w) & (pts[:, 1] < h)
    pts = pts[keep, :]

    depth = np.zeros((h, w))
    cols = pts[:, 0].astype(int)
    rows = pts[:, 1].astype(int)
    depth[rows, cols] = pts[:, 2]

    # Duplicates under monodepth2's sub2ind: the group minimum goes to the first point's pixel.
    inds = pts[:, 1] * (w - 1) + pts[:, 0] - 1
    _, first, inverse, counts = np.unique(inds, return_index=True, return_inverse=True,
                                          return_counts=True)
    group_min = np.full(first.shape, np.inf)
    np.minimum.at(group_min, inverse, pts[:, 2])
    dup = counts > 1
    depth[rows[first[dup]], cols[first[dup]]] = group_min[dup]

    depth[depth < 0] = 0
    return depth.astype(np.float32)
