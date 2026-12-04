"""Sparse LiDAR ground truth exactly as the legacy pipeline produced it (``legacy_v1``).

Port of ``project_velodyne_to_image`` (highway_perception_v2/scripts/kitti/
kitti_lidar_to_depth.py L107-181, SHA256 4b41e293...f44ac). Choices that differ from the
standard Eigen-benchmark ground truth (monodepth2), kept on purpose for Phase 0:

1. pixel = ``np.round(u)``, ``np.round(v)`` (round half to even), **no -1 offset**;
2. stored depth = Z in the **rectified cam0** frame (``R_rect_00 @ Tr_velo_to_cam @ p``),
   not the third component after ``P_rect_02`` (which adds ``P_rect_02[2, 3]``, ~2.7 mm);
3. forward filters: Velodyne ``x > 0``, then rectified ``Z > 0``, finite Z, pixel inside;
4. several points in one pixel: the nearest wins (sort far-to-near, then one fancy-index
   assignment; relies on numpy's last-write-wins for repeated indices, as the legacy code);
5. float32 input points -> float64 for all transforms -> depth map stored as float32.
"""

from __future__ import annotations

import numpy as np

from metric_grounding.data.kitti_calib import KittiCalib


def project_velodyne_legacy_v1(points_velo: np.ndarray, calib: KittiCalib,
                               img_h: int, img_w: int) -> np.ndarray:
    """Sparse depth map (float32, metres, 0 = no point) on image_02."""
    depth = np.zeros((img_h, img_w), dtype=np.float32)
    if points_velo.shape[0] == 0:
        return depth

    points_velo = points_velo[points_velo[:, 0] > 0]
    if points_velo.shape[0] == 0:
        return depth

    pts_h = np.ones((points_velo.shape[0], 4), dtype=np.float64)
    pts_h[:, :3] = points_velo[:, :3].astype(np.float64)

    pts_cam = (calib.R_rect_00_h @ calib.Tr_velo_to_cam_h @ pts_h.T).T
    z = pts_cam[:, 2]
    valid_z = z > 0
    pts_cam = pts_cam[valid_z]
    z = z[valid_z]
    if pts_cam.shape[0] == 0:
        return depth

    pts_img_h = (calib.P_rect_02 @ pts_cam.T).T
    u = pts_img_h[:, 0] / pts_img_h[:, 2]
    v = pts_img_h[:, 1] / pts_img_h[:, 2]
    u_round = np.round(u).astype(np.int32)
    v_round = np.round(v).astype(np.int32)

    valid = ((u_round >= 0) & (u_round < img_w) &
             (v_round >= 0) & (v_round < img_h) & np.isfinite(z))
    u_round = u_round[valid]
    v_round = v_round[valid]
    z = z[valid]
    if len(z) == 0:
        return depth

    order = np.argsort(z)[::-1]  # far first; near points overwrite them
    depth[v_round[order], u_round[order]] = z[order].astype(np.float32)
    return depth
