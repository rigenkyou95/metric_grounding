"""LiDAR sweeps, neighbour sweeps and ego poses of the three rigs for the M0 labels (evaluation side only).

``SceneSource`` serves one drive / scene / log. All points are returned in the camera frame of the current frame:
KITTI image_02 (OXTS chain of ``eval/zp_labels``), DDAD CAMERA_01 (scene JSON poses), AV2 ring_front_center at the
paired camera time (``geometry/av2_sync``). Neighbour sweeps come from the original sequence, never from the sampled
frame list. Only LiDAR, calibration, timestamps and poses are opened here; every opened file is hashed.

DDAD sensor position: the released DDAD cloud merges several LiDARs and is expressed in a vehicle frame whose origin
lies on the ROAD, so the LiDAR pose is not a viewpoint. ``ddad_origin`` (camera frame, metres) is an approximation
chosen from visibility consistency (few near / far conflicts along one ray); it is used only for beam angles in the
F1 / F2 rules, never for point positions.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..utils.hashing import sha256_file
from . import x0_eval as xe
from .m0_labels import neighbour_indices


def _apply(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ T[:3, :3].T + T[:3, 3]


class SceneSource:
    def __init__(self, rig: str, group: str, paths: Mapping, dt: Tuple[float, float] = (0.04, 0.16),
                 ddad_origin: Tuple[float, float, float] = (0.0, -0.4, 0.0)):
        self.rig, self.group, self.dt, self.hashes = rig, group, dt, {}
        self.o = np.asarray(ddad_origin, dtype=np.float64)
        getattr(self, f"_init_{rig}")(paths)

    def _h(self, p) -> Path:
        p = Path(p)
        self.hashes[str(p)] = sha256_file(p)
        return p

    # ---------------------------------------------------------------------------------------- KITTI
    def _init_kitti(self, paths):
        from ..data.kitti_calib import load_kitti_calib
        from ..data.oxts import read_oxts_drive
        from ..data.sequences import read_timestamps
        from . import zp_labels as zl
        root, date = Path(paths["kitti_raw_root"]), self.group[:10]
        self.dir = root / date / self.group
        self.calib = load_kitti_calib(root / date)
        for x in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
            self._h(root / date / x)
        iv = root / date / "calib_imu_to_velo.txt"
        iv = self._h(iv if iv.is_file() else paths["zp"]["kitti_imu_to_velo_extra"][date])
        _, packets, _ = read_oxts_drive(root, self.group)
        for p in sorted((self.dir / "oxts" / "data").glob("*.txt")):
            self._h(p)
        self.T = zl.kitti_world_cam2(packets, self.calib, zl.read_imu_to_velo(iv))
        self.t_cam = read_timestamps(self._h(self.dir / "image_02" / "timestamps.txt"))
        self.t_lid = read_timestamps(self._h(self.dir / "velodyne_points" / "timestamps.txt"))
        self.o = xe.kitti_velo_to_cam2(np.zeros((1, 3)), self.calib)[0]

    def _kitti_scan(self, i: int) -> Optional[np.ndarray]:
        from ..data.kitti_raw import load_velodyne_bin
        p = self.dir / "velodyne_points" / "data" / f"{i:010d}.bin"
        return xe.kitti_velo_to_cam2(load_velodyne_bin(self._h(p)), self.calib) if p.is_file() else None

    # ---------------------------------------------------------------------------------------- DDAD
    def _init_ddad(self, paths):
        from ..data.ddad import scene_frames, scene_json_path
        self.dir = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val" / self.group
        self._h(scene_json_path(self.dir))
        self.recs = scene_frames(self.dir)
        t = [datetime.fromisoformat(r.timestamp.rstrip("Z")) for r in self.recs]
        self.t_lid = self.t_cam = np.array([(x - t[0]).total_seconds() for x in t])

    # ---------------------------------------------------------------------------------------- AV2
    def _init_av2(self, paths):
        from ..data import av2_sensor as av
        meta = Path(paths["av2_sensor_train_meta"])
        self.dir = av.lidar_dir(paths["av2_sensor_train_alpha0"], self.group)
        self.ts = av.timestamps(self.dir, ".feather")
        self.t_lid = (self.ts - self.ts[0]) / 1e9
        self.poses = av.load_poses(meta, self.group)
        self.T_ec = av.load_camera_calib(meta, self.group)["T_ego_cam"]
        self._h(meta / self.group / "city_SE3_egovehicle.feather")
        for x in ("intrinsics.feather", "egovehicle_SE3_sensor.feather"):
            self._h(meta / self.group / "calibration" / x)
        e = av._read_feather(meta / self.group / "calibration" / "egovehicle_SE3_sensor.feather")
        e = e[e["sensor_name"] == "up_lidar"].iloc[0]
        self.o = _apply(np.linalg.inv(self.T_ec), np.array([[e["tx_m"], e["ty_m"], e["tz_m"]]], dtype=float))[0]

    def _av2_T(self, at_ns: int) -> np.ndarray:
        from ..geometry import av2_sync as sy
        return sy.interp_pose(*self.poses, int(at_ns))

    # ---------------------------------------------------------------------------------------- interface
    def sweep_index(self, fr: Mapping) -> int:
        if self.rig == "av2":
            i = int(np.searchsorted(self.ts, int(fr["lidar_ts"])))
            if self.ts[i] != int(fr["lidar_ts"]):
                raise ValueError(f"{self.group}: sweep {fr['lidar_ts']} not found")
            return i
        return int(fr["frame"])

    def sweep(self, fr: Mapping, j: int) -> Optional[np.ndarray]:
        """Sweep j of the original sequence in the camera frame of ``fr``; None when the file is missing."""
        if self.rig == "kitti":
            X = self._kitti_scan(j)
            i = self.sweep_index(fr)
            return X if X is None or i == j else _apply(np.linalg.inv(self.T[i]) @ self.T[j], X)
        if self.rig == "ddad":
            from ..data.ddad import load_lidar
            r = self.recs[j]
            return xe.ddad_lidar_to_cam(load_lidar(self._h(self.dir / r.lidar)), r.T_world_lidar,
                                        self.recs[self.sweep_index(fr)].T_world_cam)
        from ..data import av2_sensor as av
        from ..geometry import av2_sync as sy
        return sy.lidar_to_camera(av.load_lidar(self._h(self.dir / f"{self.ts[j]}.feather")), self._av2_T(self.ts[j]),
                                  self._av2_T(int(fr["frame"])), self.T_ec)

    def neighbours(self, fr: Mapping) -> List[np.ndarray]:
        out = [self.sweep(fr, j) for j in neighbour_indices(self.t_lid, self.sweep_index(fr), *self.dt)]
        return [x for x in out if x is not None]

    def origin(self, fr: Mapping) -> np.ndarray:
        """LiDAR viewpoint in the camera frame (AV2: the upper of the two sensors; DDAD: approximation, see above)."""
        return self.o

    def future_xz(self, fr: Mapping, horizon_s: float = 2.0, tol_s: float = 0.05) -> Tuple[np.ndarray, float]:
        """Camera positions (x, z) of the next ``horizon_s`` seconds in the current camera frame and the time span
        actually covered."""
        if self.rig == "av2":
            t0, P, span = int(fr["frame"]), [], 0.0
            for k in range(1, int(round(horizon_s * 10)) + 1):
                try:
                    P.append((self._av2_T(t0 + k * 100_000_000) @ self.T_ec)[:3, 3])
                except ValueError:
                    break
                span = k / 10.0
            T0 = self._av2_T(t0) @ self.T_ec
        else:
            i = self.sweep_index(fr)
            Ts = self.T if self.rig == "kitti" else [r.T_world_cam for r in self.recs]
            dt = self.t_cam - self.t_cam[i]
            j = np.flatnonzero((dt > 0) & (dt <= horizon_s + tol_s))
            P, T0, span = [Ts[k][:3, 3] for k in j], Ts[i], float(dt[j].max()) if j.size else 0.0
        if not len(P):
            return np.zeros((0, 2)), 0.0
        return _apply(np.linalg.inv(T0), np.array(P))[:, [0, 2]], span
