"""Frame lists of the four alpha'-0 rigs on the method side (plan ``docs/alpha/alpha0_plan.md`` v2.1 Section 5).

Every frame is a dict: rig, group (drive / scene / log / scene_variant), frame (key), index (time order in the
group), split, image (absolute path), K (fx, fy, cx, cy of the original or undistorted image), undistort (AV2
coefficients or None), h_cal, fallback plane (n, c) or the DDAD calibration angles, mask (road-mask path).
KITTI / DDAD: the same inputs as the alpha' pre-check (``alpha_pre_v1``); AV2 / vKITTI2: the tables of
``scripts/run_alpha0_frames.py`` and the road masks of ``scripts/run_alpha0_masks.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..utils.hashing import sha256_file
from .common import completed, read_csv

RIGS = ("kitti", "ddad", "av2", "vkitti2")


def _plane(n, c):
    return np.array([float(x) for x in n], dtype=np.float64), float(c)


def kitti_frames(C: dict, paths: dict, repo: Path, inputs: dict) -> List[dict]:
    from ..data.kitti_calib import load_kitti_calib
    from ..verify.x0_corridor import plane_from_pitch_roll

    R = C["rigs"]["kitti"]
    root, calib, out = Path(paths["kitti_raw_root"]), {}, []
    fb = R["fallback_plane"]
    plane = plane_from_pitch_roll(math.radians(fb["pitch_deg"]), math.radians(fb["roll_deg"]), fb["height_m"])
    for split in ("dev", "retired"):
        sdir = repo / R["seq_inputs"][split]
        completed(sdir)
        ff = sdir / "frames.txt"
        inputs[str(ff)] = sha256_file(ff)
        ids = [ln.strip() for ln in ff.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(ids) != int(R["frames"][split]):
            raise SystemExit(f"{ff}: {len(ids)} frames, expected {R['frames'][split]}")
        ids.sort(key=lambda x: (x.split("/")[0], int(x.split("/")[1])))
        for x in ids:
            drive, fr = x.split("/")
            date = drive[:10]
            if date not in calib:
                calib[date] = load_kitti_calib(root / date).intrinsics()
                p = root / date / "calib_cam_to_cam.txt"
                inputs[str(p)] = sha256_file(p)
            out.append({"rig": "kitti", "group": drive, "frame": fr, "index": int(fr), "split": split,
                        "image": root / date / drive / "image_02" / "data" / f"{fr}.png", "K": calib[date],
                        "undistort": None, "h_cal": float(R["h_cal_m"]), "fallback": plane,
                        "mask": sdir / drive / "masks" / f"{fr}.npz", "mask_kind": "kitti"})
    return out


def ddad_frames(C: dict, paths: dict, repo: Path, inputs: dict) -> List[dict]:
    from ..verify.x0_corridor import plane_from_pitch_roll

    R = C["rigs"]["ddad"]
    fdir, mdir = repo / R["frames_run"], repo / R["road_masks"]
    fman = completed(fdir)
    completed(mdir)
    fsha = sha256_file(fdir / "frames.csv")
    if fman["extra"]["frames_csv_sha256"] != fsha:
        raise SystemExit("DDAD frames.csv changed")
    inputs[str(fdir / "frames.csv")] = fsha
    rows = [r for r in read_csv(fdir / "frames.csv") if r["role"] == "development"]
    rows.sort(key=lambda r: (r["scene"], int(r["time_rank"])))
    root = Path(paths["e3_ddad"]["ddad_root"])
    out = []
    for r in rows:
        fr = f"{int(r['sample_idx']):04d}"
        h = float(r["cam_height_m"])
        out.append({"rig": "ddad", "group": r["scene"], "frame": fr, "index": int(r["time_rank"]), "split": "dev",
                    "image": root / r["image"], "K": {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")},
                    "undistort": None, "h_cal": h,
                    "fallback": plane_from_pitch_roll(math.radians(float(r["cam_pitch_deg"])),
                                                      math.radians(float(r["cam_roll_deg"])), h),
                    "mask": mdir / r["scene"] / f"{fr}.npz", "mask_kind": "bits"})
    if len(out) != int(R["frames"]) or len({r["group"] for r in out}) != int(R["scenes"]):
        raise SystemExit("unexpected DDAD development frames / scenes")
    return out


def table_frames(rig: str, C: dict, paths: dict, frames_run: Path, masks_run: Optional[Path],
                 inputs: dict) -> List[dict]:
    """AV2 / vKITTI2 frames from a completed ``run_alpha0_frames.py`` run."""
    completed(frames_run)
    f = frames_run / f"frames_{rig}.csv"
    inputs[str(f)] = sha256_file(f)
    if rig == "av2":
        root = Path(paths[C["rigs"]["av2"]["data_root_key"]])
    else:
        root = Path(paths[C["rigs"]["vkitti2"]["root_key"]])
    out = []
    for r in read_csv(f):
        und = ({k: float(r[k]) for k in ("k1", "k2", "k3")} if rig == "av2" and C["rigs"]["av2"]["undistort"]
               else None)
        out.append({"rig": rig, "group": r["group"], "frame": r["frame"], "index": int(r["index"]),
                    "split": r["split"], "image": root / r["image"],
                    "K": {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}, "undistort": und,
                    "width": int(r["width"]), "height": int(r["height"]), "h_cal": float(r["h_cal"]),
                    "fallback": _plane((r["fb_nx"], r["fb_ny"], r["fb_nz"]), r["fb_c"]),
                    "mask": (masks_run / "masks" / r["group"] / f"{r['frame']}.npz") if masks_run else None,
                    "mask_kind": "bits"})
    return out


def frames_for(rig: str, C: dict, paths: dict, repo: Path, inputs: dict, frames_run: Optional[Path] = None,
               masks_run: Optional[Path] = None) -> List[dict]:
    if rig == "kitti":
        return kitti_frames(C, paths, repo, inputs)
    if rig == "ddad":
        return ddad_frames(C, paths, repo, inputs)
    if frames_run is None:
        raise SystemExit(f"{rig}: --frames-run is required")
    return table_frames(rig, C, paths, frames_run, masks_run, inputs)


def smoke_subset(frames: List[dict], n_groups: int, groups: Optional[List[str]] = None) -> List[dict]:
    keep = groups or list(dict.fromkeys(r["group"] for r in frames))[:n_groups]
    return [r for r in frames if r["group"] in set(keep)]


def load_mask(fr: dict) -> np.ndarray:
    with np.load(fr["mask"]) as z:
        if fr["mask_kind"] == "kitti":
            return z["road"] > 0
        h, w = (int(x) for x in z["shape"])
        return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def undistort_calib(fr: dict) -> Dict[str, float]:
    return {**fr["K"], **fr["undistort"], "width": fr["width"], "height": fr["height"]}
