"""GT guard lists of the Zp method-side entry points (plan ``docs/z/zp_plan.md`` v2, D-A30).

Strict list, the same for both datasets (as ``scripts/run_x0_signals.py``): ``ddad_guard_lists`` (LiDAR, scene JSON /
poses, ddad.json, official GT, DDAD evaluation runs); ``velodyne_points`` and ``oxts`` of every drive under
``kitti_raw_root``; the KITTI annotated depth zip, monodepth2 ``gt_depths.npz``, the legacy result / cache
directories and ``zp.kitti_imu_to_velo_extra``; every entry of ``outputs/`` except the ones in ``keep`` (the run's own
directory and its declared method-side inputs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

from .ddad_guard import ddad_guard_lists


def zp_guard_lists(paths: dict, outputs_root: Path, keep: Iterable[Path]) -> Tuple[List[str], List[str]]:
    """Forbidden (dirs, files) as strings."""
    out_root = Path(outputs_root)
    dirs, files = ddad_guard_lists(paths, out_root)
    dirs, files = list(dirs), list(files)
    kr = Path(paths["kitti_raw_root"])
    for date in sorted(kr.iterdir()) if kr.is_dir() else []:
        for drive in sorted(date.iterdir()) if date.is_dir() else []:
            if drive.is_dir():
                dirs += [drive / "velodyne_points", drive / "oxts"]
    leg = paths["legacy"]
    dirs += [Path(leg["cached_gt_depth"]), Path(leg["cached_relative_depth"]), Path(leg["reference_primary"])]
    dirs += [Path(x) for x in leg["reference_secondary"].values()]
    dirs += [Path(x) for x in leg["cached_dav2_metric"].values()]
    dirs += [Path(x) for x in paths.get("legacy_fm_predictions", {}).values()]
    files += [Path(paths["e2_0"]["kitti_depth_annotated_zip"]), Path(paths["monodepth2"]["eigen_gt_depths"])]
    files += [Path(x) for x in paths["zp"]["kitti_imu_to_velo_extra"].values()]
    keep_set = {Path(k).resolve() for k in keep}
    for p in sorted(out_root.iterdir()) if out_root.is_dir() else []:      # every other run under outputs/
        if p.resolve() not in keep_set:
            (dirs if p.is_dir() else files).append(p)
    return [str(x) for x in dirs], [str(x) for x in files]
