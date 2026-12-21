"""GT guard lists of the alpha'-0 method-side entry points (plan ``docs/alpha/alpha0_plan.md`` v2.1, CLAUDE.md
Section 6 / D-A34.1).

The Zp strict lists (``data/zp_guard.py``: DDAD and KITTI ground truth, every other run under ``outputs/``) plus:
AV2 LiDAR sweeps of the sampled logs, the AV2 annotations and ego poses of all train logs; the vKITTI2 depth tree, the
depth tar and the evaluation-only text files (object poses, boxes, info, colours).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

from .vkitti2 import ALPHA0_EVAL_ONLY
from .zp_guard import zp_guard_lists


def alpha0_guard_lists(paths: dict, outputs_root: Path, keep: Iterable[Path]) -> Tuple[List[str], List[str]]:
    dirs, files = zp_guard_lists(paths, outputs_root, keep)
    data = Path(paths["av2_sensor_train_alpha0"])
    for lg in sorted(data.iterdir()) if data.is_dir() else []:
        dirs.append(str(lg / "sensors" / "lidar"))
    meta = Path(paths["av2_sensor_train_meta"])
    for lg in sorted(meta.iterdir()) if meta.is_dir() else []:
        if lg.is_dir():
            files += [str(lg / "annotations.feather"), str(lg / "city_SE3_egovehicle.feather")]
    vk = Path(paths["vkitti2_root"])
    dirs.append(str(vk / "depth"))
    files.append(str(vk / "download" / "vkitti_2.0.3_depth.tar"))
    tg = vk / "textgt"
    for sc in sorted(tg.iterdir()) if tg.is_dir() else []:
        for var in sorted(sc.iterdir()) if sc.is_dir() else []:
            files += [str(var / f) for f in ALPHA0_EVAL_ONLY]
    return dirs, files
