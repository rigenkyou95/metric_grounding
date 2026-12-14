"""GroundTruthGuard lists for E3-DDAD method-side entry points.

Forbidden: DDAD LiDAR (``point_cloud/``), scene JSON (datum / ego poses), segmentation labels,
``ddad.json``, the official ``gt_val`` zip and its folder, the MoGe benchmark DDAD data, and every
evaluation run (``*_ddad_gt*``, ``*_e3_ddad_eval*``) under the outputs root. Same lists as
``scripts/run_e3_ddad_inference.py`` plus the evaluation runs added after it.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

EVAL_RUN_PATTERNS = ("*_ddad_gt*", "*_e3_ddad_eval*", "*_e3_ddad_dev_analysis*", "*_e3_ddad_freeze*",
                     "*_e3_ddad_test_analysis*", "*_oracle_ddad*")


def ddad_guard_lists(paths: dict, outputs_root: Path) -> Tuple[List[Path], List[Path]]:
    e = paths["e3_ddad"]
    root = Path(e["ddad_root"])
    data = root / "ddad_train_val"
    dirs: List[Path] = [root / "official", Path(paths["e2_0"]["moge_eval_data_root"]) / "eval" / "DDAD"]
    files: List[Path] = [root / "ddad.json", Path(e["gt_val_zip"]), Path(e["moge_eval_ddad_zip"])]
    for sc in sorted(data.iterdir()) if data.is_dir() else []:
        if sc.is_dir():
            dirs += [sc / "point_cloud", sc / "semantic_segmentation_2d", sc / "instance_segmentation_2d"]
            files += sorted(sc.glob("scene_*.json"))
    for pat in EVAL_RUN_PATTERNS:
        dirs += [p for p in Path(outputs_root).glob(pat) if p.is_dir()]
    return dirs, files
