"""GroundTruthGuard lists for the P1 pilot (D-A26) method-side entry points on DDAD.

The E3 lists (``data.ddad_guard.ddad_guard_lists``) plus every R1 run directory (``*_r1_ddad_*``: its
decomposition and analysis contain ground-truth quantities) and every P1 analysis run.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from metric_grounding.data.ddad_guard import ddad_guard_lists

P1_EXTRA_RUN_PATTERNS = ("*_r1_ddad_*", "*_p1a_temporal_analysis*")


def p1_ddad_guard_lists(paths: dict, outputs_root: Path) -> Tuple[List[Path], List[Path]]:
    dirs, files = ddad_guard_lists(paths, outputs_root)
    for pat in P1_EXTRA_RUN_PATTERNS:
        dirs += [p for p in Path(outputs_root).glob(pat) if p.is_dir()]
    return dirs, files
