"""Centre crops of input images with a fixed aspect ratio (E1-4b crop ablation).

A crop keeps all rows and the central ``round(aspect * H)`` columns, starting at
``x0 = (W - W') // 2``. The intrinsics of the crop are the original ones with
``cx' = cx - x0``; fx, fy and cy are unchanged.
"""

from __future__ import annotations

from typing import Mapping, Tuple


def center_crop_columns(h: int, w: int, aspect: float) -> Tuple[int, int]:
    """Columns ``(x0, x1)`` (x1 exclusive) of the full-height centre crop with ``W'/H = aspect``."""
    if h <= 0 or w <= 0 or not aspect > 0:
        raise ValueError("require positive h, w and aspect")
    cw = int(round(aspect * h))
    if cw > w:
        raise ValueError(f"crop width {cw} exceeds image width {w}")
    x0 = (w - cw) // 2
    return x0, x0 + cw


def crop_intrinsics(intrinsics: Mapping[str, float], x0: int) -> dict:
    """Pinhole intrinsics of a column crop starting at ``x0``."""
    out = dict(intrinsics)
    out["cx"] = float(intrinsics["cx"]) - x0
    return out
