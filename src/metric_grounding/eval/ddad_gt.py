"""E3-DDAD evaluation side: sparse LiDAR depth storage and the E3D-1 check against official gt_val.

E3D-1 rule (decision D-A21.7): per frame, the valid-pixel sets agree on >= 99.9 % of all pixels of
the frame, and max |depth difference| on pixels valid in both is <= 1 cm. The official maps are
16-bit PNG with depth * 256 (TRI-ML/DDAD ``evaluation/semantic_evaluation.py`` L215), so they are
quantised to 1/256 m. Stricter descriptive numbers are reported too (Jaccard of the valid sets,
fraction of official pixels that we also have).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

PNG_SCALE = 256.0


def to_sparse(depth: np.ndarray) -> Dict[str, np.ndarray]:
    flat = depth.reshape(-1)
    idx = np.flatnonzero(flat > 0).astype(np.int32)
    return {"idx": idx, "depth": flat[idx].astype(np.float32), "shape": np.array(depth.shape, np.int32)}


def from_sparse(sp: Dict[str, np.ndarray]) -> np.ndarray:
    h, w = (int(x) for x in sp["shape"])
    out = np.zeros(h * w, dtype=np.float32)
    out[sp["idx"]] = sp["depth"]
    return out.reshape(h, w)


def compare_with_official(ours: np.ndarray, official_png: np.ndarray) -> Dict[str, float]:
    """Compare our float depth map with an official uint16 gt_val map (same shape)."""
    if ours.shape != official_png.shape:
        raise ValueError(f"shape {ours.shape} != {official_png.shape}")
    off = official_png.astype(np.float64) / PNG_SCALE
    a, b = ours > 0, official_png > 0
    both = a & b
    diff = np.abs(ours[both].astype(np.float64) - off[both])
    union = int((a | b).sum())
    return {
        "n_ours": int(a.sum()), "n_official": int(b.sum()), "n_both": int(both.sum()),
        "validity_agree_frac": float((a == b).mean()),
        "jaccard": float(both.sum() / union) if union else 1.0,
        "official_covered_frac": float(both.sum() / b.sum()) if b.any() else 1.0,
        "max_abs_diff_m": float(diff.max()) if diff.size else 0.0,
        "p99_abs_diff_m": float(np.percentile(diff, 99)) if diff.size else 0.0,
    }


def e3d1_pass(stats: Dict[str, float], agree_min: float = 0.999, max_diff_m: float = 0.01) -> bool:
    return stats["validity_agree_frac"] >= agree_min and stats["max_abs_diff_m"] <= max_diff_m
