"""P1b-lite: zoom response alpha and the scale / structure split of baseline B1 (plan ``docs/p1/p1bc_plan.md`` 2).

Pure functions, no ground truth:
- ``sample_frames``: seeded subset, one frame per consecutive time segment of each scene (plan 2.1).
- ``crop_box`` / ``zoom_image`` / ``zoom_intrinsics``: centre crop by a nominal factor s, cubic up-sampling back to
  (H, W), and the exact intrinsics of the zoomed image with the effective factors s_x = W / w_c, s_y = H / h_c and
  pixel-centre alignment (plan 2.2).
- ``zoom_log_ratio``: m_s = median(log D_s - log D_1) inside the crop, after area down-sampling of D_s to the crop size.
- ``fit_alpha``: least squares through the origin, D proportional to s_eff^-alpha.
- ``b1_split``: B1 = median|r|, B1_scale = |median r|, B1_struct = median|r - median r| with r = log D - log D_f;
  B1 uses the same arithmetic as E3 ``flip_stats`` (float64 logs, the same valid mask).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

SEED = 20261208


def sample_frames(groups: Mapping[str, Sequence], k: int, seed: int = SEED) -> Dict[str, List]:
    """One frame per segment: groups sorted by name, frames kept in the given (time) order, split into ``k``
    consecutive segments with ``numpy.array_split``, one uniform draw per segment with a single rng in that order."""
    rng = np.random.default_rng(int(seed))
    out = {}
    for name in sorted(groups):
        frames = list(groups[name])
        if len(frames) < k:
            raise ValueError(f"{name}: {len(frames)} frames < {k} segments")
        picks = []
        for seg in np.array_split(np.arange(len(frames)), k):
            picks.append(frames[int(seg[int(rng.integers(0, seg.size))])])
        out[name] = picks
    return out


def crop_box(h: int, w: int, s: float) -> Dict[str, int]:
    """Centre crop of size (round(H / s), round(W / s)) with top-left corner ((W - w_c) // 2, (H - h_c) // 2)."""
    if s < 1.0:
        raise ValueError("zoom factor must be >= 1")
    hc, wc = int(round(h / s)), int(round(w / s))
    return {"x0": (w - wc) // 2, "y0": (h - hc) // 2, "w_c": wc, "h_c": hc, "W": w, "H": h}


def effective_factors(box: Mapping[str, int]) -> Tuple[float, float, float]:
    sx = box["W"] / box["w_c"]
    sy = box["H"] / box["h_c"]
    return sx, sy, float(np.sqrt(sx * sy))


def zoom_image(img: np.ndarray, box: Mapping[str, int]) -> np.ndarray:
    crop = img[box["y0"]:box["y0"] + box["h_c"], box["x0"]:box["x0"] + box["w_c"]]
    return cv2.resize(np.ascontiguousarray(crop), (box["W"], box["H"]), interpolation=cv2.INTER_CUBIC)


def zoom_intrinsics(intr: Mapping[str, float], box: Mapping[str, int]) -> Dict[str, float]:
    sx, sy, _ = effective_factors(box)
    return {**dict(intr), "fx": sx * float(intr["fx"]), "fy": sy * float(intr["fy"]),
            "cx": (float(intr["cx"]) - box["x0"] + 0.5) * sx - 0.5,
            "cy": (float(intr["cy"]) - box["y0"] + 0.5) * sy - 0.5}


def zoom_log_ratio(d1: np.ndarray, ds: np.ndarray, box: Mapping[str, int]) -> Tuple[float, int]:
    """(median of log D_s - log D_1 inside the crop, pixel count); D_s area-resized to the crop size."""
    small = cv2.resize(np.asarray(ds, dtype=np.float32), (box["w_c"], box["h_c"]), interpolation=cv2.INTER_AREA)
    ref = d1[box["y0"]:box["y0"] + box["h_c"], box["x0"]:box["x0"] + box["w_c"]]
    ok = np.isfinite(small) & (small > 0) & np.isfinite(ref) & (ref > 0)
    if not ok.any():
        return float("nan"), 0
    r = np.log(small[ok].astype(np.float64)) - np.log(ref[ok].astype(np.float64))
    return float(np.median(r)), int(ok.sum())


def fit_alpha(log_s: Sequence[float], m: Sequence[float]) -> float:
    """alpha = -sum(log s_eff * m_s) / sum(log s_eff^2) over the finite m_s (D proportional to s^-alpha)."""
    x = np.asarray(log_s, dtype=np.float64)
    y = np.asarray(m, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any() or not np.any(x[ok] != 0):
        return float("nan")
    return float(-np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2))


def b1_split(d: np.ndarray, d_flip_back: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(d) & (d > 0) & np.isfinite(d_flip_back) & (d_flip_back > 0)
    if not ok.any():
        return {"b1_valid_frac": 0.0, "b1": float("nan"), "b1_scale": float("nan"), "b1_struct": float("nan")}
    r = np.log(d[ok].astype(np.float64)) - np.log(d_flip_back[ok].astype(np.float64))
    med = float(np.median(r))
    return {"b1_valid_frac": float(ok.mean()), "b1": float(np.median(np.abs(r))),
            "b1_scale": abs(med), "b1_struct": float(np.median(np.abs(r - med)))}


def between_scene_share(values: Sequence[float], scenes: Sequence[str]) -> float:
    """Variance of the per-scene means (frame-weighted) / total variance, over finite values."""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(scenes)
    ok = np.isfinite(v)
    v, s = v[ok], s[ok]
    tot = float(np.mean((v - v.mean()) ** 2)) if v.size else float("nan")
    if not v.size or tot == 0:
        return float("nan")
    means = {k: v[s == k].mean() for k in np.unique(s)}
    fitted = np.array([means[k] for k in s])
    return float(np.mean((fitted - v.mean()) ** 2) / tot)
