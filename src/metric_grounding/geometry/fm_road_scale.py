"""Road-plane metric scale for a metric depth foundation model (fm_road_scale_check, D-A16b).

F1 (per frame): road pixels are back-projected with the model's own metric depth,
``X = Z * K^-1 [u, v, 1]``; a plane ``n . X = c`` is fitted with the LMedS rules of M2-McC
(E-A1, :func:`lmeds_plane`); the scale that puts the plane at the known camera height is
``s = H / c``. Corrected depth: ``s * Z``.

F2 (causal): ``exp(median(log s_tau))`` over the valid F1 scales of frames ``tau <= t`` of the
drive (expanding window, no parameter).

Both causal series use ``s = 1`` (raw model) before the first valid plane; F1 holds the last
valid scale on frames without a valid plane. No ground truth is used.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .depth_plane_fit import road_samples
from .plane import pitch_roll_from_normal
from .plane_estimates import frame_seed, lmeds_plane


def estimate_fm_plane_scale(depth: np.ndarray, road_mask: np.ndarray, intr: Mapping[str, float],
                            height: float, min_road_pixels: int, samples: int, seed: int,
                            frame_id: str, stride: int = 1) -> Dict[str, object]:
    """F1 for one frame. ``depth`` is metric camera-Z depth (NaN / <= 0 = invalid)."""
    rays, z, _ = road_samples(depth, road_mask, intr["fx"], intr["fy"], intr["cx"], intr["cy"],
                              stride=stride)
    out: Dict[str, object] = {"n_pixels": int(len(z)), "valid": 0}
    ok = np.isfinite(z) & (z > 0)
    rays, z = rays[ok], z[ok]
    if len(z) < min_road_pixels:
        out["reason"] = "too_few_road_pixels"
        return out
    X = rays * z[:, None]
    res = lmeds_plane(X, frame_seed(seed, frame_id), samples)
    out.update({k: res[k] for k in ("reason",) if k in res})
    for k in ("lmeds_med_sq", "sigma", "inliers"):
        if k in res:
            out[k] = res[k]
    if not res["valid"]:
        return out
    n, c = res["n"], float(res["c"])
    phi, psi = pitch_roll_from_normal(n)
    out.update({"valid": 1, "c": c, "s": float(height / c), "pitch_rad": float(phi),
                "roll_rad": float(psi)})
    return out


def causal_scales(s: Sequence[Optional[float]]) -> Tuple[List[float], List[float]]:
    """F1 (hold) and F2 (expanding median of log s) series from per-frame F1 scales.

    ``s[t]`` is the valid F1 scale of frame t or None. Output at t uses s[0..t] only.
    """
    f1, f2, logs = [], [], []
    last = 1.0
    for v in s:
        if v is not None and math.isfinite(v) and v > 0:
            last = float(v)
            logs.append(math.log(v))
        f1.append(last)
        f2.append(float(math.exp(np.median(logs))) if logs else 1.0)
    return f1, f2
