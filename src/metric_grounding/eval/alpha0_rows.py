"""alpha'-0 method rows on joined per-frame tables (evaluation side; plan v2.1 Sections 1-4).

A joined frame is a dict of the feature columns plus ``lab_<x>`` (labels) and ``p_<x>`` (predictions of the training
stage). Each method row maps a frame to (a, u, b, y, obstacle) of ``eval/scene_cov.SceneRow``. Used by the evaluation
stage on the target rig and by the training stage on the training rigs' validation scenes (k = 0 zero-shot
calibration, plan Section 2.4).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from metric_grounding.alpha0.training import physical_unit
from metric_grounding.eval import scene_cov as sc

NAN = float("nan")
BASE_ROWS = ("raw", "raw_patch", "road", "gbdt", "bta", "main", "main_b_q50", "main_b_u", "main_b_bta")


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def frame_table(feat: Sequence[dict], labs: Sequence[dict], preds: Sequence[dict]) -> List[dict]:
    """Joined per-frame dicts for frames with status-ok labels and a prediction."""
    L = {(r["group"], r["frame"]): r for r in labs}
    P = {(r["group"], r["frame"]): r for r in preds}
    out = []
    for f in feat:
        k = (f["group"], f["frame"])
        if k not in L or L[k].get("status") != "ok" or k not in P:
            continue
        out.append(join_frame(f, L[k], P[k]))
    return out


def join_frame(feat_row: dict, lab_row: dict, pred_row: dict) -> dict:
    return {**feat_row, **{f"lab_{x}": v for x, v in lab_row.items()}, **{f"p_{x}": v for x, v in pred_row.items()}}


def row_arrays(fr: dict, row: str, bta: str, dmax: float, width: str = "w10") -> Tuple[float, float, float, float, bool]:
    """(a, u, b, y, obstacle) of one frame for one method row."""
    ld = math.log(dmax)
    dh = fnum(fr[f"d_hat_{width}"])
    y_ = fnum(fr[f"lab_d_star_{width}"])
    obstacle = math.isfinite(y_) and y_ <= dmax
    y = math.log(min(y_, dmax)) if math.isfinite(y_) else ld
    empty = not math.isfinite(dh)
    if width == "w10":
        dr = fnum(fr["d_hat_road"])
    else:
        hr = fnum(fr["h_ratio"])
        dr = dh * hr if (math.isfinite(hr) and int(fr["f1_valid"])) else dh
    patch = ld if empty else min(ld, math.log(dh))
    road = ld if empty else min(ld, math.log(dr))
    if row == "raw":
        a = math.inf if empty else math.log(dh)
        return a, 1.0, (NAN if empty else math.log(dh)), y, obstacle
    if row == "raw_patch":
        return patch, 1.0, patch, y, obstacle
    if row == "road":
        return road, 1.0, road, y, obstacle
    if row == "gbdt":
        u = fnum(fr["p_u_gbdt"])
        return road, u, u, y, obstacle
    if row == "bta":
        return road, 1.0, fnum(fr[bta]), y, obstacle
    q50, u = fnum(fr["p_q50"]), fnum(fr["p_u"])
    if row == "main":
        return q50, u, fnum(fr["p_r_hat"]), y, obstacle
    if row == "main_b_q50":
        return q50, u, q50, y, obstacle
    if row == "main_b_u":
        return q50, u, u, y, obstacle
    if row == "main_b_bta":
        return q50, u, fnum(fr[bta]), y, obstacle
    if row.startswith("abl_"):
        ab = row[4:]
        q = fnum(fr[f"p_q50_{ab}"])
        return q, fnum(fr[f"p_u_{ab}"]), q, y, obstacle
    raise ValueError(row)


def scene_key(fr: dict, chunk: int = 0) -> str:
    """Scene unit: rig / physical unit (vKITTI2 variants merged); chunk > 0 (smoke only) cuts pseudo-scenes."""
    key = f"{fr['rig']}/{physical_unit(fr['rig'], fr['group'])}"
    return key if not chunk else f"{key}#{int(fr['index']) // chunk:04d}"


def scenes_for(frames: Sequence[dict], row: str, bta: str, dmax: float, width: str = "w10",
               chunk: int = 0) -> Tuple[List[sc.SceneRow], Dict[str, Dict[str, np.ndarray]]]:
    """Scene rows (sorted by key; scenes without a GT obstacle frame dropped) and per-scene meta arrays
    aligned with them: ``fm_empty`` (the FM corridor was empty at this width)."""
    by: Dict[str, list] = {}
    meta: Dict[str, list] = {}
    for f in frames:
        k = scene_key(f, chunk)
        by.setdefault(k, []).append(row_arrays(f, row, bta, dmax, width))
        meta.setdefault(k, []).append(not math.isfinite(fnum(f[f"d_hat_{width}"])))
    out, m = [], {}
    for g in sorted(by):
        a, u, b, y, o = (np.array(x) for x in zip(*by[g]))
        if o.any():
            out.append(sc.SceneRow(g, o.astype(bool), y, a, u, b))
            m[g] = {"fm_empty": np.array(meta[g], dtype=bool)}
    return out, m


def zero_shot_calibration(scenes: Sequence[sc.SceneRow], alpha: float, beta: float,
                          rates: Sequence[float]) -> List[Dict[str, float]]:
    """k = 0 calibration on all given scenes (training rigs' validation scenes): lambda per form and rate r,
    with the rejection threshold t_r of all their frames."""
    out = []
    if not scenes:
        return out
    b_all = np.concatenate([s.b for s in scenes])
    for r in rates:
        t = sc.reject_threshold(b_all, float(r))
        for form in ("crc", "cov"):
            lam = sc.calibrate_crc(scenes, alpha, t) if form == "crc" else sc.calibrate_cov(scenes, alpha, beta, t)
            out.append({"form": form, "r": float(r), "lambda_train": lam, "t_train": t, "n_scenes": len(scenes)})
    return out


def describe(test: Sequence[sc.SceneRow], meta: Dict[str, Dict[str, np.ndarray]], lam: float, t: float,
             d_max: float, bins: Sequence[float]) -> Dict[str, float]:
    """Plan 4.3: conservativeness median log(d*/d_safe) per d* bin (accepted obstacle frames, finite s), and the
    d_safe distribution on FM-empty-corridor frames (rejected frames count d_safe = 0)."""
    ld = math.log(d_max)
    out: Dict[str, float] = {}
    obs = np.concatenate([s.obstacle for s in test])
    y = np.concatenate([s.y for s in test])
    a = np.concatenate([s.a for s in test])
    u = np.concatenate([s.u for s in test])
    acc = sc.accepted(np.concatenate([s.b for s in test]), t)
    fm_empty = np.concatenate([meta[s.name]["fm_empty"] for s in test])
    lb = sc.log_bound(a, u, lam, ld)
    with np.errstate(invalid="ignore"):
        s_all = np.where(obs, np.where(np.isposinf(a), np.inf, (a - y) / u), np.nan)
    ok = obs & acc & np.isfinite(s_all)
    d = np.exp(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (d >= lo) & (d < hi if hi < bins[-1] else d <= hi)
        key = f"cons_{lo:g}_{hi:g}"
        out[key] = float(np.median(y[m] - lb[m])) if m.any() else NAN
        out[f"n_{lo:g}_{hi:g}"] = int(m.sum())
    ds = np.where(acc, np.exp(np.where(np.isfinite(lb), lb, ld)), 0.0)
    e = fm_empty
    out["fm_empty_n"] = int(e.sum())
    out["fm_empty_gt_obstacle_share"] = float(obs[e].mean()) if e.any() else NAN
    for name, m in (("fm_empty", e), ("fm_empty_gt_obstacle", e & obs), ("fm_empty_gt_empty", e & ~obs)):
        if m.any():
            q = np.percentile(ds[m], [10, 50, 90])
            out.update({f"{name}_d_safe_p10": float(q[0]), f"{name}_d_safe_p50": float(q[1]),
                        f"{name}_d_safe_p90": float(q[2]), f"{name}_reject_rate": float(1.0 - acc[m].mean())})
        else:
            out.update({f"{name}_d_safe_p10": NAN, f"{name}_d_safe_p50": NAN, f"{name}_d_safe_p90": NAN,
                        f"{name}_reject_rate": NAN})
    eo = e & obs                                    # selective: rejected frames are loss 0, stay in the denominator
    out["fm_empty_gt_obstacle_violation_rate"] = float(np.sum(eo & acc & (s_all > lam)) / eo.sum()) if eo.any() else NAN
    return out


def violations(scene: sc.SceneRow, lam: float) -> np.ndarray:
    """Obstacle-frame violation indicator of the bound at lambda (no rejection), for the obstacle frames."""
    return scene.s > lam
