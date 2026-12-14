"""R1 analysis helpers (evaluation side; ``docs/r1/r1_ddad_plan.md`` step C).

Pure functions on per-frame arrays, so that ``scripts/run_r1_ddad_analysis.py`` only does I/O:
labels and failure types, committee definitions and scores, AUROC entries (whole set and per
failure type), scene concentration, first-N scene tables and the kill checks T1 / T1' / T2.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from metric_grounding.eval.failure_decomp import TYPE_CODES, failure_types
from metric_grounding.eval.scene_monitor import first_n_split
from metric_grounding.eval.verifier_stats import auroc, auroc_ci

PairGetter = Callable[[str, str, str], np.ndarray]


def label_and_types(m: Mapping[str, np.ndarray], spec: Mapping[str, object], tau_q80: float):
    """``(y, types)`` for one label spec ``{metric: abs_rel|delta1, above: x|tau_q80}`` or ``{..., below: x}``."""
    metric = spec["metric"]
    if "above" in spec:
        thr = float(tau_q80) if spec["above"] == "tau_q80" else float(spec["above"])
        fail = {k: np.asarray(m[f"{metric}_{k}"]) > thr for k in ("raw", "scale", "affine")}
    else:
        thr = float(spec["below"])
        fail = {k: np.asarray(m[f"{metric}_{k}"]) < thr for k in ("raw", "scale", "affine")}
    return fail["raw"], failure_types(fail["raw"], fail["scale"], fail["affine"])


def is_stable(y: np.ndarray, min_frac: float) -> bool:
    p = float(np.mean(y))
    return min_frac <= p <= 1.0 - min_frac


def committees_for(target: str, variants: Sequence[str], arch: Mapping[str, str], frozen_rep: Mapping[str, str],
                   uncal: Sequence[str], dev_mean: Mapping[str, float], ref: str) -> Dict[str, List[str]]:
    own = arch[target]
    frozen = [frozen_rep[a] for a in frozen_rep if a != own]
    out = {"frozen": frozen,
           "uncal": [u for u in uncal if arch[u] != own],
           "all_other": [w for w in variants if arch[w] != own]}
    out["better"] = [w for w in out["all_other"] if dev_mean[w] < dev_mean[target]]
    for a in frozen_rep:
        if a != own:
            out[f"loo_{a}"] = [m for m in frozen if m != frozen_rep[a]]
    if arch[ref] != own:
        out["ref_cal"] = [ref]
    same = [w for w in variants if arch[w] == own and w != target]
    if same:
        out["s7"] = same
    return {k: v for k, v in out.items() if v}


def committee_score(get: PairGetter, target: str, members: Sequence[str], stat: str) -> np.ndarray:
    """Per-frame median over members of the pair statistic; ``scale`` = |signed|. NaN members skipped."""
    if stat == "scale":
        cols = [np.abs(get(target, m, "signed")) for m in members]
    else:
        cols = [get(target, m, stat) for m in members]
    M = np.column_stack(cols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(M, axis=1)


def auc_entry(x: np.ndarray, y: np.ndarray, scenes: np.ndarray, ci: bool, resamples: int, seed: int,
              subset: Optional[np.ndarray] = None) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    sel = np.ones(x.size, bool) if subset is None else np.asarray(subset, bool)
    fin = sel & np.isfinite(x)
    out = {"n": int(fin.sum()), "pos": int(y[fin].sum()), "nan_dropped": int((sel & ~np.isfinite(x)).sum()),
           "auroc": float("nan"), "lo": float("nan"), "hi": float("nan")}
    if out["pos"] == 0 or out["pos"] == out["n"]:
        return out
    if ci:
        c = auroc_ci(x[fin], y[fin], scenes[fin], resamples, seed)
        out.update(auroc=c["estimate"], lo=c["lo"], hi=c["hi"])
    else:
        out["auroc"] = auroc(x[fin], y[fin])
    return out


def type_subsets(y: np.ndarray, types: np.ndarray, global_types: Sequence[str]) -> Dict[str, np.ndarray]:
    """Frames used for per-type AUROC: all negatives plus the positives of one type group."""
    g = np.isin(types, [TYPE_CODES[t] for t in global_types])
    s = types == TYPE_CODES["structure"]
    return {"global": (~y) | (y & g), "structure": (~y) | (y & s)}


def type_counts(types: np.ndarray) -> Dict[str, int]:
    return {k: int((types == c).sum()) for k, c in TYPE_CODES.items() if k != "none"}


def half_mass_scenes(y: np.ndarray, scenes: np.ndarray) -> int:
    """Smallest number of scenes that together hold at least half of the positive frames (0 if none)."""
    y = np.asarray(y, bool)
    if not y.any():
        return 0
    names, counts = np.unique(np.asarray(scenes)[y], return_counts=True)
    c = np.sort(counts)[::-1]
    return int(np.searchsorted(np.cumsum(c), y.sum() / 2.0) + 1)


def scene_groups(scenes: Sequence[str]) -> Dict[str, np.ndarray]:
    """Frame indices per scene in input order (the caller passes frames sorted by scene and time)."""
    out: Dict[str, List[int]] = {}
    for i, s in enumerate(scenes):
        out.setdefault(s, []).append(i)
    return {k: np.asarray(v) for k, v in out.items()}


def first_n_table(score: np.ndarray, y: np.ndarray, groups: Mapping[str, np.ndarray], n: int,
                  fail_frac: float):
    """Per scene: (name, first-N score, remaining labels, scene label). Scenes with <= n frames are skipped."""
    rows = []
    for name, idx in groups.items():
        if idx.size <= n:
            continue
        s, rest = first_n_split(score[idx], y[idx], n)
        rows.append((name, s, rest, bool(rest.mean() >= fail_frac)))
    return rows


def t1_check(rates: Mapping[str, float], below: float) -> Dict[str, object]:
    first = all(r < below for r in rates.values())
    return {"rates_abs015": dict(rates), "all_camera_rows_below": first,
            "triggered": False if not first else "needs the second clause (signals only work on no-camera rows)"}


def t1p_check(cal_best_rate: float, uncal_entries: Mapping[str, Mapping[str, Mapping[str, float]]],
              rate_below: float, auc_min: float, lo_min: float) -> Dict[str, object]:
    """``uncal_entries[label][signal] = {auroc, lo, ...}`` for the best uncalibrated model."""
    a = cal_best_rate < rate_below
    hits = {lab: [s for s, e in ent.items() if e["auroc"] >= auc_min and e["lo"] > lo_min]
            for lab, ent in uncal_entries.items()}
    b = all(len(h) == 0 for h in hits.values())
    return {"a_cal_best_rate": cal_best_rate, "a_holds": a, "b_signals_meeting_bar": hits, "b_holds": b,
            "triggered": bool(a and b)}


def t2_check(rows: Mapping[str, Mapping[str, float]], min_frames: int, delta: float) -> Dict[str, object]:
    """``rows[name] = {n_global, n_structure, auc_global, auc_structure}`` (combination, q80 label)."""
    elig = {k: v for k, v in rows.items() if v["n_global"] >= min_frames and v["n_structure"] >= min_frames}
    diffs = {k: v["auc_global"] - v["auc_structure"] for k, v in elig.items()}
    ok = {k: d for k, d in diffs.items() if math.isfinite(d)}
    if not ok:
        return {"eligible_rows": list(elig), "differences": diffs, "triggered": None, "note": "not evaluable"}
    return {"eligible_rows": list(elig), "differences": diffs, "triggered": all(d < delta for d in ok.values())}
