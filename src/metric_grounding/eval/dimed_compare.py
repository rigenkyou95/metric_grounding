"""Compare DIMED-format per-image results (arXiv 2611.20518) with a reference (E2-0).

A DIMED record has ``filename``, ``metric_scale`` (s* = median(gt / pred)), ``depth_metric``
{rel, delta1, ...} and ``n_pix``. The dataset summary follows DIMED ``eval_depth.py::_summary``:
bias = mean ln(1 / s*), dispersion = population std of ln(1 / s*), abs_err = mean |ln s*|,
delta1 / rel = means over images, fail_rate = share of images with metric delta1 < 0.5.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

SUMMARY_KEYS = ("delta1", "rel", "bias", "dispersion", "abs_err")


def read_jsonl(path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(records: Sequence[Mapping]) -> Dict[str, float]:
    """Dataset summary of per-image records, as DIMED ``_summary`` (population std)."""
    if not records:
        raise ValueError("no records")
    ls = np.array([math.log(1.0 / r["metric_scale"]) for r in records], dtype=np.float64)
    mu = float(ls.mean())
    return {
        "n": len(records),
        "delta1": float(np.mean([r["depth_metric"]["delta1"] for r in records])),
        "rel": float(np.mean([r["depth_metric"]["rel"] for r in records])),
        "bias": mu,
        "dispersion": float(np.sqrt(np.mean((ls - mu) ** 2))),
        "abs_err": float(np.mean(np.abs(ls))),
        "fail_rate": float(np.mean([r["depth_metric"]["delta1"] < 0.5 for r in records])),
    }


def pair_records(ours: Sequence[Mapping], ref: Sequence[Mapping]) -> List[tuple]:
    """Pair records by filename; the two sets must contain exactly the same filenames."""
    a = {r["filename"]: r for r in ours}
    b = {r["filename"]: r for r in ref}
    if len(a) != len(ours) or len(b) != len(ref):
        raise ValueError("duplicate filenames")
    if set(a) != set(b):
        raise ValueError(f"filename sets differ: {len(set(a) - set(b))} only ours, "
                         f"{len(set(b) - set(a))} only reference")
    return [(a[k], b[k]) for k in sorted(a)]


def per_image_diffs(pairs: Sequence[tuple]) -> Dict[str, np.ndarray]:
    """Per-image differences (ours - reference)."""
    return {
        "dlns": np.array([math.log(o["metric_scale"]) - math.log(r["metric_scale"]) for o, r in pairs]),
        "ddelta1": np.array([o["depth_metric"]["delta1"] - r["depth_metric"]["delta1"] for o, r in pairs]),
        "drel": np.array([o["depth_metric"]["rel"] - r["depth_metric"]["rel"] for o, r in pairs]),
        "dn_pix": np.array([o["n_pix"] - r["n_pix"] for o, r in pairs], dtype=np.int64),
    }


def check(ours: Sequence[Mapping], ref: Sequence[Mapping], table: Mapping[str, float],
          table_abs_diff_max: float, per_image_dlns_p99_max: float) -> Dict:
    """Apply the E2-0 pass criteria for one model evaluation."""
    pairs = pair_records(ours, ref)
    s_ours, s_ref = summarize(ours), summarize(ref)
    d = per_image_diffs(pairs)
    adl = np.abs(d["dlns"])
    table_diff = {k: s_ours[k] - float(table[k]) for k in SUMMARY_KEYS}
    p99 = float(np.percentile(adl, 99))
    table_ok = all(abs(v) <= table_abs_diff_max for v in table_diff.values())
    return {
        "n": len(pairs),
        "ours": s_ours, "reference_released": s_ref, "table_f2": dict(table),
        "diff_vs_table": table_diff,
        "per_image": {
            "abs_dlns_p50": float(np.median(adl)), "abs_dlns_p99": p99, "abs_dlns_max": float(adl.max()),
            "abs_ddelta1_max": float(np.abs(d["ddelta1"]).max()),
            "abs_drel_max": float(np.abs(d["drel"]).max()),
            "n_pix_identical": int((d["dn_pix"] == 0).sum()),
            "abs_dn_pix_max": int(np.abs(d["dn_pix"]).max()),
        },
        "pass_table": bool(table_ok),
        "pass_per_image": bool(p99 <= per_image_dlns_p99_max),
        "pass": bool(table_ok and p99 <= per_image_dlns_p99_max),
    }


def load_run(run_dir, run: str, benchmark: str = "KITTI") -> List[dict]:
    return read_jsonl(Path(run_dir) / run / "samples" / f"{benchmark}.jsonl")
