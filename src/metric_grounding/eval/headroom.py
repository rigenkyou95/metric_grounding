"""E1-4 (H1, H1b): raw vs oracle-scaled predictions on identical pixels. **Analysis only.**

Reads ground truth by construction (``oracle_*`` variants, CLAUDE.md Section 6).

Per frame, ``frame_values`` returns the GT values and every method's prediction on the
``standard_eigen`` GT mask intersected with all methods' valid pixels (D4). ``headroom_rows``
then evaluates, per method:

- ``raw``: the prediction as it is;
- ``oracle_frame``: ``s * pred``, ``s`` from this frame's pixels;
- ``oracle_drive``: one ``s`` per drive, pooled over all evaluated pixels of the drive;
- ``oracle_global[<subset>]``: one ``s`` pooled over all evaluated pixels of the subset.

Pooling concatenates pixels, so every pixel has equal weight in a pooled scale.
``summarize`` averages per-frame metrics over frames and reports
H1 = ``(raw - oracle_frame) / raw`` and H1b = ``(raw - oracle_drive) / (raw - oracle_frame)``
(AbsRel). Thresholds are not applied here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Set

import numpy as np

from .metrics import compute_metrics, positive_valid_mask
from .oracles import ORACLE_KINDS, oracle_scale
from .protocols import EvalProtocol, standard_eigen_mask

SUMMARY_KEYS = ("AbsRel", "SqRel", "RMSE", "RMSElog", "delta1", "delta2", "delta3")


@dataclass
class FrameValues:
    drive: str
    frame: str
    index: int
    gt_pixels: int
    common_pixels: int
    failed_pixels: Dict[str, int]
    gt: np.ndarray                 # 1-D, unclipped, common pixels
    preds: Dict[str, np.ndarray]   # 1-D, unclipped, common pixels


def frame_values(gt: np.ndarray, preds: Mapping[str, np.ndarray], protocol: EvalProtocol,
                 drive: str, frame: str, index: int) -> Optional[FrameValues]:
    """Masked values of one frame, or ``None`` if fewer than ``min_valid_pixels`` remain."""
    gt = np.asarray(gt)
    gmask = standard_eigen_mask(gt, protocol)
    common = gmask.copy()
    failed = {}
    for k, p in preds.items():
        p = np.asarray(p)
        if p.shape != gt.shape:
            raise ValueError(f"{k}: shape {p.shape} != gt {gt.shape}")
        valid = positive_valid_mask(p, protocol.pred_min_exclusive)
        failed[k] = int(np.count_nonzero(gmask & ~valid))
        common &= valid
    n = int(np.count_nonzero(common))
    if n < protocol.min_valid_pixels:
        return None
    return FrameValues(drive, frame, index, int(np.count_nonzero(gmask)), n, failed,
                       gt[common], {k: np.asarray(p)[common] for k, p in preds.items()})


def _pooled_scale(frames: Sequence[FrameValues], method: str, kind: str) -> float:
    g = np.concatenate([f.gt.astype(np.float64) for f in frames])
    v = np.concatenate([f.preds[method].astype(np.float64) for f in frames])
    return oracle_scale(g, v, kind)


def headroom_rows(frames: Sequence[FrameValues], protocol: EvalProtocol,
                  subsets: Mapping[str, Set[str]], kinds: Sequence[str] = ORACLE_KINDS,
                  oracles: bool = True):
    """(per-frame rows, scale rows). ``subsets`` maps subset name -> set of drives."""
    if not frames:
        return [], []
    methods = list(frames[0].preds)
    by_drive: Dict[str, List[FrameValues]] = defaultdict(list)
    for f in frames:
        by_drive[f.drive].append(f)
    scale_rows = []
    drive_s, global_s = {}, {}
    if oracles:
        for m in methods:
            for kind in kinds:
                for d, fs in by_drive.items():
                    drive_s[(m, kind, d)] = _pooled_scale(fs, m, kind)
                    scale_rows.append({"level": "drive", "group": d, "method": m,
                                       "kind": kind, "scale": drive_s[(m, kind, d)],
                                       "frames": len(fs)})
                for sub, drives in subsets.items():
                    fs = [f for f in frames if f.drive in drives]
                    if fs:
                        global_s[(m, kind, sub)] = _pooled_scale(fs, m, kind)
                        scale_rows.append({"level": "global", "group": sub, "method": m,
                                           "kind": kind, "scale": global_s[(m, kind, sub)],
                                           "frames": len(fs)})
    rows = []
    for f in frames:
        g = f.gt.astype(np.float64)
        base = {"index": f.index, "drive": f.drive, "frame": f.frame,
                "protocol": protocol.name, "gt_pixels": f.gt_pixels,
                "common_pixels": f.common_pixels}

        def add(m, variant, kind, s, v):
            rows.append({**base, "method": m, "variant": variant, "kind": kind,
                         "scale": s, "failed_pixels": f.failed_pixels[m],
                         **compute_metrics(g, s * v, protocol.clip_min_m,
                                           protocol.clip_max_m)})

        for m in methods:
            v = f.preds[m].astype(np.float64)
            add(m, "raw", "", 1.0, v)
            if not oracles:
                continue
            for kind in kinds:
                s = oracle_scale(g, v, kind)
                scale_rows.append({"level": "frame", "group": f"{f.drive}/{f.frame}",
                                   "method": m, "kind": kind, "scale": s, "frames": 1})
                add(m, "oracle_frame", kind, s, v)
                add(m, "oracle_drive", kind, drive_s[(m, kind, f.drive)], v)
                for sub, drives in subsets.items():
                    if f.drive in drives:
                        add(m, f"oracle_global[{sub}]", kind, global_s[(m, kind, sub)], v)
    return rows, scale_rows


def summarize(rows: Sequence[Mapping], subsets: Mapping[str, Set[str]],
              primary_protocol: str, primary_kind: str = "median_ratio") -> Dict:
    """Mean metrics per (protocol, method, variant, kind) and subset, plus H1 / H1b."""
    out = {}
    for sub, drives in subsets.items():
        groups = defaultdict(list)
        for r in rows:
            if r["drive"] not in drives:
                continue
            variant = r["variant"]
            if variant.startswith("oracle_global["):
                if variant != f"oracle_global[{sub}]":
                    continue
                variant = "oracle_global"
            groups[(r["protocol"], r["method"], variant, r["kind"] or "-")].append(r)
        table = {}
        for (proto, m, variant, kind), rs in sorted(groups.items()):
            table["|".join((proto, m, variant, kind))] = {
                "frames": len(rs),
                **{k: float(np.mean([x[k] for x in rs])) for k in SUMMARY_KEYS},
                "failed_frac_mean": float(np.mean([x["failed_pixels"] / x["gt_pixels"]
                                                   for x in rs]))}
        hyp = {}
        methods = sorted({k.split("|")[1] for k in table})
        kinds = sorted({k.split("|")[3] for k in table} - {"-"})
        for m in methods:
            raw = table.get(f"{primary_protocol}|{m}|raw|-")
            for kind in kinds:
                get = lambda v: table.get(f"{primary_protocol}|{m}|{v}|{kind}")  # noqa: E731
                fr, dr, gl = get("oracle_frame"), get("oracle_drive"), get("oracle_global")
                if not (raw and fr and dr and gl):
                    continue
                gain = raw["AbsRel"] - fr["AbsRel"]
                hyp[f"{m}|{kind}"] = {
                    "raw_AbsRel": raw["AbsRel"], "oracle_frame_AbsRel": fr["AbsRel"],
                    "oracle_drive_AbsRel": dr["AbsRel"], "oracle_global_AbsRel": gl["AbsRel"],
                    "H1_rel_reduction_frame": gain / raw["AbsRel"],
                    "H1b_drive_share_of_gain": (raw["AbsRel"] - dr["AbsRel"]) / gain
                    if gain != 0 else None,
                    "H1b_global_share_of_gain": (raw["AbsRel"] - gl["AbsRel"]) / gain
                    if gain != 0 else None}
        best = None
        cands = [(v["raw_AbsRel"], k.split("|")[0]) for k, v in hyp.items()
                 if k.endswith(f"|{primary_kind}")]
        if cands:
            best = min(cands)[1]
        frames = {(r["drive"], r["frame"]) for r in rows if r["drive"] in drives
                  and r["protocol"] == primary_protocol}
        out[sub] = {"frames": len(frames), "table": table, "hypotheses": hyp,
                    "best_raw_method": best, "primary_kind": primary_kind}
    return out
