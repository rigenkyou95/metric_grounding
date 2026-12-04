"""Reproduction check: score an FM prediction run on the frozen legacy_paired masks.

The legacy UniDepthV2 baseline (unidepthv2_baseline_verified/evaluation_protocol.md) was
scored on the unchanged Phase 0 masks (legacy_v1 GT, Garg crop, 1 < gt < 80, raw DA V2 > 1e-6,
m1 and cached DA-V2 Metric > 1e-8); the FM prediction does not enter the mask. This script
rebuilds those masks from a Phase 0 candidate run, checks their SHA256 against the reference
paired CSV, and evaluates the new predictions on them, so per-frame metrics can be compared
with the legacy per_frame_metrics.csv.

Usage:
    python scripts/eval_fm_legacy_paired.py --candidates outputs/<run>_candidates_l1 \
        --pred outputs/<run>_fm_unidepth_v2_vitl_none --legacy-metrics <csv> --name unidepth
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.metrics import compute_metrics, mask_sha256  # noqa: E402
from metric_grounding.eval.protocols import LEGACY_PAIRED, legacy_paired_mask  # noqa: E402
from metric_grounding.legacy_v1.candidate_depth import scaled_depth_from_raw  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

KEYS = ("AbsRel", "RMSE", "delta1")


def read_rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--legacy-metrics", default=None,
                    help="legacy per_frame_metrics.csv (sequence, frame, AbsRel, RMSE, delta1; "
                         "optional method / primary_paired columns)")
    ap.add_argument("--legacy-method", default="UniDepthV2 ViT-L/14 RGB-only")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    legacy = paths["legacy"]
    cand, pred_dir = (REPO / args.candidates).resolve(), (REPO / args.pred).resolve()
    config = {"stage": "eval_fm_legacy_paired", "candidates": str(cand), "pred": str(pred_dir),
              "legacy_metrics": args.legacy_metrics, "legacy_method": args.legacy_method,
              "pred_manifest_sha256": sha256_file(pred_dir / "manifest.json")}
    out = make_run_dir(REPO / paths["outputs_root"], f"eval_legacy_paired_{args.name}")
    dump_yaml(config, out / "config.yaml")
    manifest = build_manifest(run_name=out.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)

    ref_legacy = {}
    if args.legacy_metrics:
        for r in read_rows(Path(args.legacy_metrics)):
            if (r.get("method", args.legacy_method) == args.legacy_method
                    and r.get("primary_paired", "1") == "1"):
                ref_legacy[(r["sequence"], r["frame"])] = r
    rows, summary = [], {}
    ref_root = Path(legacy["reference_primary"])
    for seq in sorted(p.name for p in pred_dir.iterdir() if p.is_dir()):
        short = seq.split("_")[4]
        ref_paired = {r["frame"]: r for r in read_rows(ref_root / short / "paired_per_frame.csv")}
        cands = {r["frame"]: r for r in read_rows(cand / seq / "candidate_per_frame.csv")}
        seq_rows = []
        for frame, rp in sorted(ref_paired.items()):
            gt = np.load(Path(legacy["cached_gt_depth"]) / seq / "npy" / f"{frame}.npy").astype(np.float64)
            raw = np.load(Path(legacy["cached_relative_depth"]) / seq / "npy" / f"{frame}.npy").astype(np.float64)
            met = np.load(Path(legacy["cached_dav2_metric"][seq]) / f"{frame}_raw_depth_meter.npy").astype(np.float64)
            m1 = scaled_depth_from_raw(raw, float(cands[frame]["s_geo"]))
            mask = legacy_paired_mask(gt, raw, {"m1": m1, "metric": met})
            if mask_sha256(mask) != rp["mask_sha256"]:
                raise RuntimeError(f"{seq}/{frame}: mask differs from the reference")
            pred = np.load(pred_dir / seq / f"{frame}.npy").astype(np.float64)
            if not np.all(np.isfinite(pred[mask]) & (pred[mask] > 0)):
                raise RuntimeError(f"{seq}/{frame}: invalid prediction on the mask")
            m = compute_metrics(gt[mask], pred[mask], LEGACY_PAIRED.clip_min_m,
                                LEGACY_PAIRED.clip_max_m)
            row = {"sequence": short, "frame": frame, **{k: m[k] for k in KEYS}}
            lr = ref_legacy.get((short, frame))
            if lr is not None:
                for k in KEYS:
                    row[f"legacy_{k}"] = float(lr[k])
                    row[f"diff_{k}"] = m[k] - float(lr[k])
            seq_rows.append(row)
        rows += seq_rows
        s = {k: float(np.mean([r[k] for r in seq_rows])) for k in KEYS}
        s["frames"] = len(seq_rows)
        if all("legacy_AbsRel" in r for r in seq_rows):
            for k in KEYS:
                s[f"legacy_{k}"] = float(np.mean([r[f"legacy_{k}"] for r in seq_rows]))
                s[f"max_abs_frame_diff_{k}"] = float(max(abs(r[f"diff_{k}"]) for r in seq_rows))
        summary[short] = s
        print(short, json.dumps(s))
    with open(out / "per_frame.csv", "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest["extra"] = {"summary": summary}
    write_manifest(out, finalize_manifest(manifest, "completed"))
    print("run directory:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
