"""Evaluation stage: paired metrics of a candidate run against LiDAR (``legacy_paired``).

Reads the per-frame candidates of a finished ``run_candidates.py`` run, the cached legacy_v1
GT, the DA V2 relative depth (cached npy for L1/L2; the candidate run's own re-inferred
``depth_rel`` for L3) and the cached DA-V2 Metric predictions, and evaluates
the geometry candidate ("m1") and DA-V2 Metric ("metric") on one common mask per frame, as
in the reference (reproducibility_verified/controlled_reproduction.py L83-97):
frames with GT and a metric prediction, then only frames with a valid candidate.

Usage:
    python scripts/run_eval.py --candidates outputs/<run>_candidates_l1

Output: outputs/<YYYYMMDD-HHMMSS>_eval_<level>/
    manifest.json, config.yaml, run.log, input_sha256.json,
    <sequence>/paired_per_frame.csv, summary.json
"""

from __future__ import annotations

import argparse
import dataclasses
import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.metrics import evaluate_paired_frame, mean_over_frames  # noqa: E402
from metric_grounding.eval.protocols import LEGACY_PAIRED, legacy_paired_mask  # noqa: E402
from metric_grounding.legacy_v1.candidate_depth import scaled_depth_from_raw  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

METHODS = ("m1", "metric")
METRICS = ("AbsRel", "RMSE", "delta1", "SqRel", "RMSElog", "delta2", "delta3",
           "clip_low_frac", "clip_high_frac")


def read_candidates(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_sequence(seq, cand_rows, paths, raw_dir, inputs, log):
    legacy = paths["legacy"]
    gt_dir = Path(legacy["cached_gt_depth"]) / seq / "npy"
    met_dir = Path(legacy["cached_dav2_metric"][seq])
    matched = [r for r in cand_rows if (gt_dir / f"{r['frame']}.npy").exists()
               and (met_dir / f"{r['frame']}_raw_depth_meter.npy").exists()]
    rows = []
    for r in matched:
        if r["candidate_valid"] != "1":
            continue
        stem = r["frame"]
        files = {"gt": gt_dir / f"{stem}.npy", "raw": raw_dir / f"{stem}.npy",
                 "metric": met_dir / f"{stem}_raw_depth_meter.npy"}
        arrays = {}
        for k, p in files.items():
            inputs[str(p)] = sha256_file(p)
            arrays[k] = np.load(p, allow_pickle=False).astype(np.float64)
        s_geo = float(r["s_geo"])
        preds = {"m1": scaled_depth_from_raw(arrays["raw"], s_geo), "metric": arrays["metric"]}
        mask = legacy_paired_mask(arrays["gt"], arrays["raw"], preds)
        out = evaluate_paired_frame(arrays["gt"], preds, mask,
                                    clip_min=LEGACY_PAIRED.clip_min_m,
                                    clip_max=LEGACY_PAIRED.clip_max_m,
                                    min_valid_pixels=LEGACY_PAIRED.min_valid_pixels)
        rows.append({"frame": stem, "s_geo": s_geo, **out})
    keys = [f"{m}_{k}" for m in METHODS for k in METRICS]
    summary = {"candidate_frames": len(cand_rows), "matched_frames": len(matched),
               "paired_frames": len(rows), **mean_over_frames(rows, keys)}
    log.info("%s: paired %d of %d matched frames; m1 AbsRel %.6f RMSE %.6f delta1 %.6f",
             seq, len(rows), len(matched), summary["m1_AbsRel"], summary["m1_RMSE"],
             summary["m1_delta1"])
    return rows, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True, help="run directory of run_candidates.py")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cand_dir = (REPO / args.candidates).resolve()
    cand_manifest = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))
    if cand_manifest["status"] != "completed":
        raise RuntimeError(f"candidate run {cand_dir} did not complete")
    paths = load_yaml(REPO / args.paths)
    sequences = cand_manifest["config"]["sequences"]
    level = cand_manifest["config"]["level"]
    name = args.name or f"eval_{level.lower()}"
    depth_source = cand_manifest["config"]["depth_source"]
    if depth_source == "dav2_rerun":
        raw_dirs = {s: cand_dir / s / "depth_rel" for s in sequences}
    elif depth_source == "cached_relative_depth":
        raw_dirs = {s: Path(paths["legacy"]["cached_relative_depth"]) / s / "npy"
                    for s in sequences}
    else:
        raise ValueError(f"unknown depth_source {depth_source}")
    config = {"stage": "evaluation", "level": level, "protocol": LEGACY_PAIRED.name,
              "evaluation_protocol": dataclasses.asdict(LEGACY_PAIRED),
              "gt_projection": "legacy_v1 (cached npy, verified bitwise in Phase 0 step 4)",
              "candidate_run": str(cand_dir), "depth_source": depth_source,
              "relative_depth_dirs": {s: str(d) for s, d in raw_dirs.items()},
              "candidate_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "sequences": sequences, "paths": paths}

    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    log = logging.getLogger("run_eval")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status, inputs, summaries, frames = "failed", {}, {}, []
    try:
        for seq in sequences:
            cand_csv = cand_dir / seq / "candidate_per_frame.csv"
            inputs[str(cand_csv)] = sha256_file(cand_csv)
            rows, summaries[seq] = evaluate_sequence(seq, read_candidates(cand_csv), paths,
                                                     raw_dirs[seq], inputs, log)
            frames += [f"{seq}/{r['frame']}" for r in rows]
            (run_dir / seq).mkdir()
            with open(run_dir / seq / "paired_per_frame.csv", "x", newline="",
                      encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        (run_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("evaluation failed")
        raise
    finally:
        manifest["frame_list"] = {"count": len(frames), "sha256": sha256_lines(frames)}
        manifest["extra"] = {"summary": summaries, "input_files": len(inputs)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
