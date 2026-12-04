"""Phase 0 acceptance: compare a candidate run and an evaluation run with the reference.

Reference (primary): reproducibility_verified/<short>/candidate_per_frame.csv and
paired_per_frame.csv. Criteria (CLAUDE.md Section 7, L1):
- candidates: identical frame set; per frame identical validity, reason, point counts,
  and bitwise-identical ``s_geo`` and z statistics (compared as parsed floats, exact);
- evaluation: identical paired frame set, ``s_geo``, ``common_pixels``, ``mask_sha256``;
  metrics within ``acceptance.l1_metric_tolerance`` (1e-9).
- L2 (re-run segmentation): all differences above are still counted and reported, but the
  pass criteria are identical valid-candidate frame sets, identical paired frame sets, and
  sequence-mean m1 AbsRel within ``acceptance.absrel_tolerance_pp`` percentage points.
  If the candidate run saved masks, they are compared pixel by pixel with the stored ones.
- L3 (re-run segmentation and DA V2): pass criterion is sequence-mean m1 AbsRel within
  ``acceptance.absrel_tolerance_pp``; frame-set equality is reported. The re-inferred
  relative depth is compared with the cached npy (max abs difference, frames differing).

Usage:
    python scripts/compare_legacy.py --candidates outputs/<run>_candidates_l1 \
        --eval outputs/<run>_eval_l1

Output: outputs/<YYYYMMDD-HHMMSS>_compare_<level>/ with manifest.json, config.yaml,
report.json and per-sequence difference CSVs. Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

CAND_EXACT = ("candidate_valid", "reason", "sample_points", "geo_points", "ratio_raw",
              "ratio_filt")
CAND_FLOAT = ("s_geo", "z_min", "z_med", "z_max")
EVAL_METRICS = ("m1_AbsRel", "m1_RMSE", "m1_delta1",
                "metric_AbsRel", "metric_RMSE", "metric_delta1")


def read_csv(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["frame"]: r for r in csv.DictReader(f)}


def as_float(v: str):
    return None if v in ("", "None") else float(v)


def compare_candidates(new, ref):
    diffs = []
    for frame in sorted(set(new) | set(ref)):
        if frame not in new or frame not in ref:
            diffs.append({"frame": frame, "field": "presence",
                          "new": frame in new, "ref": frame in ref})
            continue
        for k in CAND_EXACT:
            if new[frame][k] != ref[frame][k]:
                diffs.append({"frame": frame, "field": k, "new": new[frame][k],
                              "ref": ref[frame][k]})
        for k in CAND_FLOAT:
            a, b = as_float(new[frame][k]), as_float(ref[frame][k])
            if a != b:
                diffs.append({"frame": frame, "field": k, "new": a, "ref": b})
    return diffs


def compare_eval(new, ref, tol):
    diffs, worst = [], 0.0
    for frame in sorted(set(new) | set(ref)):
        if frame not in new or frame not in ref:
            diffs.append({"frame": frame, "field": "presence",
                          "new": frame in new, "ref": frame in ref})
            continue
        for k in ("common_pixels", "mask_sha256"):
            if new[frame][k] != ref[frame][k]:
                diffs.append({"frame": frame, "field": k, "new": new[frame][k],
                              "ref": ref[frame][k]})
        if float(new[frame]["s_geo"]) != float(ref[frame]["s_geo"]):
            diffs.append({"frame": frame, "field": "s_geo", "new": new[frame]["s_geo"],
                          "ref": ref[frame]["s_geo"]})
        for k in EVAL_METRICS:
            d = abs(float(new[frame][k]) - float(ref[frame][k]))
            worst = max(worst, d)
            if d > tol:
                diffs.append({"frame": frame, "field": k, "new": new[frame][k],
                              "ref": ref[frame][k]})
    return diffs, worst


def compare_masks(new_dir: Path, ref_dir: Path):
    """Per-frame pixel differences between saved and reference road/lane masks."""
    frames = sorted(p.stem for p in ref_dir.glob("*.npz"))
    if frames != sorted(p.stem for p in new_dir.glob("*.npz")):
        return {"same_frame_set": False}
    out = {"same_frame_set": True, "frames": len(frames)}
    for key in ("road", "lane"):
        counts = []
        for f in frames:
            with np.load(new_dir / f"{f}.npz") as a, np.load(ref_dir / f"{f}.npz") as b:
                counts.append(int(np.count_nonzero(a[key] != b[key])))
        out[key] = {"frames_differing": sum(c > 0 for c in counts),
                    "max_pixels_differing": max(counts), "total_pixels_differing": sum(counts)}
    return out


def compare_depth(new_dir: Path, cached_dir: Path):
    """Max abs difference between re-inferred and cached DA V2 relative depth."""
    new = sorted(p.stem for p in new_dir.glob("*.npy"))
    cached = sorted(p.stem for p in cached_dir.glob("*.npy"))
    common = sorted(set(new) & set(cached))
    worst, differing, shape_mismatch = 0.0, 0, 0
    for f in common:
        a = np.load(new_dir / f"{f}.npy", allow_pickle=False)
        b = np.load(cached_dir / f"{f}.npy", allow_pickle=False)
        if a.shape != b.shape:
            shape_mismatch += 1
            continue
        d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        worst = max(worst, d)
        differing += int(d > 0 or a.dtype != b.dtype)
    return {"new_frames": len(new), "cached_frames": len(cached), "common_frames": len(common),
            "same_frame_set": new == cached, "shape_mismatch": shape_mismatch,
            "frames_differing": differing, "max_abs_diff": worst}


def mean_absrel(rows):
    return float(np.mean([float(r["m1_AbsRel"]) for r in rows.values()]))


def write_diffs(path: Path, diffs):
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "field", "new", "ref"])
        w.writeheader()
        w.writerows(diffs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--protocol", default="configs/protocols/iet_kitti_v1.yaml")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    tol = float(protocol["acceptance"]["l1_metric_tolerance"])
    absrel_tol_pp = float(protocol["acceptance"]["absrel_tolerance_pp"])
    cand_dir, eval_dir = (REPO / args.candidates).resolve(), (REPO / args.eval).resolve()
    level = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))["config"]["level"]
    name = args.name or f"compare_{level.lower()}"
    ref_root = Path(paths["legacy"]["reference_primary"])
    sequences = list(protocol["sequences"])
    config = {"stage": "compare_legacy", "level": level, "candidate_run": str(cand_dir),
              "eval_run": str(eval_dir), "reference": str(ref_root), "metric_tolerance": tol,
              "absrel_tolerance_pp": absrel_tol_pp,
              "candidate_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "eval_manifest_sha256": sha256_file(eval_dir / "manifest.json")}

    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    report, passed = {}, True
    for seq in sequences:
        short = seq.split("_")[4]
        ref_c = read_csv(ref_root / short / "candidate_per_frame.csv")
        ref_p = read_csv(ref_root / short / "paired_per_frame.csv")
        new_c = read_csv(cand_dir / seq / "candidate_per_frame.csv")
        new_p = read_csv(eval_dir / seq / "paired_per_frame.csv")
        cdiffs = compare_candidates(new_c, ref_c)
        ediffs, worst = compare_eval(new_p, ref_p, tol)
        write_diffs(run_dir / f"{seq}_candidate_diffs.csv", cdiffs)
        write_diffs(run_dir / f"{seq}_eval_diffs.csv", ediffs)
        new_valid = {f for f, r in new_c.items() if r["candidate_valid"] == "1"}
        ref_valid = {f for f, r in ref_c.items() if r["candidate_valid"] == "1"}
        absrel_diff_pp = 100.0 * abs(mean_absrel(new_p) - mean_absrel(ref_p))
        if level == "L1":
            ok = not cdiffs and not ediffs
        elif level == "L3":
            ok = absrel_diff_pp <= absrel_tol_pp
        else:
            ok = (new_valid == ref_valid and set(new_p) == set(ref_p)
                  and absrel_diff_pp <= absrel_tol_pp)
        passed &= ok
        mask_dir = cand_dir / seq / "masks"
        masks = compare_masks(mask_dir, ref_root / short / "masks") if mask_dir.is_dir() else None
        depth_dir = cand_dir / seq / "depth_rel"
        depth = (compare_depth(depth_dir,
                               Path(paths["legacy"]["cached_relative_depth"]) / seq / "npy")
                 if depth_dir.is_dir() else None)
        report[seq] = {"candidate_frames": {"new": len(new_c), "ref": len(ref_c)},
                       "valid_candidates": {
                           "new": sum(r["candidate_valid"] == "1" for r in new_c.values()),
                           "ref": sum(r["candidate_valid"] == "1" for r in ref_c.values())},
                       "paired_frames": {"new": len(new_p), "ref": len(ref_p)},
                       "candidate_differences": len(cdiffs), "eval_differences": len(ediffs),
                       "max_abs_metric_diff": worst,
                       "same_valid_candidate_set": new_valid == ref_valid,
                       "same_paired_frame_set": set(new_p) == set(ref_p),
                       "m1_mean_AbsRel": {"new": mean_absrel(new_p), "ref": mean_absrel(ref_p),
                                          "abs_diff_pp": absrel_diff_pp},
                       "masks": masks, "relative_depth": depth, "passed": ok}
        print(f"{seq}: {'PASS' if ok else 'FAIL'} {report[seq]}")
    report["level"] = level
    report["passed"] = passed
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest["extra"] = {"report": report}
    write_manifest(run_dir, finalize_manifest(manifest, "completed"))
    print(f"run directory: {run_dir}; {level} {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
