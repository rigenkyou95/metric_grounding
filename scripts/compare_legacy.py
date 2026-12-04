"""Phase 0 L1 acceptance: compare a candidate run and an evaluation run with the reference.

Reference (primary): reproducibility_verified/<short>/candidate_per_frame.csv and
paired_per_frame.csv. Criteria (CLAUDE.md Section 7, L1):
- candidates: identical frame set; per frame identical validity, reason, point counts,
  and bitwise-identical ``s_geo`` and z statistics (compared as parsed floats, exact);
- evaluation: identical paired frame set, ``s_geo``, ``common_pixels``, ``mask_sha256``;
  metrics within ``acceptance.l1_metric_tolerance`` (1e-9).

Usage:
    python scripts/compare_legacy.py --candidates outputs/<run>_candidates_l1 \
        --eval outputs/<run>_eval_l1

Output: outputs/<YYYYMMDD-HHMMSS>_compare_l1/ with manifest.json, config.yaml,
report.json and per-sequence difference CSVs. Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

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
    ap.add_argument("--name", default="compare_l1")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    tol = float(protocol["acceptance"]["l1_metric_tolerance"])
    cand_dir, eval_dir = (REPO / args.candidates).resolve(), (REPO / args.eval).resolve()
    ref_root = Path(paths["legacy"]["reference_primary"])
    sequences = list(protocol["sequences"])
    config = {"stage": "compare_legacy", "level": "L1", "candidate_run": str(cand_dir),
              "eval_run": str(eval_dir), "reference": str(ref_root), "metric_tolerance": tol,
              "candidate_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "eval_manifest_sha256": sha256_file(eval_dir / "manifest.json")}

    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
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
        ok = not cdiffs and not ediffs
        passed &= ok
        report[seq] = {"candidate_frames": {"new": len(new_c), "ref": len(ref_c)},
                       "valid_candidates": {
                           "new": sum(r["candidate_valid"] == "1" for r in new_c.values()),
                           "ref": sum(r["candidate_valid"] == "1" for r in ref_c.values())},
                       "paired_frames": {"new": len(new_p), "ref": len(ref_p)},
                       "candidate_differences": len(cdiffs), "eval_differences": len(ediffs),
                       "max_abs_metric_diff": worst, "passed": ok}
        print(f"{seq}: {'PASS' if ok else 'FAIL'} {report[seq]}")
    report["L1_passed"] = passed
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest["extra"] = {"report": report}
    write_manifest(run_dir, finalize_manifest(manifest, "completed"))
    print(f"run directory: {run_dir}; L1 {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
