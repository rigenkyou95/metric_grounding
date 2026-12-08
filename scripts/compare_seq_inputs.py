"""Check (T6): sequence inputs equal a reference candidate run, byte for byte, on its frames.

For every drive and frame of the reference run (the E1-5 candidate run for the T6 acceptance
check, 697 Eigen frames), the sequence-input run must have
- ``depth_rel/<frame>.npy`` with the same SHA256 (DA V2 raw float32 output);
- ``masks/<frame>.npz`` with the same SHA256 (TwinLiteNet++ road and lane);
- the same ``candidate_per_frame.csv`` row (M0), compared as written strings;
- the same ``anchors.csv`` rows for the frame, in the same order (skipped only with
  ``--no-anchors``, for reference runs older than ``anchors.csv``, such as Phase 0 L3).
Arrays are also compared when a file hash differs, to tell a container difference from a
data difference. Both runs must be completed and use the same checkpoint hashes, and both
CSV headers must be equal.

No ground truth is read. Exit code 0 only if every frame is equal.

Usage:
    python scripts/compare_seq_inputs.py --run outputs/<seq_inputs run>
        --reference outputs/<candidate run> [--drives <drive> ...] [--name compare_seq_inputs]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, per_frame.csv, report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.data.seq_inputs import (compare_frame, read_csv_rows,  # noqa: E402
                                              rows_by_frame)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

PER_FRAME_FIELDS = ("drive", "frame", "depth_file_equal", "depth_array_equal",
                    "mask_file_equal", "mask_array_equal", "candidate_row_equal",
                    "anchors_ref", "anchors_run", "anchors_equal", "all_equal")


def load_run(run: Path):
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if m.get("status") != "completed":
        raise RuntimeError(f"{run} is not a completed run (status {m.get('status')!r})")
    cfg = load_yaml(run / "config.yaml")
    drives = cfg.get("drives") or cfg.get("sequences")
    return m, cfg, list(drives)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="sequence-input run (run_seq_inputs.py)")
    ap.add_argument("--reference", required=True, help="candidate run (run_candidates.py L3)")
    ap.add_argument("--drives", nargs="*", default=None,
                    help="compare only these drives of the reference (default: all)")
    ap.add_argument("--no-anchors", action="store_true",
                    help="do not compare anchors.csv (reference runs that have none)")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="compare_seq_inputs")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    run = (REPO / args.run).resolve()
    ref = (REPO / args.reference).resolve()
    m_run, cfg_run, drives_run = load_run(run)
    m_ref, cfg_ref, drives_ref = load_run(ref)
    ck = {k: v["sha256"] for k, v in m_run["checkpoints"].items()}
    ck_ref = {k: v["sha256"] for k, v in m_ref["checkpoints"].items()}
    if ck != ck_ref:
        raise RuntimeError(f"checkpoint hashes differ: {ck} vs {ck_ref}")
    if args.drives:
        unknown = sorted(set(args.drives) - set(drives_ref))
        if unknown:
            raise ValueError(f"drives not in the reference: {unknown}")
        drives_ref = [d for d in drives_ref if d in set(args.drives)]
    missing = sorted(set(drives_ref) - set(drives_run))
    if missing:
        raise RuntimeError(f"reference drives not in the run: {missing}")

    config = {"stage": "compare_seq_inputs", "work_item": "T6",
              "run": str(run), "run_manifest_sha256": sha256_file(run / "manifest.json"),
              "run_git": m_run["git"],
              "reference": str(ref), "reference_manifest_sha256": sha256_file(ref / "manifest.json"),
              "reference_git": m_ref["git"], "checkpoints_sha256": ck,
              "drives": drives_ref, "anchors_compared": not args.no_anchors, "paths": paths}
    out = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("compare_seq_inputs")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(out / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, out / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=None)

    status, records, hashes, ids, header_ok = "failed", [], {}, [], {}
    try:
        for d in drives_ref:
            rd, ud = ref / d, run / d
            csvs = ["candidate_per_frame.csv"] + ([] if args.no_anchors else ["anchors.csv"])
            for name in csvs:
                hashes[str(rd / name)] = sha256_file(rd / name)
                hashes[str(ud / name)] = sha256_file(ud / name)
            h_rc, ref_c = read_csv_rows(rd / "candidate_per_frame.csv")
            h_uc, run_c = read_csv_rows(ud / "candidate_per_frame.csv")
            if args.no_anchors:
                h_ra, ref_a, h_ua, run_a = [], [], [], []
            else:
                h_ra, ref_a = read_csv_rows(rd / "anchors.csv")
                h_ua, run_a = read_csv_rows(ud / "anchors.csv")
            header_ok[d] = (h_rc == h_uc) and (h_ra == h_ua)
            ref_cb, run_cb = rows_by_frame(ref_c), rows_by_frame(run_c)
            ref_ab, run_ab = rows_by_frame(ref_a), rows_by_frame(run_a)
            frames = [r["frame"] for r in ref_c]
            if len(set(frames)) != len(frames):
                raise RuntimeError(f"{d}: duplicate frames in the reference")
            n_eq = 0
            for fr in frames:
                rec = compare_frame(rd, ud, fr, ref_cb, run_cb, ref_ab, run_ab, hashes)
                rec["drive"] = d
                if args.no_anchors:
                    rec.update(anchors_ref=None, anchors_run=None, anchors_equal=None)
                    rec["all_equal"] = all(bool(rec[k]) for k in (
                        "depth_file_equal", "mask_file_equal", "candidate_row_equal"))
                records.append(rec)
                ids.append(f"{d}/{fr}")
                n_eq += bool(rec["all_equal"])
            log.info("%s: %d / %d frames equal; headers equal: %s", d, n_eq, len(frames),
                     header_ok[d])
        with open(out / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(PER_FRAME_FIELDS))
            w.writeheader()
            w.writerows({k: r[k] for k in PER_FRAME_FIELDS} for r in records)
        keys = ("depth_file_equal", "depth_array_equal", "mask_file_equal", "mask_array_equal",
                "candidate_row_equal", "anchors_equal", "all_equal")
        report = {
            "frames": len(records),
            "drives": len(drives_ref),
            "equal_counts": {k: (None if records and records[0][k] is None
                                 else int(sum(bool(r[k]) for r in records))) for k in keys},
            "anchors_compared": not args.no_anchors,
            "anchors_ref_total": int(sum(r["anchors_ref"] or 0 for r in records)),
            "anchors_run_total": int(sum(r["anchors_run"] or 0 for r in records)),
            "csv_headers_equal": all(header_ok.values()),
            "first_mismatches": [f"{r['drive']}/{r['frame']}" for r in records
                                 if not r["all_equal"]][:20],
        }
        report["passed"] = (report["equal_counts"]["all_equal"] == len(records) > 0
                            and report["csv_headers_equal"])
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "input_sha256.json").write_text(json.dumps(hashes, indent=1), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        manifest["extra"] = {"report": report}
        log.info("frames %d, all equal %d, passed: %s", len(records),
                 report["equal_counts"]["all_equal"], report["passed"])
        status = "completed"
    except Exception:
        log.exception("comparison failed")
        raise
    finally:
        write_manifest(out, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", out, status)
    return 0 if status == "completed" and report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
