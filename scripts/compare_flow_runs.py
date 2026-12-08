"""Determinism check for the flow stage (T7): compare two ``run_flow.py`` runs pair by pair.

Every pair of ``--run`` (usually a re-run on a subset, ``--max-frames``) must exist in
``--reference`` with byte-identical sparse (and, where both have one, dense) files. For a
pair whose bytes differ, the arrays are compared and the largest absolute difference per array
is recorded, so a container difference is told apart from a numerical one.

Both runs must be completed, use the same weights SHA256, method-config SHA256 and
vendored-code hashes, and the stored ``pairs.csv`` SHA256 must match the files on disk.

Usage:
    python scripts/compare_flow_runs.py --run outputs/<subset run> --reference outputs/<full run>
Output: outputs/<YYYYMMDD-HHMMSS>_<name>/ with manifest.json, comparison.csv, summary.json.
Exit code 0 only if every pair is byte-identical.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def read_pairs(run: Path):
    out = {}
    for p in sorted(run.glob("*/pairs.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[(r["drive"], r["frame_t"], int(r["gap"]))] = r
    return out


def max_abs_diff(a: bytes, b: bytes):
    with np.load(io.BytesIO(a)) as za, np.load(io.BytesIO(b)) as zb:
        if sorted(za.files) != sorted(zb.files):
            return {"keys_differ": True}
        out = {}
        for k in za.files:
            x, y = za[k].astype(np.float64), zb[k].astype(np.float64)
            if x.shape != y.shape:
                out[k] = "shape"
                continue
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.abs(np.where(both_nan, 0.0, x - y))
            out[k] = float(np.nanmax(d)) if d.size else 0.0
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--name", default="compare_flow_runs")
    args = ap.parse_args()
    run, ref = (REPO / args.run).resolve(), (REPO / args.reference).resolve()
    man = {}
    for k, d in (("run", run), ("reference", ref)):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m["status"] != "completed":
            raise RuntimeError(f"{d} is not completed")
        man[k] = m
    for key in ("method_config_sha256", "vendored_code"):
        if man["run"]["config"][key] != man["reference"]["config"][key]:
            raise RuntimeError(f"runs differ in {key}")
    if man["run"]["checkpoints"]["sea_raft"]["sha256"] != \
            man["reference"]["checkpoints"]["sea_raft"]["sha256"]:
        raise RuntimeError("runs use different weights")

    out_dir = make_run_dir(REPO / load_yaml(REPO / "configs/paths.yaml")["outputs_root"],
                           args.name)
    manifest = build_manifest(run_name=args.name, argv=sys.argv,
                              config={"run": str(run), "reference": str(ref),
                                      "run_manifest_sha256": sha256_file(run / "manifest.json"),
                                      "reference_manifest_sha256":
                                          sha256_file(ref / "manifest.json")},
                              repo_root=REPO)
    rp, fp = read_pairs(run), read_pairs(ref)
    rows, n_equal, n_missing = [], 0, 0
    for key, r in sorted(rp.items()):
        drive, frame, gap = key
        rec = {"drive": drive, "frame_t": frame, "gap": gap}
        if key not in fp:
            rec["status"] = "missing_in_reference"
            n_missing += 1
            rows.append(rec)
            continue
        ok = True
        for kind, col in (("sparse", "sparse_sha256"), ("dense", "dense_sha256")):
            if not r[col] or not fp[key][col]:
                rec[f"{kind}_equal"] = ""
                continue
            a = (run / drive / f"{kind}_g{gap}" / f"{frame}.npz").read_bytes()
            b = (ref / drive / f"{kind}_g{gap}" / f"{frame}.npz").read_bytes()
            if sha256_bytes(a) != r[col] or sha256_bytes(b) != fp[key][col]:
                raise RuntimeError(f"{key} {kind}: file hash differs from pairs.csv")
            eq = a == b
            rec[f"{kind}_equal"] = eq
            if not eq:
                rec[f"{kind}_max_abs_diff"] = json.dumps(max_abs_diff(a, b))
                ok = False
        rec["status"] = "equal" if ok else "different"
        n_equal += ok
        rows.append(rec)
    fields = ["drive", "frame_t", "gap", "status", "sparse_equal", "dense_equal",
              "sparse_max_abs_diff", "dense_max_abs_diff"]
    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {"pairs_compared": len(rows), "equal": n_equal, "missing": n_missing,
               "different": len(rows) - n_equal - n_missing,
               "dense_compared": sum(1 for r in rows if r.get("dense_equal") != ""
                                     and "dense_equal" in r),
               "passed": n_equal == len(rows) and len(rows) > 0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    manifest["extra"] = summary
    write_manifest(out_dir, finalize_manifest(manifest, "completed"))
    print(json.dumps(summary), out_dir)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
