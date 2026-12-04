"""Compare a prediction run with reference predictions (reproduction check, no GT).

``--run``: a completed ``run_fm_inference.py`` run (``<drive>/<frame>.npy``).
``--ref``: a reference directory; ``--ref-layout`` says how its files are named:
  ``short``     <ref>/<0005>/<frame>.npy            (legacy UniDepthV2 baseline)
  ``dav2metric`` <ref[drive]>/<frame>_raw_depth_meter.npy  (legacy DA-V2 Metric cache;
                 ``--ref`` is then the paths.yaml key ``legacy.cached_dav2_metric``)
Per common frame: dtype/shape equality, bitwise equality, max abs and max rel difference.

Output: outputs/<YYYYMMDD-HHMMSS>_compare_pred_<name>/ (manifest, per_frame.csv, summary.json)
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

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def ref_path(layout, ref, paths, drive, frame) -> Path:
    if layout == "short":
        return Path(ref) / drive.split("_")[4] / f"{frame}.npy"
    if layout == "dav2metric":
        return Path(paths["legacy"]["cached_dav2_metric"][drive]) / f"{frame}_raw_depth_meter.npy"
    raise ValueError(layout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--ref-layout", required=True, choices=["short", "dav2metric"])
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    run = (REPO / args.run).resolve()
    run_manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if run_manifest["status"] != "completed":
        raise RuntimeError("prediction run did not complete")
    config = {"stage": "compare_predictions", "run": str(run), "ref": args.ref,
              "ref_layout": args.ref_layout,
              "run_manifest_sha256": sha256_file(run / "manifest.json")}
    out = make_run_dir(REPO / paths["outputs_root"], f"compare_pred_{args.name}")
    dump_yaml(config, out / "config.yaml")
    manifest = build_manifest(run_name=f"compare_pred_{args.name}", argv=sys.argv,
                              config=config, repo_root=REPO, checkpoints={}, seed=None)
    rows = []
    for drive_dir in sorted(p for p in run.iterdir() if p.is_dir()):
        for f in sorted(drive_dir.glob("*.npy")):
            rp = ref_path(args.ref_layout, args.ref, paths, drive_dir.name, f.stem)
            if not rp.is_file():
                rows.append({"drive": drive_dir.name, "frame": f.stem, "ref_exists": False})
                continue
            a = np.load(f, allow_pickle=False)
            b = np.load(rp, allow_pickle=False)
            row = {"drive": drive_dir.name, "frame": f.stem, "ref_exists": True,
                   "dtype_equal": a.dtype == b.dtype, "shape_equal": a.shape == b.shape,
                   "bitwise_equal": a.dtype == b.dtype and a.shape == b.shape
                   and a.tobytes() == b.tobytes()}
            if a.shape == b.shape:
                a64, b64 = a.astype(np.float64), b.astype(np.float64)
                both = np.isfinite(a64) & np.isfinite(b64) & (b64 > 0)
                d = np.abs(a64[both] - b64[both])
                row.update(finite_pattern_equal=bool(np.array_equal(np.isfinite(a64),
                                                                     np.isfinite(b64))),
                           max_abs=float(d.max()), mean_abs=float(d.mean()),
                           max_rel=float((d / b64[both]).max()),
                           mean_rel=float((d / b64[both]).mean()))
            rows.append(row)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("drive", "frame"), k))
    with open(out / "per_frame.csv", "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    cmp = [r for r in rows if r.get("ref_exists") and r.get("shape_equal")]
    summary = {"frames": len(rows), "with_reference": sum(bool(r.get("ref_exists")) for r in rows),
               "compared": len(cmp),
               "bitwise_equal": sum(r["bitwise_equal"] for r in cmp),
               "finite_pattern_equal": sum(r["finite_pattern_equal"] for r in cmp),
               "max_abs": max((r["max_abs"] for r in cmp), default=None),
               "max_rel": max((r["max_rel"] for r in cmp), default=None),
               "mean_of_mean_rel": float(np.mean([r["mean_rel"] for r in cmp])) if cmp else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest["extra"] = {"summary": summary}
    write_manifest(out, finalize_manifest(manifest, "completed"))
    print(json.dumps(summary), "\nrun directory:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
