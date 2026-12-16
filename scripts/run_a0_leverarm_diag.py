"""A0-1 post-hoc diagnostic: KITTI I4 after removing the lever-arm offset (evaluation side, CPU).

User 2026-12-16: the raw GT (monodepth2 cache) stores Velodyne x, the annotated GT camera Z; at the aligned
pixel (raw[y, x] ~ ann[y + 1, x + 1]) the frame median of ann - raw is about -0.3 m. A frame oracle scale
absorbs only the mean of this offset, so part of it stays in the raw-GT AbsRel (the I4 denominator). This
diagnostic subtracts the per-frame offset from the raw GT and recomputes I4 (``a0.i4_leverarm_corrected``).

It is labelled ``post_hoc_diagnostic`` and does not enter the A0-1 verdict (plan 3.5), which stays as written.

Inputs: an official A0-1 run (``--a0-run``; its ``kitti_i4_per_frame.csv`` gives the frames and the groups),
the KITTI GT cache, the annotated-depth zip and the depth runs, all from ``configs/experiments/a0_precheck.yaml``.
Integrity gate: the uncorrected I4 recomputed here must match the A0-1 CSV within 1e-9 on every frame.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.kitti_annotated import AnnotatedDepth  # noqa: E402
from metric_grounding.eval import a0_precheck as a0  # noqa: E402
from metric_grounding.eval.crops import crop_mask  # noqa: E402
from metric_grounding.eval.metrics import positive_valid_mask  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/a0_precheck.yaml"
TOL = 1e-9
FLAGS = ("group_a", "group_b", "group_sens")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def med(x) -> float:
    a = np.asarray([v for v in x if np.isfinite(v)], dtype=np.float64)
    return float(np.median(a)) if a.size else float("nan")


def work(job):
    drive, frames, gt_cache, runs, ann_zip, main, lo, hi, min_pixels, ann_shift = job
    gtm = load_sparse_maps(Path(gt_cache) / drive / "monodepth2.npz")
    ann_r = AnnotatedDepth(ann_zip)
    out, hashes = [], {}
    for fr in frames:
        a = ann_r.depth(drive, fr)
        if a is None:
            raise RuntimeError(f"{drive}/{fr}: annotated depth missing")
        a = a.astype(np.float64)
        gt = gtm.dense(fr).astype(np.float64)
        base = crop_mask(*gt.shape, "garg")
        preds = {}
        for v, rd in runs.items():
            dp = Path(rd) / drive / f"{fr}.npy"
            hashes[str(dp)] = sha256_file(dp)
            preds[v] = np.load(dp).astype(np.float64)
            base &= positive_valid_mask(preds[v], 0.0)
        ref = a0.i4_family(preds[main], gt, a, base, lo, hi, 0.1, min_pixels, ann_shift)
        cor = a0.i4_leverarm_corrected(preds[main], gt, a, base, lo, hi, min_pixels, ann_shift)
        out.append({"drive": drive, "frame": fr, "I4": ref["I4"], "ars_raw": ref["ars_raw"],
                    "ars_ann": ref["ars_ann"], **cor})
    ann_r.close()
    return out, hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a0-run", required=True, help="official A0-1 run directory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="a0_leverarm_diag_dev")
    args = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    ind = C["hard_frames"]["indicators"]
    main_v, allv = C["variants"]["main"], list(C["variants"]["all"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    a0_run = Path(args.a0_run).resolve()
    m_in = json.loads((a0_run / "manifest.json").read_text(encoding="utf-8"))
    if m_in.get("status") != "completed":
        raise SystemExit(f"{a0_run} is not a completed run")
    k_gt = (REPO / C["hard_frames"]["kitti"]["gt_cache"]).resolve()
    runs = {v: str((REPO / C["epipolar"]["depth_runs"][v]).resolve()) for v in allv}
    ann_zip = paths["e2_0"]["kitti_depth_annotated_zip"]
    ann_shift = tuple(int(x) for x in ind["ann_shift"])
    lo, hi, min_pixels = 1.0, 80.0, int(ind["min_pixels"])
    i4_csv = a0_run / "kitti_i4_per_frame.csv"
    inputs = {str(p): sha256_file(p) for p in [a0_run / "manifest.json", a0_run / "summary.json", i4_csv,
                                               k_gt / "manifest.json"]}
    inputs[ann_zip] = sha256_file(ann_zip)
    rows = read_csv(i4_csv)
    by_drive = {}
    for r in rows:
        by_drive.setdefault(r["drive"], []).append(r["frame"])

    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    log = logging.getLogger("a0_leverarm")
    rc = {"stage": "a0_leverarm_diag", "label": "post_hoc_diagnostic", "config_file": CONFIG,
          "config_sha256": sha256_file(REPO / CONFIG), "a0_run": str(a0_run),
          "a0_run_manifest_sha256": inputs[str(a0_run / "manifest.json")], "main": main_v,
          "kitti_depth_runs": runs, "ann_shift": list(ann_shift), "min_pixels": min_pixels, "range": [lo, hi]}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=rc, repo_root=REPO)
    status = "failed"
    try:
        jobs = [(d, fr, str(k_gt), runs, ann_zip, main_v, lo, hi, min_pixels, ann_shift)
                for d, fr in sorted(by_drive.items())]
        res = {}
        with ProcessPoolExecutor(args.workers) as ex:
            for (d, *_), (out, hashes) in zip(jobs, ex.map(work, jobs)):
                res[d] = out
                inputs.update(hashes)
                log.info("%s done (%d frames)", d, len(out))
        new = {(r["drive"], r["frame"]): r for d in res for r in res[d]}
        diffs = []
        for r in rows:
            n = new[(r["drive"], r["frame"])]
            a, b = fnum(r["I4"]), n["I4"]
            if np.isfinite(a) != np.isfinite(b):
                raise RuntimeError(f"{r['drive']}/{r['frame']}: I4 finiteness differs from the A0-1 run")
            if np.isfinite(a):
                diffs.append(abs(a - b))
            for f in FLAGS:
                n[f] = int(r[f])
        max_diff = float(max(diffs)) if diffs else 0.0
        if max_diff > TOL:
            raise RuntimeError(f"I4 differs from the A0-1 run by {max_diff}")
        out_rows = [new[(r["drive"], r["frame"])] for r in rows]
        fields = ["drive", "frame", *FLAGS, "delta", "I4", "I4_corr", "ars_raw", "ars_raw_corr", "ars_ann",
                  "n_raw_corr"]
        with open(run_dir / "leverarm_per_frame.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(out_rows)

        def stats(sel):
            return {"frames": len(sel), "I4_median": med([r["I4"] for r in sel]),
                    "I4_corr_median": med([r["I4_corr"] for r in sel]),
                    "delta_median": med([r["delta"] for r in sel]),
                    "ars_raw_median": med([r["ars_raw"] for r in sel]),
                    "ars_raw_corr_median": med([r["ars_raw_corr"] for r in sel])}

        groups = {}
        for f in FLAGS:
            g = [r for r in out_rows if r[f]]
            drives = sorted({r["drive"] for r in g})
            c = [r for r in out_rows if not r[f] and r["drive"] in drives]
            groups[f] = {"group": stats(g), "control": stats(c),
                         "per_drive": {d: stats([r for r in g if r["drive"] == d]) for d in drives}}
        summary = {"label": "post_hoc_diagnostic (not part of the A0-1 verdict)", "a0_run": str(a0_run),
                   "integrity_I4_max_abs_diff": max_diff, "frames": len(out_rows),
                   "all_frames": stats(out_rows), "groups": groups}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        status = "completed"
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
