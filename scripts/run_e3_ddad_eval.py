"""E3-DDAD evaluation stage: per-frame depth metrics of every variant on paired pixels (protocol ddad_e3_v1).

Evaluation entry point (reads ground truth). Inputs: a completed ``run_ddad_gt.py`` run (sparse
DGP-compatible LiDAR depth, E3D-1 passed) and the inference runs of one frame list.

Per frame, valid pixels = GT in range and a finite positive prediction in **every** variant (paired
pixels, CLAUDE.md 6); a frame needs >= 50 of them. GT and predictions are clipped to the range
before metrics. Two ranges: primary 1 < gt < 80 (clip [1, 80]); sensitivity 1 < gt <= 200
(clip [1, 200]). Per variant and frame: AbsRel, RMSE, delta1, log-scale bias median(log pred -
log gt), oracle scale s* = median(gt / pred) (on clipped values), AbsRel after s*, fraction of
predictions clipped at the lower / upper bound.

Usage (mg-repro):
    python scripts/run_e3_ddad_eval.py --gt <run> --inference-runs <runs> --workers 6

Output: outputs/<YYYYMMDD-HHMMSS>_e3_ddad_eval_<role>/ manifest.json, config.yaml, run.log,
    input_sha256.json, metrics_per_frame.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

RANGES = {"r80": (1.0, 80.0, False), "r200": (1.0, 200.0, True)}   # (lo, hi, hi inclusive)
MIN_VALID = 50


def frame_metrics(pred: np.ndarray, gt: np.ndarray, lo: float, hi: float) -> dict:
    """Metrics on already-paired pixels; pred and gt are clipped to [lo, hi] here."""
    p, g = np.clip(pred.astype(np.float64), lo, hi), np.clip(gt.astype(np.float64), lo, hi)
    ratio = np.maximum(p / g, g / p)
    s_star = float(np.median(g / p))
    lp = np.log(p) - np.log(g)
    return {"abs_rel": float(np.mean(np.abs(p - g) / g)), "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "delta1": float(np.mean(ratio < 1.25)), "log_bias": float(np.median(lp)),
            "s_star": s_star, "abs_rel_oracle_s": float(np.mean(np.abs(np.clip(s_star * pred, lo, hi) - g) / g)),
            "clip_lo_frac": float(np.mean(pred <= lo)), "clip_hi_frac": float(np.mean(pred >= hi))}


def paired_mask(gt: np.ndarray, preds, lo: float, hi: float, hi_inclusive: bool) -> np.ndarray:
    ok = (gt > lo) & ((gt <= hi) if hi_inclusive else (gt < hi))
    for p in preds:
        ok &= np.isfinite(p) & (p > 0)
    return ok


def work(job):
    scene, sids, gt_dir, runs = job
    rows, hashes = [], {}
    for sid in sids:
        gp = Path(gt_dir) / scene / f"{sid:04d}.npz"
        hashes[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            idx, gt = z["idx"], z["depth"].astype(np.float64)
        preds = {}
        for v, rd in runs.items():
            dp = Path(rd) / scene / f"{sid:04d}.npz"
            hashes[str(dp)] = sha256_file(dp)
            with np.load(dp) as z:
                preds[v] = z["depth"].reshape(-1)[idx].astype(np.float64)
        for rname, (lo, hi, inc) in RANGES.items():
            ok = paired_mask(gt, preds.values(), lo, hi, inc)
            n = int(ok.sum())
            for v, p in preds.items():
                row = {"range": rname, "variant": v, "scene": scene, "sample_idx": sid, "n_valid": n,
                       "frame_valid": int(n >= MIN_VALID),
                       "own_invalid_px": int((~(np.isfinite(p) & (p > 0)) & (gt > lo)).sum())}
                if n >= MIN_VALID:
                    row.update(frame_metrics(p[ok], gt[ok], lo, hi))
                rows.append(row)
    return scene, rows, hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gt", required=True)
    ap.add_argument("--inference-runs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    gdir = Path(a.gt).resolve()
    gman = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    if gman["status"] != "completed" or not gman["extra"]["e3d1"]["all_pass"]:
        raise SystemExit("GT run incomplete or E3D-1 not passed")
    fdir = Path(load_yaml(gdir / "config.yaml")["frames_run"])
    fsha = sha256_file(fdir / "frames.csv")
    runs, role = {}, None
    for rd in a.inference_runs:
        rd = Path(rd).resolve()
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        c = load_yaml(rd / "config.yaml")
        if m["status"] != "completed" or c["frames_csv_sha256"] != fsha:
            raise SystemExit(f"{rd}: not a completed run of the GT run's frame list")
        role = role or c["role"]
        if c["role"] != role:
            raise SystemExit("runs of different roles")
        runs[f"{c['model']}_{c['camera']}"] = str(rd)
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == role]
    by_scene = {}
    for r in frames:
        by_scene.setdefault(r["scene"], []).append(int(r["sample_idx"]))
    name = a.name or f"e3_ddad_eval_{'dev' if role == 'development' else 'test'}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("e3_eval")
    cfg = {"stage": "e3_ddad_eval", "protocol": "ddad_e3_v1 (draft)", "ranges": {k: list(v) for k, v in RANGES.items()},
           "min_valid_pixels": MIN_VALID, "paired_pixels": "valid in every variant", "gt_run": str(gdir),
           "inference_runs": runs, "role": role}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(gdir / "manifest.json"): sha256_file(gdir / "manifest.json"),
              **{str(Path(d) / "manifest.json"): sha256_file(Path(d) / "manifest.json") for d in runs.values()}}
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
    status, rows = "failed", []
    try:
        jobs = [(sc, sids, str(gdir), runs) for sc, sids in by_scene.items()]
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (sc, rws, hs) in enumerate(ex.map(work, jobs)):
                rows += rws
                inputs.update(hs)
                log.info("%d / %d scenes (%s)", i + 1, len(jobs), sc)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "metrics_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), **({"metrics_csv_sha256": sha256_file(run_dir / "metrics_per_frame.csv")}
                                                   if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
