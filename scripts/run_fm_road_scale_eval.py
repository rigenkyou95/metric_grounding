"""Evaluation of the metric-FM road-scale check (evaluation side; development drives only).

Check ``configs/experiments/fm_road_scale_check.yaml`` (D-A16b). For every completed
``run_fm_road_scale.py`` run given, scores on the ``standard_eigen`` protocol (monodepth2 GT of
the GT cache, Garg crop, 1 < gt < 80, clip [1, 80]), on identical pixels per frame:
``f0`` raw FM depth, ``f1`` / ``f2`` the causal road-plane scales, and the labelled oracles
``oracle_frame`` (per-frame median of gt / Z) and ``oracle_drive`` (one median of gt / Z pooled
over all evaluated pixels of the drive). Applies the decision rule of the config as written.

Every FM depth file is checked against the SHA256 the method run recorded.

Usage:
    python scripts/run_fm_road_scale_eval.py --scale-runs outputs/<a> outputs/<b> ...
        --workers 6 --name fm_road_scale_eval_dev

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, per_frame_metrics.csv, summary.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.eval.bootstrap import cluster_bootstrap  # noqa: E402
from metric_grounding.eval.metrics import positive_valid_mask  # noqa: E402
from metric_grounding.eval.protocols import (STANDARD_EIGEN, evaluate_standard_frame,  # noqa: E402
                                             standard_eigen_mask)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

METRICS = ("AbsRel", "RMSE", "delta1")
METHODS = ("f0", "f1", "f2", "oracle_frame", "oracle_drive")


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def work(job):
    """One (model, drive): pass 1 pools gt / Z for oracle_drive, pass 2 scores all methods."""
    key, d, frames, fm_dir, gt_dir, expected = job
    gtm = load_sparse_maps(Path(gt_dir) / d / "monodepth2.npz")
    used = [f for f in frames if f["frame"] in gtm]

    def depth(fr):
        p = Path(fm_dir) / d / f"{fr}.npy"
        h = sha256_file(p)
        if h != expected[str(p)]:
            raise RuntimeError(f"{p}: SHA256 differs from the method run's record")
        return np.load(p).astype(np.float64), str(p), h

    pooled = []
    for f in used:
        gt = gtm.dense(f["frame"])
        z, _, _ = depth(f["frame"])
        m = standard_eigen_mask(gt, STANDARD_EIGEN) & positive_valid_mask(
            z, STANDARD_EIGEN.pred_min_exclusive)
        if m.sum() >= STANDARD_EIGEN.min_valid_pixels:
            pooled.append((gt[m] / z[m]).astype(np.float32))
    s_drive = float(np.median(np.concatenate(pooled))) if pooled else float("nan")
    rows, hashes = [], {}
    for f in used:
        gt = gtm.dense(f["frame"])
        z, p, h = depth(f["frame"])
        hashes[p] = h
        m = standard_eigen_mask(gt, STANDARD_EIGEN) & positive_valid_mask(
            z, STANDARD_EIGEN.pred_min_exclusive)
        if m.sum() < STANDARD_EIGEN.min_valid_pixels:
            continue
        s_frame = float(np.median(gt[m] / z[m]))
        preds = {"f0": z, "f1": num(f["s_f1"]) * z, "f2": num(f["s_f2"]) * z,
                 "oracle_frame": s_frame * z, "oracle_drive": s_drive * z}
        try:
            r = evaluate_standard_frame(gt, preds, STANDARD_EIGEN)
        except ValueError:
            continue
        row = {"model": key, "drive": d, "date": d[:10], "frame": f["frame"],
               "pixels": r["common_pixels"], "s_f1": num(f["s_f1"]), "s_f2": num(f["s_f2"]),
               "s_oracle_frame": s_frame, "s_oracle_drive": s_drive,
               "f1_valid": int(num(f.get("f1_valid")) == 1),
               "f1_pitch_rad": num(f.get("f1_pitch_rad")), "f1_roll_rad": num(f.get("f1_roll_rad"))}
        for mth in METHODS:
            for mt in METRICS:
                row[f"{mth}_{mt}"] = r[f"{mth}_{mt}"]
            row[f"{mth}_clip_high_frac"] = r[f"{mth}_clip_high_frac"]
        rows.append(row)
    return key, d, rows, hashes


def summarize(rows, cfg, bs):
    out = {}
    for key in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == key]
        cl = [r["drive"] for r in R]
        tab = {"frames": len(R),
               "f1_valid_frac": float(np.mean([r["f1_valid"] for r in R])),
               "f1_median_abs_pitch_deg": float(np.degrees(np.nanmedian(
                   np.abs([r["f1_pitch_rad"] for r in R])))),
               "f1_median_abs_roll_deg": float(np.degrees(np.nanmedian(
                   np.abs([r["f1_roll_rad"] for r in R]))))}
        for mth in METHODS:
            tab[mth] = {mt: float(np.mean([r[f"{mth}_{mt}"] for r in R])) for mt in METRICS}
        a0 = tab["f0"]["AbsRel"]
        for k in ("f1", "f2"):
            tab[f"g_{k}"] = (a0 - tab[k]["AbsRel"]) / a0
            v = np.array([r["f0_AbsRel"] - r[f"{k}_AbsRel"] for r in R])
            tab[f"ci_f0_minus_{k}_AbsRel"] = cluster_bootstrap(
                cl, lambda i, v=v: float(np.mean(v[i])), bs["resamples"], bs["seed"])
        tab["H1_dev"] = (a0 - tab["oracle_frame"]["AbsRel"]) / a0
        dates = {}
        for dt in sorted({r["date"] for r in R}):
            D = [r for r in R if r["date"] == dt]
            dates[dt] = {"frames": len(D), **{m: float(np.mean([r[f"{m}_AbsRel"] for r in D]))
                                              for m in METHODS}}
        tab["per_date_AbsRel"] = dates
        best = "f1" if tab["g_f1"] >= tab["g_f2"] else "f2"
        tab["better_of_f1_f2"] = best
        tab["dates_improved_by_better"] = int(sum(v[best] < v["f0"] for v in dates.values()))
        tab["dates"] = len(dates)
        out[key] = tab
    primary = cfg["models"]["primary"]
    p = out.get(primary)
    decision = {"primary": primary}
    if p is None:
        decision["verdict"] = "primary row missing"
    else:
        g = max(p["g_f1"], p["g_f2"])
        others = [k for k, t in out.items() if k != primary and max(t["g_f1"], t["g_f2"]) >= 0.05]
        if g >= 0.05 and p["dates_improved_by_better"] >= 4:
            verdict = "GO"
        elif p["g_f1"] <= 0 and p["g_f2"] <= 0:
            verdict = "NO_GO" if not others else "NO_GO (primary); non-primary rows >= 0.05: " + \
                ", ".join(others)
        else:
            verdict = "WEAK"
        decision.update({"g_max_primary": g, "dates_improved": p["dates_improved_by_better"],
                         "non_primary_rows_with_g_ge_0.05": others, "verdict": verdict})
    return out, decision


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/experiments/fm_road_scale_check.yaml")
    ap.add_argument("--scale-runs", nargs="+", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    if cfg.get("status") != "fixed":
        raise RuntimeError(f"{cfg_path} is not fixed")
    gt_dir = (REPO / cfg["evaluation"]["gt_cache_run"]).resolve()
    bs = {"resamples": int(cfg["evaluation"]["statistics"]["resamples"]),
          "seed": int(cfg["evaluation"]["statistics"]["seed"])}
    runs, inputs = [], {}
    for r in args.scale_runs:
        rd = (REPO / r).resolve()
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "completed" or m.get("config", {}).get("stage", "fm_road_scale") \
                != "fm_road_scale":
            raise RuntimeError(f"{rd} is not a completed fm_road_scale run")
        rc = load_yaml(rd / "config.yaml")
        if sha256_file(cfg_path) != rc["check_config_sha256"]:
            raise RuntimeError(f"{rd} used another version of the check config")
        key = f"{rc['model']['model']}/{rc['model']['intrinsics']}"
        exp = json.loads((rd / "input_sha256.json").read_text(encoding="utf-8"))
        inputs[str(rd / "per_frame.csv")] = sha256_file(rd / "per_frame.csv")
        inputs[str(rd / "manifest.json")] = sha256_file(rd / "manifest.json")
        runs.append((key, rd, rc, exp))
    keys = [k for k, *_ in runs]
    if len(set(keys)) != len(keys):
        raise RuntimeError("two runs of the same model")
    config = {"stage": "fm_road_scale_eval", "check_config": str(cfg_path),
              "check_config_sha256": sha256_file(cfg_path),
              "scale_runs": {k: str(rd) for k, rd, _, _ in runs},
              "scale_run_manifest_sha256": {k: sha256_file(rd / "manifest.json")
                                            for k, rd, _, _ in runs},
              "gt_cache_run": str(gt_dir), "protocol": "standard_eigen", "bootstrap": bs,
              "workers": args.workers, "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("fm_road_scale_eval")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=bs["seed"])
    status, rows = "failed", []
    t0 = time.perf_counter()
    try:
        jobs = []
        for key, rd, rc, exp in runs:
            pf = read_csv(rd / "per_frame.csv")
            for d in rc["drives"]:
                fr = [r for r in pf if r["drive"] == d]
                jobs.append((key, d, fr, rc["fm_run"], str(gt_dir), exp))
        for d in {j[1] for j in jobs}:
            inputs[str(gt_dir / d / "monodepth2.npz")] = sha256_file(gt_dir / d / "monodepth2.npz")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (key, d, r, h) in enumerate(ex.map(work, jobs)):
                rows += r
                inputs.update(h)
                log.info("%d / %d  %s %s: %d frames (%.0f s)", i + 1, len(jobs), key, d, len(r),
                         time.perf_counter() - t0)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "per_frame_metrics.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tabs, decision = summarize(rows, cfg, bs)
        (run_dir / "summary.json").write_text(json.dumps({"models": tabs, "decision": decision},
                                                         indent=1), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        ids = sorted({f"{r['drive']}/{r['frame']}" for r in rows})
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        for k, t in tabs.items():
            log.info("%s: f0 %.4f f1 %.4f f2 %.4f oracle_frame %.4f oracle_drive %.4f "
                     "g_f1 %.3f g_f2 %.3f", k, t["f0"]["AbsRel"], t["f1"]["AbsRel"],
                     t["f2"]["AbsRel"], t["oracle_frame"]["AbsRel"], t["oracle_drive"]["AbsRel"],
                     t["g_f1"], t["g_f2"])
        log.info("decision: %s", decision)
        status = "completed"
    except Exception:
        log.exception("evaluation failed")
        raise
    finally:
        manifest["extra"] = {"rows": len(rows), "input_files": len(inputs),
                             "wall_s": round(time.perf_counter() - t0, 1)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
