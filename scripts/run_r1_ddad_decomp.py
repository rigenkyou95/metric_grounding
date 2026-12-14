"""R1 step A: failure decomposition of every variant on the DDAD development frames (evaluation side).

Plan ``docs/r1/r1_ddad_plan.md`` step A, config ``configs/experiments/r1_ddad_explore.yaml``.
Reads the E3 GT run and the seven inference runs; per frame and range, the paired pixels are built
exactly as in ``scripts/run_e3_ddad_eval.py`` (same functions, imported), the E3 metrics are
recomputed with the E3 function, and the oracle ladder of ``eval/failure_decomp.py`` is added.

Option O1 (user decision 2026-12-15): for the UniDepthV2 variants, the per-pixel Spearman correlation of
the stored quarter-resolution sigma with |log p - log g| before and after the frame oracle scale.

Integrity gate T0: every recomputed E3 column must match the E3 evaluation run within the config
tolerance on every row; otherwise the run is marked failed (its CSV is kept for diagnosis).

Usage (mg-repro):
    python scripts/run_r1_ddad_decomp.py --workers 6

Output: outputs/<YYYYMMDD-HHMMSS>_r1_ddad_decomp_dev/ manifest.json, config.yaml, run.log,
    input_sha256.json, decomp_per_frame.csv, t0_check.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from metric_grounding.eval.failure_decomp import frame_ladder, sigma_error_spearman  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.utils.r1_inputs import gate_test, role_inputs, run_suffix  # noqa: E402
from run_e3_ddad_eval import frame_metrics, paired_mask  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "r1_ddad_explore.yaml"
E3_COLS = ["n_valid", "frame_valid", "abs_rel", "rmse", "delta1", "log_bias", "s_star", "abs_rel_oracle_s",
           "clip_lo_frac", "clip_hi_frac"]


def work(job):
    scene, sids, gt_dir, runs, ranges, min_band, min_valid = job
    rows, hashes = [], {}
    for sid in sids:
        gp = Path(gt_dir) / scene / f"{sid:04d}.npz"
        hashes[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            idx, gt, width = z["idx"], z["depth"].astype(np.float64), int(z["shape"][1])
        preds, sigmas = {}, {}
        for v, rd in runs.items():
            dp = Path(rd) / scene / f"{sid:04d}.npz"
            hashes[str(dp)] = sha256_file(dp)
            with np.load(dp) as z:
                preds[v] = z["depth"].reshape(-1)[idx].astype(np.float64)
                if "sigma_q" in z.files:
                    sigmas[v] = z["sigma_q"].astype(np.float32)
        for rname, r in ranges.items():
            lo, hi = float(r["lo"]), float(r["hi"])
            ok = paired_mask(gt, preds.values(), lo, hi, bool(r["hi_inclusive"]))
            n = int(ok.sum())
            for v, p in preds.items():
                row = {"range": rname, "variant": v, "scene": scene, "sample_idx": sid, "n_valid": n,
                       "frame_valid": int(n >= min_valid)}
                if n >= min_valid:
                    row.update(frame_metrics(p[ok], gt[ok], lo, hi))
                    row.update(frame_ladder(p[ok], gt[ok], lo, hi, [tuple(b) for b in r["bands"]], min_band))
                    if v in sigmas:      # option O1: UniDepthV2 sigma vs pixel error
                        row.update(sigma_error_spearman(sigmas[v], idx[ok], width, p[ok], gt[ok], lo, hi,
                                                        row["s_star"]))
                rows.append(row)
    return scene, rows, hashes


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def t0_check(rows, e3_rows, tol: float) -> dict:
    ref = {(r["range"], r["variant"], r["scene"], str(int(r["sample_idx"]))): r for r in e3_rows}
    worst, bad, missing = {}, 0, 0
    for r in rows:
        k = (r["range"], r["variant"], r["scene"], str(int(r["sample_idx"])))
        e = ref.get(k)
        if e is None:
            missing += 1
            continue
        for c in E3_COLS:
            a, b = r.get(c, ""), e.get(c, "")
            if a in ("", None) and b in ("", None):
                continue
            d = abs(float(a) - float(b)) if a not in ("", None) and b not in ("", None) else math.inf
            worst[c] = max(worst.get(c, 0.0), d)
            bad += int(not d <= tol)
        if "abs_rel_raw" in r:
            d = abs(r["abs_rel_raw"] - r["abs_rel"])
            worst["ladder_raw_vs_e3"] = max(worst.get("ladder_raw_vs_e3", 0.0), d)
            bad += int(not d <= tol)
    return {"rows": len(rows), "e3_rows": len(e3_rows), "missing_in_e3": missing,
            "extra_in_e3": len(e3_rows) - (len(rows) - missing), "violations": bad,
            "max_abs_diff": worst, "tolerance": tol,
            "pass": bad == 0 and missing == 0 and len(e3_rows) == len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--role", default="development", choices=["development", "test"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    cfg_all = load_yaml(CONFIG)
    if a.role == "test":
        gate_test(REPO, cfg_all, CONFIG)     # plan step E: v2 list committed, config hash declared, clean tree
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    inp = role_inputs(cfg_all, a.role)
    gdir = (REPO / inp["gt_run"]).resolve()
    edir = (REPO / inp["eval_run"]).resolve()
    gman = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    if gman["status"] != "completed" or not gman["extra"]["e3d1"]["all_pass"]:
        raise SystemExit("GT run incomplete or E3D-1 not passed")
    eman = json.loads((edir / "manifest.json").read_text(encoding="utf-8"))
    if eman["status"] != "completed" or eman["extra"]["metrics_csv_sha256"] != sha256_file(edir / "metrics_per_frame.csv"):
        raise SystemExit("E3 eval run incomplete or changed")
    fdir = Path(load_yaml(gdir / "config.yaml")["frames_run"])
    fsha = sha256_file(fdir / "frames.csv")
    runs = {}
    for v, rd in inp["inference_runs"].items():
        rd = (REPO / rd).resolve()
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        c = load_yaml(rd / "config.yaml")
        if m["status"] != "completed" or c["frames_csv_sha256"] != fsha or c["role"] != a.role:
            raise SystemExit(f"{rd}: not a completed {a.role} run of the GT run's frame list")
        if f"{c['model']}_{c['camera']}" != v:
            raise SystemExit(f"{rd}: variant mismatch with the config key {v}")
        runs[v] = str(rd)
    if load_yaml(edir / "config.yaml")["inference_runs"] != runs:
        raise SystemExit("config inference runs differ from the E3 eval run's inputs")
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == a.role]
    by_scene = {}
    for r in frames:
        by_scene.setdefault(r["scene"], []).append(int(r["sample_idx"]))

    dec = cfg_all["decomposition"]
    name = a.name or f"r1_ddad_decomp_{run_suffix(a.role)}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("r1_decomp")
    cfg = {"stage": "r1_ddad_decomp", "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
           "decomposition": dec, "gt_run": str(gdir), "eval_run": str(edir), "inference_runs": runs, "role": a.role,
           "e3_functions": "scripts/run_e3_ddad_eval.py frame_metrics, paired_mask (imported)"}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(gdir / "manifest.json"): sha256_file(gdir / "manifest.json"),
              str(edir / "manifest.json"): sha256_file(edir / "manifest.json"),
              str(edir / "metrics_per_frame.csv"): eman["extra"]["metrics_csv_sha256"],
              str(REPO / "scripts" / "run_e3_ddad_eval.py"): sha256_file(REPO / "scripts" / "run_e3_ddad_eval.py"),
              **{str(Path(d) / "manifest.json"): sha256_file(Path(d) / "manifest.json") for d in runs.values()}}
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
    status, rows, t0 = "failed", [], None
    try:
        jobs = [(sc, sids, str(gdir), runs, dec["ranges"], int(dec["min_band_px"]), int(dec["min_valid_pixels"]))
                for sc, sids in by_scene.items()]
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (sc, rws, hs) in enumerate(ex.map(work, jobs)):
                rows += rws
                inputs.update(hs)
                log.info("%d / %d scenes (%s)", i + 1, len(jobs), sc)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "decomp_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        t0 = t0_check(rows, read_csv(edir / "metrics_per_frame.csv"), float(dec["t0_tolerance"]))
        (run_dir / "t0_check.json").write_text(json.dumps(t0, indent=1), encoding="utf-8")
        log.info("T0: pass=%s violations=%d max_abs_diff=%s", t0["pass"], t0["violations"], t0["max_abs_diff"])
        if not t0["pass"]:
            raise RuntimeError("T0 integrity gate failed: recomputed E3 columns differ from the E3 eval run")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), "t0": t0,
                             **({"decomp_csv_sha256": sha256_file(run_dir / "decomp_per_frame.csv")}
                                if (run_dir / "decomp_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
