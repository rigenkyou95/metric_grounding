"""P1 sigma direction check on DDAD dev (evaluation side, CPU only; plan ``docs/p1/p1bc_plan.md`` Section 1.2).

Config ``configs/experiments/p1_sigma_direction.yaml``. The pixel pairing is taken from the official R1 decomposition
run (its GT run, its seven inference runs, the E3 ``paired_mask`` and ``frame_metrics``), so the full-frame
correlations reproduce R1's ``sigma_rho_scaled`` / ``sigma_rho_raw``.

Integrity gate T0: on every frame and UniDepthV2 variant, ``rho_log_s`` and ``rho_log_raw`` must equal the R1 values
(|diff| <= t0_tolerance, NaN on both sides counts as equal); otherwise the run is marked failed.

Usage (mg-repro):
    python scripts/run_p1_sigma_direction.py --workers 6

Output: outputs/<YYYYMMDD-HHMMSS>_p1_sigma_direction_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    sigma_direction_per_frame.csv, hist2d.npz, summary.json, t0_check.json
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

from metric_grounding.eval import sigma_direction as sd  # noqa: E402
from metric_grounding.eval.bootstrap import cluster_bootstrap  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from run_e3_ddad_eval import frame_metrics, paired_mask  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "p1_sigma_direction.yaml"


def work(job):
    scene, sids, gt_dir, runs, variants, rng, bands, cuts, min_px = job
    lo, hi, hi_inc = float(rng["lo"]), float(rng["hi"]), bool(rng["hi_inclusive"])
    rows, hashes = [], {}
    hist = {v: {k: None for k in ("e_lin", "e_log_s")} for v in variants}
    for sid in sids:
        gp = Path(gt_dir) / scene / f"{sid:04d}.npz"
        hashes[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            idx, gt, width = z["idx"], z["depth"].astype(np.float64), int(z["shape"][1])
        preds, sig = {}, {}
        for v, rd in runs.items():
            dp = Path(rd) / scene / f"{sid:04d}.npz"
            hashes[str(dp)] = sha256_file(dp)
            with np.load(dp) as z:
                preds[v] = z["depth"].reshape(-1)[idx].astype(np.float64)
                if v in variants:
                    sig[v] = z["sigma_q"].astype(np.float32)
        ok = paired_mask(gt, preds.values(), lo, hi, hi_inc)
        n = int(ok.sum())
        for v in variants:
            row = {"variant": v, "scene": scene, "sample_idx": sid, "n_valid": n, "frame_valid": int(n >= min_px)}
            if n >= min_px:
                s_star = frame_metrics(preds[v][ok], gt[ok], lo, hi)["s_star"]
                s = sd.lookup_sigma(sig[v], idx[ok], width)
                row["s_star"] = s_star
                row.update(sd.sigma_direction_frame(s, preds[v][ok], gt[ok], lo, hi, s_star, bands, cuts, min_px))
                h = sd.frame_histograms(s, preds[v][ok], gt[ok], lo, hi, s_star)
                for k in h:
                    hist[v][k] = h[k] if hist[v][k] is None else hist[v][k] + h[k]
            rows.append(row)
    return scene, rows, hashes, hist


def frame_median_ci(rows, key, B, seed):
    vals = np.array([float(r[key]) if r.get(key, "") not in ("", None) else np.nan for r in rows])
    scenes = [r["scene"] for r in rows]

    def stat(i):
        x = vals[i]
        return float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")

    ci = cluster_bootstrap(scenes, stat, B, seed)
    fin = vals[np.isfinite(vals)]
    return {"median": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"], "frames": int(fin.size),
            "frac_pos": float(np.mean(fin > 0)) if fin.size else float("nan")}


def t0_check(rows, r1_rows, tol):
    ref = {(r["variant"], r["scene"], str(int(r["sample_idx"]))): r for r in r1_rows if r["range"] == "r80"}
    worst, bad, missing, checked = {}, 0, 0, 0
    for r in rows:
        e = ref.get((r["variant"], r["scene"], str(int(r["sample_idx"]))))
        if e is None:
            missing += 1
            continue
        for mine, theirs in (("rho_log_s", "sigma_rho_scaled"), ("rho_log_raw", "sigma_rho_raw")):
            a = r.get(mine, "")
            b = e.get(theirs, "")
            fa = float(a) if a not in ("", None) else float("nan")
            fb = float(b) if b not in ("", None) else float("nan")
            if math.isnan(fa) and math.isnan(fb):
                continue
            d = abs(fa - fb) if not (math.isnan(fa) or math.isnan(fb)) else math.inf
            worst[mine] = max(worst.get(mine, 0.0), d)
            bad += int(not d <= tol)
            checked += 1
    return {"rows": len(rows), "missing_in_r1": missing, "values_checked": checked, "violations": bad,
            "max_abs_diff": worst, "tolerance": tol, "pass": bad == 0 and missing == 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    r1 = (REPO / C["r1_decomp_run"]).resolve()
    r1m = json.loads((r1 / "manifest.json").read_text(encoding="utf-8"))
    r1c = load_yaml(r1 / "config.yaml")
    if r1m["status"] != "completed" or r1c["role"] != "development":
        raise SystemExit("R1 decomposition run is not a completed development run")
    if r1m["extra"]["decomp_csv_sha256"] != sha256_file(r1 / "decomp_per_frame.csv"):
        raise SystemExit("R1 decomposition CSV changed")
    gdir, runs = Path(r1c["gt_run"]), dict(r1c["inference_runs"])
    variants = list(C["variants"])
    rng = r1c["decomposition"]["ranges"][C["range"]]
    fdir = Path(load_yaml(gdir / "config.yaml")["frames_run"])
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == "development"]
    by_scene = {}
    for r in frames:
        by_scene.setdefault(r["scene"], []).append(int(r["sample_idx"]))

    run_dir = make_run_dir(REPO / paths["outputs_root"], "p1_sigma_direction_dev")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("p1_sigma")
    cfg = {"stage": "p1_sigma_direction", "config_file": str(CONFIG.relative_to(REPO)),
           "config_sha256": sha256_file(CONFIG), **C, "gt_run": str(gdir), "inference_runs": runs,
           "range_values": rng, "r1_decomp_run_resolved": str(r1)}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(r1 / "manifest.json"): sha256_file(r1 / "manifest.json"),
              str(r1 / "decomp_per_frame.csv"): r1m["extra"]["decomp_csv_sha256"],
              str(gdir / "manifest.json"): sha256_file(gdir / "manifest.json"),
              **{str(Path(d) / "manifest.json"): sha256_file(Path(d) / "manifest.json") for d in runs.values()}}
    manifest = build_manifest(run_name="p1_sigma_direction_dev", argv=sys.argv, config=cfg, repo_root=REPO,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
    status, rows, t0 = "failed", [], None
    hist = {v: {"e_lin": None, "e_log_s": None} for v in variants}
    try:
        bands = [tuple(b) for b in C["bands"]]
        jobs = [(sc, sids, str(gdir), runs, variants, rng, bands, tuple(C["sigma_cuts"]), int(C["min_px"]))
                for sc, sids in by_scene.items()]
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (sc, rws, hs, hh) in enumerate(ex.map(work, jobs)):
                rows += rws
                inputs.update(hs)
                for v in variants:
                    for k, h in hh[v].items():
                        if h is not None:
                            hist[v][k] = h if hist[v][k] is None else hist[v][k] + h
                log.info("%d / %d scenes (%s)", i + 1, len(jobs), sc)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "sigma_direction_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(run_dir / "hist2d.npz", sigma_edges=sd.SIGMA_EDGES, e_lin_edges=sd.E_LIN_EDGES,
                            e_log_edges=sd.E_LOG_EDGES,
                            **{f"{v}__{k}": hist[v][k] for v in variants for k in ("e_lin", "e_log_s")})
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        with open(r1 / "decomp_per_frame.csv", newline="", encoding="utf-8") as f:
            t0 = t0_check(rows, list(csv.DictReader(f)), float(C["t0_tolerance"]))
        (run_dir / "t0_check.json").write_text(json.dumps(t0, indent=1), encoding="utf-8")
        log.info("T0: %s", t0)
        if not t0["pass"]:
            raise RuntimeError("T0 failed: full-frame correlations differ from R1")

        B, seed = int(C["bootstrap"]["resamples"]), int(C["bootstrap"]["seed"])
        summary = {}
        for v in variants:
            vr = [r for r in rows if r["variant"] == v and int(r["frame_valid"]) == 1]
            keys = ["rho_lin", "rho_log_s", "rho_log_raw", "rho_depth"]
            keys += [f"band{k}_{m}" for k in range(len(bands)) for m in ("rho_lin", "rho_log_s")]
            keys += [f"{s}_{m}" for s in ("seg_le0", "seg_mid", "seg_gt05")
                     for m in ("frac", "med_e_lin", "med_e_log_s")]
            S = {k: frame_median_ci(vr, k, B, seed) for k in keys}
            bm = [S[f"band{k}_rho_lin"] for k in range(len(bands))]
            S["verdict"] = sd.direction_verdict([b["median"] for b in bm], [b["lo"] for b in bm],
                                                [b["hi"] for b in bm], int(C["verdict_min_bands"]))
            pooled = {}
            for k, edges in (("e_lin", sd.E_LIN_EDGES), ("e_log_s", sd.E_LOG_EDGES)):
                h = hist[v][k]
                dc = sd.decile_curve(h, edges)
                dc["sign_changes"] = sd.sign_changes(dc["median_error"])
                pooled[k] = dc
                seg_counts = {}
                marg = h.sum(axis=1)
                c0 = int(np.searchsorted(sd.SIGMA_EDGES, float(C["sigma_cuts"][0]), side="right"))
                c1 = int(np.searchsorted(sd.SIGMA_EDGES, float(C["sigma_cuts"][1]), side="right"))
                for name, (i0, i1) in {"seg_le0": (0, c0), "seg_mid": (c0, c1), "seg_gt05": (c1, marg.size)}.items():
                    seg_counts[name] = {"share": float(marg[i0:i1].sum() / marg.sum()),
                                        "median_error": sd.hist_median(h[i0:i1].sum(axis=0), edges)}
                pooled[k]["segments_pooled"] = seg_counts
            m05 = sd.coarse(hist[v]["e_lin"].sum(axis=1), 5)
            pooled["sigma_hist_005"] = {"lo": -8.0, "width": 0.05, "counts": m05.tolist(),
                                        "peaks": sd.histogram_peaks(m05)}
            S["pooled"] = pooled
            summary[v] = S
            log.info("%s: verdict=%s rho_depth=%.3f rho_lin=%.3f peaks=%d deciles sign changes e_lin=%d",
                     v, S["verdict"], S["rho_depth"]["median"], S["rho_lin"]["median"],
                     pooled["sigma_hist_005"]["peaks"], pooled["e_lin"]["sign_changes"])
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), "t0": t0,
                             **({"csv_sha256": sha256_file(run_dir / "sigma_direction_per_frame.csv")}
                                if (run_dir / "sigma_direction_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
