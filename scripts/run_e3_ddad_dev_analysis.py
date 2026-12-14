"""E3-DDAD development analysis (evaluation side): q80 thresholds, dev AUROCs, C3 ratio r, CRC preview.

Everything here is computed on the development scenes and is used to freeze the E3-DDAD config;
none of it is a test result. Inputs: a completed ``run_e3_ddad_eval.py`` run and a completed
``run_e3_ddad_signals.py`` run of the same frame list (development role).

Per variant (primary range r80, frames with >= 50 paired pixels):
- tau_q80 = 80th percentile (numpy linear) of AbsRel; positive rates at q80, 0.10, 0.15, delta1 < 0.5;
- AUROC (larger = failure) of every signal on the frames with a valid F1 plane (V0 rule), scene
  cluster bootstrap CI (descriptive: 2,000 resamples, seed 20261208); B2 in both directions;
  combinations by leave-one-scene-out logistic regression (l2 = 1, V0);
- C3: r = std(log s*) / (1.4826 MAD(log s_F1 - log s*));
- C4 preview (in-sample on dev, optimistic): CRC threshold at alpha = 0.05 with scenes as units,
  accepted fraction for S1, S3, S1+S3 and the best baseline.

Usage (mg-repro):
    python scripts/run_e3_ddad_dev_analysis.py --eval <run> --signals <run>
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.crc import acceptance, crc_threshold  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, auroc_ci, lodo_probabilities  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

RESAMPLES, SEED, L2, ALPHA = 2000, 20261208, 1.0, 0.05
SIGNALS = ["s1", "s3", "s5", "s6", "b1_flip_median", "b1_flip_p90", "s2_full_mean", "s2_full_p90",
           "s2_road_mean_q", "s2_road_p90_q"]
B2 = ["b2_lum_mean", "b2_lap_var", "b2_sat_frac"]
COMBOS = {"s1+s3": ["s1", "s3"], "s1+s3+b1": ["s1", "s3", "b1_flip_median"],
          "s2+s1": ["s2_full_mean", "s1"], "s2+s3": ["s2_full_mean", "s3"],
          "s2+s1+s3": ["s2_full_mean", "s1", "s3"]}


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def c3_ratio(log_s_star: np.ndarray, log_s_f1: np.ndarray) -> dict:
    res = log_s_f1 - log_s_star
    spread = float(np.std(log_s_star))
    noise = float(1.4826 * np.median(np.abs(res - np.median(res))))
    return {"std_log_s_star": spread, "robust_std_residual": noise, "median_residual": float(np.median(res)),
            "r": spread / noise if noise > 0 else float("inf")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--name", default="e3_ddad_dev_analysis")
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    ed, sd = Path(a.eval).resolve(), Path(a.signals).resolve()
    em, sm = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (ed, sd))
    if em["status"] != "completed" or em["extra"]["metrics_csv_sha256"] != sha256_file(ed / "metrics_per_frame.csv"):
        raise SystemExit("eval run incomplete or changed")
    if sm["status"] != "completed" or sm["extra"]["signals_csv_sha256"] != sha256_file(sd / "signals_per_frame.csv"):
        raise SystemExit("signals run incomplete or changed")
    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("dev_analysis")
    cfg = {"stage": "e3_ddad_dev_analysis", "eval_run": str(ed), "signals_run": str(sd), "resamples": RESAMPLES,
           "seed": SEED, "l2": L2, "alpha": ALPHA, "range": "r80", "signals": SIGNALS, "b2": B2, "combos": COMBOS}
    dump_yaml(cfg, run_dir / "config.yaml")
    (run_dir / "input_sha256.json").write_text(json.dumps({
        str(ed / "manifest.json"): sha256_file(ed / "manifest.json"),
        str(ed / "metrics_per_frame.csv"): em["extra"]["metrics_csv_sha256"],
        str(sd / "manifest.json"): sha256_file(sd / "manifest.json"),
        str(sd / "signals_per_frame.csv"): sm["extra"]["signals_csv_sha256"]}, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED)

    sig = {(r["variant"], r["scene"], r["sample_idx"]): r for r in read_csv(sd / "signals_per_frame.csv")}
    met = [r for r in read_csv(ed / "metrics_per_frame.csv") if r["range"] == "r80"]
    variants = sorted({r["variant"] for r in met})
    summary, table = {"variants": {}}, []
    for v in variants:
        rows = [r for r in met if r["variant"] == v and r["frame_valid"] == "1"]
        err = np.array([fnum(r["abs_rel"]) for r in rows])
        tau = float(np.percentile(err, 80))
        S = [sig[(v, r["scene"], r["sample_idx"])] for r in rows]
        f1ok = np.array([s["f1_valid"] == "1" for s in S])
        res = {"frames_eval_valid": len(rows), "f1_invalid": int((~f1ok).sum()), "tau_q80": tau,
               "pos_rate": {"q80": float((err > tau).mean()), "0.10": float((err > 0.10).mean()),
                            "0.15": float((err > 0.15).mean()),
                            "delta1<0.5": float(np.mean([fnum(r["delta1"]) < 0.5 for r in rows]))},
               "abs_rel_mean": float(err.mean()), "log_bias_median": float(np.median([fnum(r["log_bias"]) for r in rows]))}
        # V0 rule: frames with a valid F1 plane
        R = [r for r, ok in zip(rows, f1ok) if ok]
        S = [s for s, ok in zip(S, f1ok) if ok]
        e = np.array([fnum(r["abs_rel"]) for r in R])
        y = e > tau
        scenes = [r["scene"] for r in R]
        feats = {}
        for n in SIGNALS:
            x = np.array([fnum(s.get(n)) for s in S])
            if np.all(np.isfinite(x)):
                feats[n] = x
            elif np.isfinite(x).mean() > 0.9:
                res.setdefault("signals_with_nan", {})[n] = int((~np.isfinite(x)).sum())
        for n in B2:
            x = np.array([fnum(s[n]) for s in S])
            feats[n] = x
            feats[f"-{n}"] = -x
        for c, cols in COMBOS.items():
            if all(k in feats for k in cols):
                feats[c] = lodo_probabilities(np.column_stack([feats[k] for k in cols]), y, scenes, L2)
        res["auroc"] = {}
        for n, x in feats.items():
            ci = auroc_ci(x, y, scenes, RESAMPLES, SEED)
            res["auroc"][n] = {"auroc": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"]}
            table.append({"variant": v, "signal": n, "frames": len(y), "pos": int(y.sum()),
                          "auroc": round(ci["estimate"], 4), "lo": round(ci["lo"], 4), "hi": round(ci["hi"], 4)})
        # C3
        ls_star = np.log([fnum(r["s_star"]) for r in R])
        ls_f1 = np.log([fnum(s["f1_s"]) for s in S])
        res["c3"] = c3_ratio(ls_star, ls_f1)
        # C4 preview, in-sample on dev
        by_sc = {}
        for i, sc in enumerate(scenes):
            by_sc.setdefault(sc, []).append(i)
        idx = list(by_sc.values())
        crc = {}
        for n in ["s1", "s3", "s1+s3", "s2+s1+s3", "b1_flip_median", "b1_flip_p90", *B2, *[f"-{b}" for b in B2]]:
            if n in feats:
                sc_scores = [feats[n][i] for i in idx]
                sc_fail = [y[i] for i in idx]
                t = crc_threshold(sc_scores, sc_fail, ALPHA)
                crc[n] = acceptance(t, sc_scores, sc_fail)
        base = [k for k in crc if k.startswith(("b1", "b2", "-b2"))]
        best = max(base, key=lambda k: crc[k]["accepted_frac"])
        res["crc_dev_in_sample"] = {"alpha": ALPHA, "scenes": len(idx), "by_score": crc, "best_baseline": best}
        summary["variants"][v] = res
        log.info("%s: tau_q80 %.3f, f1_invalid %d, AUROC s1 %.3f s3 %.3f s1+s3 %.3f, r %.2f", v, tau,
                 res["f1_invalid"], res["auroc"]["s1"]["auroc"], res["auroc"]["s3"]["auroc"],
                 res["auroc"]["s1+s3"]["auroc"], res["c3"]["r"])
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(run_dir / "auroc_table.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    manifest["extra"] = {"summary_sha256": sha256_file(run_dir / "summary.json")}
    write_manifest(run_dir, finalize_manifest(manifest))
    log.info("all done %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
