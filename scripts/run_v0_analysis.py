"""V0 evaluation stage: do the verification signals predict frame-level failure? (D-A20)

Joins the method-side signals (``run_v0_signals.py``) with the frame-level raw AbsRel of the
standard_eigen evaluation runs and computes, per (setting, model, tau): positive rate, AUROC
with cluster-bootstrap CI over drives, Spearman correlation, leave-one-drive-out logistic
regression (S1 alone, S2 alone, S2 + S1) and delta AUROC; per (setting, model): risk-coverage
curves; and the verdict of the decision rule. Config: ``configs/experiments/v0_verifier_gate.yaml``
(must be ``status: fixed``).

Usage (from the repository root, mg-repro):
    python scripts/run_v0_analysis.py --signals-run outputs/<..._v0_signals_dev> \
        --eval-runs default=outputs/20261210-220758_clean_fm_road_scale_eval_dev \
                    res9=outputs/<..._v0_res9_eval_dev>

Output: outputs/<YYYYMMDD-HHMMSS>_v0_analysis_dev/
    manifest.json, config.yaml, run.log, input_sha256.json, summary.json, auroc_table.csv,
    risk_coverage.csv, excluded_frames.csv, figures/risk_coverage_<setting>_<model>.png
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

from metric_grounding.eval import verifier_stats as vs  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

S1 = "S1"
S2 = ["S2_full_mean", "S2_full_p90", "S2_road_mean", "S2_road_p90"]
SINGLE = [S1, *S2, "S3"]


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def completed(rd: Path) -> dict:
    m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    if m.get("status") != "completed":
        raise RuntimeError(f"{rd} is not a completed run")
    return m


def analyse_row(R, taus_fixed, q, bs, l2, coverages, rc_tau):
    """All statistics of one (setting, model). R: list of dicts with drive, date, err, signals."""
    err = np.array([r["err"] for r in R])
    drives = [r["drive"] for r in R]
    dates = [r["date"] for r in R]
    has_s2 = all(math.isfinite(r["S2_full_mean"]) for r in R)
    has_s3 = all(math.isfinite(r["S3"]) for r in R)
    names = [S1] + (S2 if has_s2 else []) + (["S3"] if has_s3 else [])
    sig = {n: np.array([r[n] for r in R]) for n in names}
    out = {"frames": len(R), "spearman": {n: vs.spearman(sig[n], err) for n in names},
           "taus": {}}
    tau_list = [(str(t), float(t)) for t in taus_fixed]
    tau_list.append(("q80", float(np.percentile(err, q))))
    probs_rc = None
    for label, tau in tau_list:
        y = err > tau
        t = {"tau": tau, "positive_rate": float(y.mean()), "positives": int(y.sum()),
             "unstable": bool(y.mean() < bs["unstable_below"] or y.mean() > 1 - bs["unstable_below"]),
             "auroc": {}, "auroc_per_date": {}}
        for n in names:
            t["auroc"][n] = vs.auroc_ci(sig[n], y, drives, bs["resamples"], bs["seed"])
        for dt in sorted(set(dates)):
            m = np.array([d == dt for d in dates])
            t["auroc_per_date"][dt] = {"frames": int(m.sum()), "positives": int(y[m].sum()),
                                       "S1": vs.auroc(sig[S1][m], y[m])}
        lr = {}
        sets = {"S1": [S1]}
        if has_s2:
            sets.update({"S2": S2, "S2+S1": S2 + [S1]})
        oof = {}
        for k, cols in sets.items():
            X = np.column_stack([sig[c] for c in cols])
            oof[k] = vs.lodo_probabilities(X, y, drives, l2)
            lr[k] = vs.auroc(oof[k], y)
        t["lodo_auroc"] = lr
        if has_s2:
            d = oof["S2+S1"]
            b = oof["S2"]
            t["delta_auroc"] = vs.cluster_bootstrap(
                drives, lambda i: vs.auroc(d[i], y[i]) - vs.auroc(b[i], y[i]),
                bs["resamples"], bs["seed"])
            if label == rc_tau:
                probs_rc = d
        out["taus"][label] = t
    curves = {"S1": sig[S1]}
    if has_s2:
        curves["S2_full_mean"] = sig["S2_full_mean"]
        curves["S1+S2"] = probs_rc
    curves["oracle"] = err
    out["risk_coverage"] = {k: vs.risk_coverage(v, err, coverages) for k, v in curves.items()}
    out["risk_coverage"]["random"] = {"coverage": list(coverages),
                                      "risk": [float(err.mean())] * len(coverages),
                                      "aurc": float(err.mean())}
    return out


def plot_rc(rc, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"S1": ("#257de0", "-", "S1 road |log s|"),
             "S2_full_mean": ("#f47230", "-", "S2 uncertainty (mean)"),
             "S1+S2": ("#00b894", "-", "S1+S2 (LODO logistic)"),
             "oracle": ("#666666", ":", "oracle (true AbsRel)"),
             "random": ("#666666", "--", "no rejection")}
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    for k, (c, ls, lab) in style.items():
        if k not in rc:
            continue
        ax.plot(rc[k]["coverage"], rc[k]["risk"], color=c, ls=ls, lw=1.6,
                label=f"{lab}  AURC {rc[k]['aurc']:.4f}")
    ax.set_xlabel("coverage (fraction of frames accepted)", color="#191919")
    ax.set_ylabel("mean AbsRel of accepted frames", color="#191919")
    ax.set_title(title, fontsize=9, color="#191919")
    ax.grid(color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--signals-run", required=True)
    ap.add_argument("--eval-runs", nargs="+", required=True, help="setting=run_dir")
    ap.add_argument("--config", default="configs/experiments/v0_verifier_gate.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="v0_analysis_dev")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    if cfg.get("status") != "fixed":
        raise RuntimeError(f"{cfg_path} is not fixed")
    a = cfg["analysis"]
    inputs = {}
    sdir = (REPO / args.signals_run).resolve()
    completed(sdir)
    scfg = load_yaml(sdir / "config.yaml")
    if scfg["v0_config_sha256"] != sha256_file(cfg_path):
        raise RuntimeError("the signals run used another version of the V0 config")
    for f in ("signals_per_frame.csv", "manifest.json"):
        inputs[str(sdir / f)] = sha256_file(sdir / f)
    signals = read_csv(sdir / "signals_per_frame.csv")

    errs = {}
    for spec in args.eval_runs:
        setting, r = spec.split("=", 1)
        ed = (REPO / r).resolve()
        completed(ed)
        ecfg = load_yaml(ed / "config.yaml")
        # the evaluation must have scored the same F1 runs the signals were taken from
        for model, run in ecfg["scale_runs"].items():
            key = f"{setting}|{model}"
            if key in scfg["scale_runs"] and Path(scfg["scale_runs"][key]) != Path(run):
                raise RuntimeError(f"{key}: evaluation and signals used different F1 runs")
        for f in ("per_frame_metrics.csv", "manifest.json"):
            inputs[str(ed / f)] = sha256_file(ed / f)
        for x in read_csv(ed / "per_frame_metrics.csv"):
            errs[(setting, x["model"], x["drive"], x["frame"])] = (float(x["f0_AbsRel"]), x["date"])

    config = {"stage": "v0_analysis", "v0_config": str(cfg_path),
              "v0_config_sha256": sha256_file(cfg_path), "signals_run": str(sdir),
              "eval_runs": dict(s.split("=", 1) for s in args.eval_runs), "analysis": a,
              "decision": cfg["decision"]["thresholds"], "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    (run_dir / "figures").mkdir()
    log = logging.getLogger("run_v0_analysis")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    bs = {"resamples": int(a["bootstrap_resamples"]), "seed": int(a["bootstrap_seed"]),
          "unstable_below": float(a["unstable_if_positive_rate_below"])}
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=bs["seed"])
    status = "failed"
    try:
        groups, excluded = {}, []
        for s in signals:
            e, date = errs[(s["setting"], s["model"], s["drive"], s["frame"])]
            r = {"drive": s["drive"], "frame": s["frame"], "date": date, "err": e,
                 **{n: fnum(s.get(n)) for n in SINGLE}}
            if not math.isfinite(r[S1]):
                excluded.append({"setting": s["setting"], "model": s["model"], "drive": s["drive"],
                                 "frame": s["frame"], "f0_AbsRel": e,
                                 **{f"fail_tau_{t}": int(e > t) for t in a["tau_fixed"]}})
                continue
            groups.setdefault((s["setting"], s["model"]), []).append(r)
        summary = {"rows": {}, "excluded_frames": excluded}
        table = []
        for (setting, model), R in sorted(groups.items()):
            log.info("analysing %s %s (%d frames)", setting, model, len(R))
            res = analyse_row(R, a["tau_fixed"], a["q_percentile"], bs, float(a["l2"]),
                              a["coverages"], a["risk_coverage_tau"])
            summary["rows"][f"{setting}|{model}"] = res
            for label, t in res["taus"].items():
                for n, ci in t["auroc"].items():
                    table.append({"setting": setting, "model": model, "tau": label,
                                  "tau_value": t["tau"], "positive_rate": t["positive_rate"],
                                  "unstable": int(t["unstable"]), "signal": n,
                                  "auroc": ci["estimate"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                                  "dropped": ci["dropped"], "spearman": res["spearman"][n]})
            plot_rc(res["risk_coverage"],
                    f"Risk-coverage, {model} ({setting}), dev drives, {len(R)} frames",
                    run_dir / "figures" / f"risk_coverage_{setting}_{model.replace('/', '_')}.png")
        th = cfg["decision"]["thresholds"]
        verdicts = {}
        for setting in cfg["decision"]["settings"]:
            key = f"{setting}|{cfg['rows']['primary']['model']}"
            t = summary["rows"][key]["taus"][str(cfg["rows"]["primary"]["tau"])]
            ci = t["auroc"][S1]
            delta = t["delta_auroc"]["estimate"]
            verdicts[setting] = {"auroc_S1": ci["estimate"], "ci": [ci["lo"], ci["hi"]],
                                 "delta_auroc": delta,
                                 "delta_ci": [t["delta_auroc"]["lo"], t["delta_auroc"]["hi"]],
                                 "verdict": vs.verdict(ci["estimate"], ci["lo"], ci["hi"], delta, th)}
        v = {k: x["verdict"] for k, x in verdicts.items()}
        final = v["default"] if len(set(v.values())) == 1 else "SETTING_DEPENDENT"
        summary["decision"] = {"per_setting": verdicts, "final": final}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True),
                                              encoding="utf-8")
        with open(run_dir / "auroc_table.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        with open(run_dir / "risk_coverage.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["setting", "model", "ordering", "coverage", "mean_AbsRel"])
            for key, res in summary["rows"].items():
                st, m = key.split("|")
                for k, c in res["risk_coverage"].items():
                    for cov, risk in zip(c["coverage"], c["risk"]):
                        w.writerow([st, m, k, cov, risk])
        with open(run_dir / "excluded_frames.csv", "x", newline="", encoding="utf-8") as f:
            if excluded:
                w = csv.DictWriter(f, fieldnames=list(excluded[0]))
                w.writeheader()
                w.writerows(excluded)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        log.info("decision: %s", json.dumps(summary["decision"]))
        status = "completed"
    except Exception:
        log.exception("analysis failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
