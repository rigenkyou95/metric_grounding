"""P1a evaluation stage: AUROC of the temporal signals on the development splits and the D-A26.3 gate table.

Plan ``docs/p1/p1a_temporal_plan.md`` Section 2.3, config ``configs/experiments/p1a_temporal.yaml``.
Reads two completed ``run_p1a_temporal_signals.py`` runs (DDAD, KITTI), the existing per-frame raw AbsRel
(DDAD: R1 decomposition, range r80; KITTI: R2 dev evaluation), the frozen ``tau_q80`` of each dataset and the
existing B1 baseline (``b1_flip_median``: DDAD from the E3 inference runs, KITTI from the R2 dev signals run).

Per (dataset, variant, signal, label): n (frames where the signal is defined), dropped, positives, stability,
AUROC, cluster-bootstrap CI (q80 only; DDAD by scene, KITTI by drive) and within-scene AUROC.
"Common" rows: frames where T1, T2 and T3 are all defined, for T1-T3 and the baseline on the same frames.
T0: the baseline AUROC on all frames must equal the R1 (DDAD) / R2 dev (KITTI) monitor value (|diff| <= 1e-12).

Gate (D-A26.3), q80 only, primary signals on their own frames for conditions 1-2 and on common frames for 3:
1. >= rows_min of 7 rows with AUROC >= auroc_min, in each dataset;
2. no stable row < row_floor in either dataset;
3. on a target variant (UniDepthV2 RGB or +K): AUROC - baseline >= baseline_margin and AUROC >= auroc_min, with
   the DDAD scene-bootstrap CI lower bound > ddad_ci_lo_min. Reported for each dataset; ``gate.json`` gives the
   verdict under reading A (condition 3 on DDAD dev, KITTI reported) and reading B (condition 3 on both).
   The binding verdict ``pass`` follows ``gate.reading`` in the config (B, user choice 2026-12-15); the CI
   requirement applies to DDAD only (as written in D-A26.3), on KITTI the margin and AUROC >= auroc_min apply.
   Under reading B condition 3 must be met by the same target variant on both datasets (no RGB on one dataset
   and +K on the other).

Usage (mg-repro):
    python scripts/run_p1a_temporal_analysis.py --ddad <signals run> --kitti <signals run>

Output: outputs/<YYYYMMDD-HHMMSS>_p1a_temporal_analysis/ manifest.json, config.yaml, run.log, input_sha256.json,
    monitor.csv, gate.json, t0_check.json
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

from metric_grounding.eval.scene_monitor import within_scene_auroc  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, auroc_ci  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/p1a_temporal.yaml"
T0_TOL = 1e-12


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def stable(y: np.ndarray, min_frac: float) -> bool:
    p = float(np.mean(y)) if y.size else float("nan")
    return bool(min_frac <= p <= 1.0 - min_frac)


def monitor_row(x: np.ndarray, y: np.ndarray, scenes: np.ndarray, min_frac: float, ci: bool,
                resamples: int, seed: int) -> dict:
    ok = np.isfinite(x)
    xs, ys, ss = x[ok], y[ok], scenes[ok]
    row = {"n": int(ok.sum()), "dropped": int((~ok).sum()), "pos": int(ys.sum()),
           "stable": stable(ys, min_frac), "auroc": auroc(xs, ys) if xs.size else float("nan"),
           "lo": "", "hi": "", "within_scene_auroc": float("nan")}
    if xs.size:
        row["within_scene_auroc"] = within_scene_auroc(xs, ys, ss)["auroc"]
    if ci and xs.size:
        c = auroc_ci(xs, ys, ss, resamples, seed)
        row["lo"], row["hi"] = c["lo"], c["hi"]
    return row


def gate(rows: list, G: dict, variants: list, primary: list) -> dict:
    """D-A26.3 on the q80 monitor rows (see module docstring)."""
    def get(ds, v, s, subset):
        for r in rows:
            if (r["dataset"], r["variant"], r["signal"], r["label"], r["subset"]) == (ds, v, s, "q80", subset):
                return r
        return None

    out = {}
    for s in primary:
        res = {"signal": s}
        for ds in ("ddad", "kitti"):
            own = [get(ds, v, s, "own") for v in variants]
            res[f"c1_{ds}_rows_ge"] = sum(1 for r in own if r and r["auroc"] >= G["auroc_min"])
            res[f"c2_{ds}_rows_below_floor"] = [r["variant"] for r in own
                                                if r and r["stable"] and r["auroc"] < G["row_floor"]]
            c3 = []
            for v in G["target_variants"]:
                r, b = get(ds, v, s, "common"), get(ds, v, G.get("baseline_signal", "b1_flip_median"), "common")
                if r is None or b is None:
                    continue
                ok = (r["auroc"] - b["auroc"] >= G["baseline_margin"]) and r["auroc"] >= G["auroc_min"]
                if ds == "ddad":
                    ok = ok and r["lo"] != "" and float(r["lo"]) > G["ddad_ci_lo_min"]
                c3.append({"variant": v, "auroc": r["auroc"], "baseline": b["auroc"], "lo": r["lo"], "pass": bool(ok)})
            res[f"c3_rows_{ds}"] = c3
        c1 = all(res[f"c1_{ds}_rows_ge"] >= G["rows_min"] for ds in ("ddad", "kitti"))
        c2 = not res["c2_ddad_rows_below_floor"] and not res["c2_kitti_rows_below_floor"]
        c3_d = any(x["pass"] for x in res["c3_rows_ddad"])
        c3_k = any(x["pass"] for x in res["c3_rows_kitti"])
        # reading B: one and the same target variant must pass condition 3 on both datasets
        pass_d = {x["variant"] for x in res["c3_rows_ddad"] if x["pass"]}
        pass_k = {x["variant"] for x in res["c3_rows_kitti"] if x["pass"]}
        c3_both = sorted(pass_d & pass_k)
        res.update({"c1": c1, "c2": c2, "c3_ddad": c3_d, "c3_kitti": c3_k, "c3_same_variant_both": c3_both,
                    "pass_reading_A": bool(c1 and c2 and c3_d), "pass_reading_B": bool(c1 and c2 and c3_both)})
        out[s] = res
    out["any_pass_reading_A"] = any(out[s]["pass_reading_A"] for s in primary)
    out["any_pass_reading_B"] = any(out[s]["pass_reading_B"] for s in primary)
    reading = G.get("reading")
    if reading not in ("A", "B"):
        raise ValueError("gate.reading must be A or B")
    out["reading"] = reading
    out["pass"] = out[f"any_pass_reading_{reading}"]
    return out


def checked_signals(d: Path, dataset: str) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    c = load_yaml(d / "config.yaml")
    if m["status"] != "completed" or c.get("stage") != "p1a_temporal_signals" or c.get("dataset") != dataset:
        raise SystemExit(f"{d}: not a completed P1a {dataset} signals run")
    if m["extra"]["signals_csv_sha256"] != sha256_file(d / "signals_per_frame.csv"):
        raise SystemExit(f"{d}: signals_per_frame.csv changed")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ddad", required=True)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--name", default="p1a_temporal_analysis")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    A = C["analysis"]
    variants = list(C["variants"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    sig_runs = {"ddad": Path(a.ddad).resolve(), "kitti": Path(a.kitti).resolve()}
    for ds, d in sig_runs.items():
        checked_signals(d, ds)
    signals = A["primary_signals"] + A["descriptive_signals"]
    inputs = {}

    def h(p: Path):
        inputs[str(p)] = sha256_file(p)
        return p

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("p1a_analysis")
    cfg = {"stage": "p1a_temporal_analysis", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
           "signals_runs": {k: str(v) for k, v in sig_runs.items()}, "analysis": A,
           "labels_source": {"ddad": C["ddad"]["labels_run"], "kitti": C["kitti"]["labels_run"]}}
    dump_yaml(cfg, run_dir / "config.yaml")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO)
    status, rows, t0 = "failed", [], []
    try:
        for ds in ("ddad", "kitti"):
            D = C[ds]
            K = json.loads(h(REPO / D["constants"]).read_text(encoding="utf-8"))
            S = read_csv(h(sig_runs[ds] / "signals_per_frame.csv"))
            h(sig_runs[ds] / "manifest.json")
            if ds == "ddad":
                lab = {(r["variant"], r["scene"], int(r["sample_idx"])): float(r["abs_rel_raw"])
                       for r in read_csv(h(REPO / D["labels_run"] / "decomp_per_frame.csv")) if r["range"] == "r80"}
                base = {}
                for v in variants:
                    for r in read_csv(h(REPO / D["inference_runs"][v] / "per_frame.csv")):
                        base[(v, r["scene"], int(r["sample_idx"]))] = fnum(r["flip_absdlog_median"])
                key = lambda r: (r["variant"], r["scene"], int(r["frame"]))  # noqa: E731
                ref_rows = read_csv(h(REPO / D["baseline_check_run"] / "monitor.csv"))
                ref = {r["variant"]: float(r["auroc"]) for r in ref_rows
                       if r["signal"] == "b1_flip_median" and r["label"] == "q80" and r.get("subset", "all") == "all"}
            else:
                lab = {(r["variant"], r["drive"], r["frame"]): float(r["abs_rel_raw"])
                       for r in read_csv(h(REPO / D["labels_run"] / "decomp_per_frame.csv"))
                       if str(r["frame_valid"]) in ("True", "1", "true")}
                base = {(r["variant"], r["drive"], r["frame"]): fnum(r["b1_flip_median"])
                        for r in read_csv(h(REPO / D["baseline_signals_run"] / "signals_per_frame.csv"))}
                key = lambda r: (r["variant"], r["scene"], r["frame"])  # noqa: E731
                ref_rows = read_csv(h(REPO / D["baseline_check_run"] / "monitor.csv"))
                ref = {r["variant"]: float(r["auroc"]) for r in ref_rows
                       if r["signal"] == "b1_flip_median" and r["label"] == "q80"}
            for v in variants:
                sv = [r for r in S if r["variant"] == v and key(r) in lab]   # frames without GT: not evaluated
                tau = float(K["variants"][v]["tau_q80"])
                err = np.array([lab[key(r)] for r in sv])
                scenes = np.array([r["scene"] for r in sv])
                X = {s: np.array([fnum(r[s]) for r in sv]) for s in signals}
                X["b1_flip_median"] = np.array([base[key(r)] for r in sv])
                common = np.isfinite(X["T1"]) & np.isfinite(X["T2"]) & np.isfinite(X["T3"])
                for lab_name, thr in (("q80", tau), ("abs015", 0.15)):
                    y = err > thr
                    for s in [*signals, "b1_flip_median"]:
                        ci = lab_name == "q80"
                        r = monitor_row(X[s], y, scenes, A["stable_min_frac"], ci, A["resamples"], A["seed"])
                        rows.append({"dataset": ds, "variant": v, "label": lab_name, "signal": s, "subset": "own", **r})
                        if s in A["primary_signals"] or s == "b1_flip_median":
                            xc = np.where(common, X[s], np.nan)
                            r = monitor_row(xc, y, scenes, A["stable_min_frac"], ci, A["resamples"], A["seed"])
                            rows.append({"dataset": ds, "variant": v, "label": lab_name, "signal": s,
                                         "subset": "common", **r})
                # T0: baseline on all frames vs the earlier monitor
                own_b = [r for r in rows if (r["dataset"], r["variant"], r["label"], r["signal"], r["subset"])
                         == (ds, v, "q80", "b1_flip_median", "own")][0]
                d = abs(own_b["auroc"] - ref[v]) if v in ref else float("nan")
                t0.append({"dataset": ds, "variant": v, "auroc": own_b["auroc"], "reference": ref.get(v),
                           "abs_diff": d, "frames": len(sv), "pass": bool(d <= T0_TOL)})
                log.info("%s %s done (%d frames)", ds, v, len(sv))
        (run_dir / "t0_check.json").write_text(json.dumps(t0, indent=1), encoding="utf-8")
        if not all(x["pass"] for x in t0):
            raise RuntimeError("T0 failed: baseline AUROC differs from the earlier monitor")
        G = gate(rows, A["gate"], variants, A["primary_signals"])
        (run_dir / "gate.json").write_text(json.dumps(G, indent=1), encoding="utf-8")
        fields = ["dataset", "variant", "label", "signal", "subset", "n", "dropped", "pos", "stable", "auroc",
                  "lo", "hi", "within_scene_auroc"]
        with open(run_dir / "monitor.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), "t0_pass": bool(t0) and all(x["pass"] for x in t0)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
