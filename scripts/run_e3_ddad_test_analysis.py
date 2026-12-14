"""E3-DDAD test analysis: C1-C4 verdicts on the test scenes with the frozen config e3_ddad_v1.

Evaluation side. Inputs: the test eval run and test signals run of the frozen pipeline, the frozen
config and its constants file (hash-checked). Nothing is fitted here: thresholds, B2 directions, the
S1+S3 logistic model and CRC thresholds all come from the constants file (development scenes).

Usage (mg-repro):
    python scripts/run_e3_ddad_test_analysis.py --eval <test eval run> --signals <test signals run>

Output: outputs/<YYYYMMDD-HHMMSS>_e3_ddad_test_analysis/ manifest.json, config.yaml, run.log,
    input_sha256.json, verdicts.json, auroc_table.csv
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

from metric_grounding.eval.bootstrap import cluster_indices  # noqa: E402
from metric_grounding.eval.crc import scene_losses  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/e3_ddad_v1.yaml"


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def combo_prob(c: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - np.asarray(c["mean"])) / np.asarray(c["std"])
    b = np.asarray(c["beta"])
    return 0.5 * (1.0 + np.tanh(0.5 * (b[0] + Z @ b[1:])))


def fill_missing_s1(s1: np.ndarray) -> np.ndarray:
    """Frames without a valid F1 plane are flagged: largest finite S1 of the row + 1."""
    out = s1.copy()
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = (np.nanmax(out) if np.isfinite(out).any() else 0.0) + 1.0
    return out


class Boot:
    """Shared scene-bootstrap resamples (paired statistics use the same draws)."""

    def __init__(self, scenes, resamples: int, seed: int):
        self.names, self.idx = cluster_indices(scenes)
        rng = np.random.default_rng(seed)
        self.picks = [rng.integers(0, len(self.names), size=len(self.names)) for _ in range(resamples)]

    def draws(self):
        for p in self.picks:
            yield np.concatenate([self.idx[j] for j in p])

    def ci(self, stat, level=0.95):
        vals = np.array([stat(i) for i in self.draws()])
        vals = vals[np.isfinite(vals)]
        a = (1 - level) / 2
        return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), vals


def c1_verdict(per_row: dict, rule: dict, candidates) -> dict:
    out = {}
    for c in candidates:
        met = [v for v, r in per_row.items() if r["stable"] and r["c1"][c]["met"]]
        high = [v for v, r in per_row.items() if r["stable"] and r["c1"][c]["auroc"] >= rule["auroc_min"]]
        out[c] = {"rows_met": met, "rows_auroc_high": high}
    if any(len(o["rows_met"]) >= rule["rows_min"] for o in out.values()):
        verdict = "HOLDS"
    elif any(len(o["rows_auroc_high"]) >= rule["rows_min"] for o in out.values()):
        verdict = "WEAK"
    else:
        verdict = "FAILS"
    return {"verdict": verdict, "by_candidate": out}


def c2_verdict(aucs: dict, rule_rows) -> str:
    rows = [aucs[v] for v in rule_rows]
    if all(r["auroc"] <= 0.55 and r["hi"] < 0.60 for r in rows):
        return "REPLICATED"
    if any(r["auroc"] >= 0.60 and r["lo"] > 0.50 for r in rows):
        return "CONTRADICTED"
    return "INCONCLUSIVE"


def c3_verdict(rows: dict, rule: dict) -> dict:
    """rows: variant -> {stable, r, s1_auroc}."""
    res, sides = {}, set()
    for v, r in rows.items():
        if not r["stable"]:
            continue
        usable = r["r"] >= rule["usable_if_r_at_least"]
        right = r["s1_auroc"] >= rule["usable_auroc_min"] if usable else r["s1_auroc"] < rule["not_usable_auroc_max"]
        res[v] = {"predicted_usable": usable, "s1_auroc": r["s1_auroc"], "right": right}
        sides.add(usable)
    wrong = sum(not x["right"] for x in res.values())
    if wrong == 0 and sides == {True, False}:
        verdict = "HOLDS"
    elif wrong == 1:
        verdict = "PARTIAL"
    else:
        verdict = "FAILS"
    return {"verdict": verdict, "rows": res}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--name", default="e3_ddad_test_analysis")
    ap.add_argument("--resamples", type=int, default=None, help="dry runs only; the frozen value is used otherwise")
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    cfg = load_yaml(REPO / CONFIG)
    if sha256_file(REPO / cfg["constants"]["file"]) != cfg["constants"]["sha256"]:
        raise SystemExit("constants file differs from the frozen config")
    K = json.loads((REPO / cfg["constants"]["file"]).read_text(encoding="utf-8"))["variants"]
    ed, sd = Path(a.eval).resolve(), Path(a.signals).resolve()
    em, sm = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (ed, sd))
    if em["status"] != "completed" or em["extra"]["metrics_csv_sha256"] != sha256_file(ed / "metrics_per_frame.csv"):
        raise SystemExit("eval run incomplete or changed")
    if sm["status"] != "completed" or sm["extra"]["signals_csv_sha256"] != sha256_file(sd / "signals_per_frame.csv"):
        raise SystemExit("signals run incomplete or changed")
    role = load_yaml(ed / "config.yaml")["role"]
    if load_yaml(sd / "config.yaml").get("role", "development") != role:
        raise SystemExit("eval and signals runs of different roles")
    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("e3_test_analysis")
    rc = {"config": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "eval_run": str(ed), "signals_run": str(sd),
          "role": role, "resamples_override": a.resamples}
    dump_yaml(rc, run_dir / "config.yaml")
    (run_dir / "input_sha256.json").write_text(json.dumps({
        str(ed / "manifest.json"): sha256_file(ed / "manifest.json"),
        str(sd / "manifest.json"): sha256_file(sd / "manifest.json"),
        CONFIG: rc["config_sha256"], cfg["constants"]["file"]: cfg["constants"]["sha256"]}, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=rc, repo_root=REPO,
                              seed=cfg["statistics"]["bootstrap"]["seed"])

    R = cfg["rules"]
    bs = dict(cfg["statistics"]["bootstrap"])
    if a.resamples:
        bs["resamples"] = a.resamples
    sig = {(r["variant"], r["scene"], r["sample_idx"]): r for r in read_csv(sd / "signals_per_frame.csv")}
    met = [r for r in read_csv(ed / "metrics_per_frame.csv") if r["range"] == "r80" and r["frame_valid"] == "1"]
    lo_u = cfg["label"]["unstable_if_positive_rate_below"]
    per_row, table = {}, []
    for v in cfg["variants"]["primary"] + cfg["variants"]["descriptive"]:
        k = K[v]
        rows = sorted([r for r in met if r["variant"] == v], key=lambda r: (r["scene"], int(r["sample_idx"])))
        S = [sig[(v, r["scene"], r["sample_idx"])] for r in rows]
        err = np.array([fnum(r["abs_rel"]) for r in rows])
        y = err > k["tau_q80"]
        scenes = [r["scene"] for r in rows]
        s1_raw = np.array([fnum(s["s1"]) for s in S])
        n_missing = int((~np.isfinite(s1_raw)).sum())
        s1 = fill_missing_s1(s1_raw)
        s3 = np.array([fnum(s["s3"]) for s in S])
        combo = combo_prob(k["combo_s1s3"], np.column_stack([s1_raw, s3]))
        combo[~np.isfinite(s1_raw)] = 1.0
        scores = {"s1": s1, "s3": s3, "combo_s1s3": combo,
                  "b1_flip_median": np.array([fnum(s["b1_flip_median"]) for s in S]),
                  "b1_flip_p90": np.array([fnum(s["b1_flip_p90"]) for s in S]),
                  **{f"b2:{b}": k["b2_sign"][b] * np.array([fnum(s[b]) for s in S]) for b in k["b2_sign"]}}
        if v.startswith("unidepth"):
            scores["s2_full_mean"] = np.array([fnum(s["s2_full_mean"]) for s in S])
        if v.endswith("_none") and S and S[0].get("s6", "") != "":
            scores["s6"] = np.array([fnum(s["s6"]) for s in S])
        for n, x in scores.items():
            if not np.all(np.isfinite(x)):
                raise SystemExit(f"{v}: non-finite {n}")
        pos = float(y.mean())
        stable = lo_u <= pos <= 1 - lo_u
        boot = Boot(scenes, bs["resamples"], bs["seed"])
        aucs = {}
        for n, x in scores.items():
            lo, hi, _ = boot.ci(lambda i, x=x: auroc(x[i], y[i]))
            aucs[n] = {"auroc": auroc(x, y), "lo": lo, "hi": hi}
            table.append({"variant": v, "signal": n, "frames": len(y), "pos": int(y.sum()), **{q: round(w, 4) for q, w in aucs[n].items()}})
        best_b = max(R["baselines"], key=lambda b: aucs[b]["auroc"])
        c1 = {}
        for c in R["candidates_c1"]:
            d_lo, d_hi, _ = boot.ci(lambda i, c=c: auroc(scores[c][i], y[i]) - auroc(scores[best_b][i], y[i]))
            delta = aucs[c]["auroc"] - aucs[best_b]["auroc"]
            r1 = R["c1"]
            c1[c] = {"auroc": aucs[c]["auroc"], "lo": aucs[c]["lo"], "delta_vs_best_baseline": delta,
                     "delta_lo": d_lo, "delta_hi": d_hi,
                     "met": bool(aucs[c]["auroc"] >= r1["auroc_min"] and aucs[c]["lo"] > r1["ci_lo_min"]
                                 and delta >= r1["delta_min"] and d_lo > r1["delta_ci_lo_min"])}
        # C4
        idx = cluster_indices(scenes)[1]
        sc_of = lambda x: [x[i] for i in idx]  # noqa: E731
        alpha = R["c4"]["alpha"]
        t = k["crc"]["combo_s1s3"]["threshold"]
        Lj = scene_losses(t, sc_of(scores["combo_s1s3"]), sc_of(y))
        rng = np.random.default_rng(bs["seed"])
        boots = [Lj[rng.integers(0, len(Lj), len(Lj))].mean() for _ in range(bs["resamples"])]
        acc = float(np.mean(scores["combo_s1s3"] < t))
        base_acc = {b: float(np.mean(scores[b] < k["crc"][b]["threshold"])) for b in R["baselines"]}
        best_acc_b = max(base_acc, key=base_acc.get)
        c4 = {"threshold": t, "loss_mean": float(Lj.mean()), "loss_upper95": float(np.quantile(boots, 0.95)),
              "accepted_frac": acc, "baseline_accepted": base_acc, "best_baseline": best_acc_b,
              "margin": acc - base_acc[best_acc_b],
              "failure_rate_accepted": float(y[scores["combo_s1s3"] < t].mean()) if acc > 0 else float("nan")}
        c4["row_holds"] = bool(stable and c4["loss_mean"] <= alpha and c4["loss_upper95"] <= alpha + 0.02
                               and c4["margin"] >= 0.10)
        per_row[v] = {"frames": len(y), "scenes": len(set(scenes)), "pos_rate": pos, "stable": stable,
                      "s1_missing": n_missing, "auroc": aucs, "best_baseline_auroc": best_b, "c1": c1, "c4": c4,
                      "descriptive_pos_rates": {"0.10": float((err > 0.10).mean()), "0.15": float((err > 0.15).mean()),
                                                "delta1<0.5": float(np.mean([fnum(r["delta1"]) < 0.5 for r in rows]))}}
        log.info("%s: pos %.3f, S1 %.3f, S3 %.3f, combo %.3f, best baseline %s %.3f, C4 acc %.3f loss %.4f",
                 v, pos, aucs["s1"]["auroc"], aucs["s3"]["auroc"], aucs["combo_s1s3"]["auroc"], best_b,
                 aucs[best_b]["auroc"], acc, c4["loss_mean"])
    prim = {v: per_row[v] for v in cfg["variants"]["primary"]}
    verdicts = {
        "C1": c1_verdict(prim, R["c1"], R["candidates_c1"]),
        "C2": {"verdict": c2_verdict({v: per_row[v]["auroc"]["s2_full_mean"] for v in R["c2"]["rows"]}, R["c2"]["rows"]),
               "rows": {v: per_row[v]["auroc"]["s2_full_mean"] for v in R["c2"]["rows"]}},
        "C3": c3_verdict({v: {"stable": r["stable"], "r": K[v]["c3"]["r"], "s1_auroc": r["auroc"]["s1"]["auroc"]}
                          for v, r in prim.items()}, R["c3"]),
        "C4": {"rows_holding": [v for v, r in prim.items() if r["c4"]["row_holds"]]},
    }
    verdicts["C4"]["verdict"] = "HOLDS" if len(verdicts["C4"]["rows_holding"]) >= R["c4"]["rows_min"] else "FAILS"
    verdicts["kill_replan"] = verdicts["C1"]["verdict"] == "FAILS" and verdicts["C3"]["verdict"] == "FAILS"
    out = {"role": role, "verdicts": verdicts, "rows": per_row}
    (run_dir / "verdicts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(run_dir / "auroc_table.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    manifest["extra"] = {"verdicts": {c: verdicts[c]["verdict"] for c in ("C1", "C2", "C3", "C4")},
                         "verdicts_sha256": sha256_file(run_dir / "verdicts.json")}
    write_manifest(run_dir, finalize_manifest(manifest))
    log.info("verdicts %s; all done %s", manifest["extra"]["verdicts"], run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
