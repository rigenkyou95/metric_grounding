"""alpha'-0 evaluation on one target rig: scene-level CRC and (beta, alpha) coverage for every row (CPU).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Sections 1.3-1.4, 3, 4, 6.1; helpers ``eval/scene_cov.py``. Rows:
raw (i), raw_patch (i-b), road (ii), gbdt (iii, rejection u_GBDT), bta (iv, QFR or EDS as chosen on the training
rigs), main (r_hat), main with the A4 comparison scores (q50, u, BtA), ablations (r = 0), and the 1.5 m sensitivity
of (i-b) / (ii). Same 200 splits for every row (seed; scenes sorted). The decision rules A1-A4 are computed
mechanically into ``decision.json``. Secondary outputs (plan 2.4, 4.1, 4.3):
- ``zero_shot.csv``: k = 0, lambda_train and t_r from the training stage (training rigs' validation scenes) applied
  to all target scenes;
- ``within_scene_auroc.csv``: per target scene, AUROC of the rejection scores (r_hat, u, q50 = B_raw, QFR, EDS) for
  violations of the main bound on the GT obstacle frames, at the nominal lambda_0 and at the mean CRC lambda_hat
  (r = 0); summary rows ``scene = __median__`` / ``__mean__``;
- ``by_distance_and_empty.csv``: per row / form / r, the conservativeness per d* bin (``distance_bins_m``) and the
  d_safe distribution on FM-empty-corridor frames (rejected = 0), mean and 5-95 % over the splits.

Usage (mg-ff3d):
    python scripts/run_alpha0_eval.py --train outputs/<train run> --features outputs/<target features> \
        --labels outputs/<target labels>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0 import baselines as bl  # noqa: E402
from metric_grounding.alpha0.common import consume, json_safe, read_csv, setup_log, write_csv  # noqa: E402
from metric_grounding.eval import alpha0_rows as ar  # noqa: E402
from metric_grounding.eval import scene_cov as sc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"
NAN = float("nan")


def summarize_dicts(rows):
    """Mean and 5-95 % of every numeric key over the splits."""
    out = {"splits_described": len(rows)}
    for key in sorted({k for r in rows for k in r}):
        v = np.array([r.get(key, NAN) for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        out[f"{key}_mean"] = float(v.mean()) if v.size else NAN
        out[f"{key}_p05"] = float(np.percentile(v, 5)) if v.size else NAN
        out[f"{key}_p95"] = float(np.percentile(v, 95)) if v.size else NAN
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="code path only: pseudo-scenes of 4 frames, k = 10, 20 splits (smoke pools have 1-5 scenes)")
    ap.add_argument("--preregistration", default=None,
                    help="required unless --smoke: committed docs/alpha/alpha0_preregistration.md (clean tree, "
                         "config SHA256 as declared; utils/prereg.py)")
    a = ap.parse_args()
    prereg_sha = ""
    if not a.smoke:
        if not a.preregistration:
            raise SystemExit("official runs need --preregistration (plan 6.2)")
        from metric_grounding.utils.prereg import check_preregistration
        prereg_sha = check_preregistration(REPO, REPO / a.preregistration, REPO / CONFIG)
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    E, G = C["evaluation"], C["geometry"]
    if a.smoke:
        E["crc"].update({"k": 10, "splits": 20})
    dmax = float(G["d_max_m"])
    inputs = {}
    tr, fe, la = ((REPO / x).resolve() for x in (a.train, a.features, a.labels))
    consume(tr, ["predictions_target.csv", "summary.json"], inputs)
    consume(fe, ["features_per_frame.csv"], inputs)
    consume(la, ["labels_per_frame.csv"], inputs)
    tcfg = load_yaml(tr / "config.yaml")
    target = tcfg["target"]
    if load_yaml(fe / "config.yaml")["rig"] != target or load_yaml(la / "config.yaml")["rig"] != target:
        raise SystemExit("features / labels are not of the target rig")
    if str(fe) != tcfg["features"][target]:
        raise SystemExit("features run differs from the one the training stage predicted on")
    summ_tr = json.loads((tr / "summary.json").read_text(encoding="utf-8"))
    bta = summ_tr["bta_choice"]["choice"]
    frames = ar.frame_table(read_csv(fe / "features_per_frame.csv"), read_csv(la / "labels_per_frame.csv"),
                            read_csv(tr / "predictions_target.csv"))
    abls = [k.replace("p_q50_", "") for k in frames[0] if k.startswith("p_q50_")]
    rows_def = [("raw", "w10"), ("raw_patch", "w10"), ("road", "w10"), ("gbdt", "w10"), ("bta", "w10"),
                ("main", "w10"), ("main_b_q50", "w10"), ("main_b_u", "w10"), ("main_b_bta", "w10")]
    rows_def += [(f"abl_{x}", "w10") for x in abls] + [("raw_patch", "w15"), ("road", "w15")]
    if bool(tcfg.get("smoke")) != a.smoke:
        raise SystemExit("smoke training runs are evaluated only with --smoke, official ones only without")
    if a.smoke and not all(load_yaml(d / "config.yaml").get("smoke") for d in (fe, la)):
        raise SystemExit("--smoke evaluates smoke features / labels runs only")
    name = f"alpha0_eval_{target}" + ("_smoke" if a.smoke else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    log = setup_log(run_dir, name)
    rc = {"preregistration": a.preregistration or "", "prereg_config_sha256": prereg_sha,
          "stage": "alpha0_eval", "target": target, "train_run": str(tr), "features_run": str(fe),
          "labels_run": str(la), "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "evaluation": E, "bta_choice": bta, "rows": [f"{r}@{w}" for r, w in rows_def]}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO, seed=int(E["crc"]["seed"]))
    status, t0, splits, summary, desc = "failed", time.perf_counter(), [], [], []
    K = E["crc"]
    taus = [float(x) for x in E["tau_clear_m"]]
    bins = [float(x) for x in E["distance_bins_m"]]
    chunk = 4 if a.smoke else 0
    pools = {}
    try:
        for row, w in rows_def:
            scenes, meta = ar.scenes_for(frames, row, bta, dmax, w, chunk=chunk)
            pools[(row, w)] = (scenes, meta)
            if len(scenes) <= int(K["k"]):
                log.warning("%s@%s: pool %d <= k = %s, not evaluated", row, w, len(scenes), K["k"])
                summary.append({"row": row, "width": w, "form": "", "r": "", "pool": len(scenes), "note": "pool <= k"})
                continue
            for form in ("crc", "cov"):
                for r in K["reject_rates"]:
                    if row.startswith("abl_") and r > 0:
                        continue
                    res = sc.run_splits(scenes, form, int(K["k"]), float(K["alpha"]), float(K["beta"]), float(r),
                                        int(K["splits"]), int(K["seed"]), dmax, taus)
                    tag = {"row": row, "width": w, "form": form, "r": r, "pool": len(scenes)}
                    splits += [tag | x for x in res]
                    summary.append(tag | sc.summarize(res))
                    dd = []
                    for x, perm in zip(res, sc.split_perms(len(scenes), int(K["splits"]), int(K["seed"]))):
                        if x["feasible"]:
                            dd.append(ar.describe([scenes[j] for j in perm[int(K["k"]):]], meta, x["lambda_hat"],
                                                  x["t"], dmax, bins))
                    desc.append(tag | summarize_dicts(dd))
            log.info("%s@%s: pool %d scenes", row, w, len(scenes))
        write_csv(run_dir / "splits.csv", splits, sorted({k for x in splits for k in x}))
        write_csv(run_dir / "summary.csv", summary, sorted({k for x in summary for k in x}))
        write_csv(run_dir / "by_distance_and_empty.csv", desc, sorted({k for x in desc for k in x}))
        # k = 0 zero-shot
        zrows = []
        for z in summ_tr.get("zero_shot", {}).get("rows", []):
            if (z["row"], z["width"]) not in pools:
                continue
            scenes, meta = pools[(z["row"], z["width"])]
            # summary.json stores non-finite numbers as null: lambda null = infeasible (NaN); t null = +inf (r = 0)
            lam = NAN if z["lambda_train"] is None else float(z["lambda_train"])
            t = float("inf") if z["t_train"] is None else float(z["t_train"])
            rec = dict(z) | {"t_train": t, "pool": len(scenes), "feasible": int(np.isfinite(lam))}
            if np.isfinite(lam) and scenes:
                rec |= sc.evaluate(scenes, lam, t, float(K["beta"]), dmax, taus)
                rec |= ar.describe(scenes, meta, lam, t, dmax, bins)
            zrows.append(rec)
        write_csv(run_dir / "zero_shot.csv", zrows, sorted({k for x in zrows for k in x}))
        # within-scene AUROC of the rejection scores (main bound)
        lam_crc = next((x.get("lambda_hat_mean", NAN) for x in summary
                        if x["row"] == "main" and x["width"] == "w10" and x["form"] == "crc" and x["r"] == 0.0), NAN)
        score_rows = {"r_hat": ("main", bta), "u": ("main_b_u", bta), "q50": ("main_b_q50", bta),
                      "qfr": ("main_b_bta", "qfr"), "eds": ("main_b_bta", "eds")}
        sc_scenes = {k: ar.scenes_for(frames, row, key, dmax, "w10", chunk=chunk)[0] for k, (row, key) in score_rows.items()}
        au = []
        for lam_kind, lam in (("nominal", float(C["training"]["nominal_lambda"])), ("crc_mean_r0", lam_crc)):
            per = []
            for j, scene in enumerate(sc_scenes["r_hat"]):
                v = ar.violations(scene, lam)
                rec = {"lambda_kind": lam_kind, "lambda": lam, "scene": scene.name, "n_obstacle": int(v.size),
                       "n_violation": int(v.sum())}
                for k, scs in sc_scenes.items():
                    rec[f"auroc_{k}"] = bl.auroc(scs[j].b[scs[j].obstacle], v) if 0 < v.sum() < v.size else NAN
                per.append(rec)
            au += per
            for stat, fn in (("__median__", np.nanmedian), ("__mean__", np.nanmean)):
                rec = {"lambda_kind": lam_kind, "lambda": lam, "scene": stat,
                       "n_obstacle": int(sum(x["n_obstacle"] for x in per)),
                       "n_violation": int(sum(x["n_violation"] for x in per))}
                for k in sc_scenes:
                    vals = np.array([x[f"auroc_{k}"] for x in per], dtype=float)
                    rec[f"auroc_{k}"] = float(fn(vals)) if np.isfinite(vals).any() else NAN
                    rec[f"scenes_defined_{k}"] = int(np.isfinite(vals).sum())
                au.append(rec)
        write_csv(run_dir / "within_scene_auroc.csv", au, sorted({k for x in au for k in x}))
        S = {(x["row"], x["width"], x["form"], x["r"]): x for x in summary}
        g = lambda row, form="crc", r=0.0, key="risk_mean": S.get((row, "w10", form, r), {}).get(key, NAN)  # noqa: E731
        cons = lambda row, r=0.0: g(row, "crc", r, "conservativeness_median_mean")  # noqa: E731
        fa = lambda row, r=0.0: g(row, "crc", r, "false_alarm_20_mean")  # noqa: E731
        med = lambda row, r=0.0: g(row, "crc", r, "empty_median_d_safe_mean")  # noqa: E731
        alpha = float(K["alpha"])
        dec = {"A1a": {"risk": g("main"), "pass": bool(g("main") <= alpha + 0.02)},
               "A1b": {"ssr": g("main", "cov", 0.0, "ssr_mean"), "pass": bool(g("main", "cov", 0.0, "ssr_mean") >= 0.85)},
               "A2": {b: {"delta": cons(b) - cons("main"), "need": need,
                          "pass": bool(cons(b) - cons("main") >= need)}
                      for b, need in (("raw_patch", 0.10), ("road", 0.10), ("gbdt", 0.05))},
               "A3": {b: {"false_alarm_main": fa("main"), "false_alarm_base": fa(b), "median_main": med("main"),
                          "median_base": med(b),
                          "pass": bool(fa("main") <= fa(b) + 0.02 and med("main") >= med(b) - 1.0)}
                      for b in ("raw_patch", "road", "gbdt")},
               "A4": {b: {"delta": cons(b, 0.1) - cons("main", 0.1), "fa_main": fa("main", 0.1), "fa_base": fa(b, 0.1),
                          "pass": bool(cons(b, 0.1) - cons("main", 0.1) >= 0.03 and fa("main", 0.1) <= fa(b, 0.1) + 0.02)}
                      for b in ("main_b_bta", "main_b_u", "main_b_q50")}}
        dec["A2"]["pass"] = all(v["pass"] for v in dec["A2"].values() if isinstance(v, dict))
        dec["A3"]["pass"] = all(v["pass"] for v in dec["A3"].values() if isinstance(v, dict))
        dec["A4"]["pass"] = all(v["pass"] for v in dec["A4"].values() if isinstance(v, dict))
        dec["A1_A3_all"] = bool(dec["A1a"]["pass"] and dec["A1b"]["pass"] and dec["A2"]["pass"] and dec["A3"]["pass"])
        (run_dir / "decision.json").write_text(json.dumps(json_safe(dec), indent=1), encoding="utf-8")
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"wall_seconds": round(time.perf_counter() - t0, 1), "frames": len(frames)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s; %s", name, status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
