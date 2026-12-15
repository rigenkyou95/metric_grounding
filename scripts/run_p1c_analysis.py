"""P1c analysis: ridge probes on frozen UniDepthV2 features, KITTI dev verdict and controls (evaluation side, CPU).

Plan ``docs/p1/p1bc_plan.md`` 3.2-3.5, config ``configs/experiments/p1c_probe.yaml``. Exploratory.
Per variant (RGB only, +K):
- three heads trained on DDAD dev (R1 decomposition, range r80): scale |log s*|, structure log abs_rel_oracle_s,
  direct log abs_rel_raw; ridge with lambda chosen by scene-grouped 5-fold CV on DDAD dev only, refit on all of it;
- KITTI dev predictions; primary score total = (exp(y_scale) - 1) + exp(y_struct); every head is also reported;
- criteria on the primary score (all three): q80 AUROC >= 0.70, >= b1_flip_median AUROC + 0.05 on the same frames,
  within-scene AUROC >= 0.60; drive-bootstrap CI for reference;
- controls: the same pipeline on the three B2 image statistics (a B2 pass makes a feature pass "explained by image
  statistics"); 200 scene-block label permutations within the DDAD scene-length strata (lambda reselected and heads
  refit each time), KITTI AUROC of the primary score as the null distribution; the DDAD mean predictor for KITTI MSE
  and R2 of each head.

Usage (mg-repro):
    python scripts/run_p1c_analysis.py --ddad outputs/<ts>_p1c_features_ddad_dev --kitti outputs/<ts>_p1c_features_kitti_dev

Output: outputs/<YYYYMMDD-HHMMSS>_p1c_analysis/ manifest.json, config.yaml, run.log, input_sha256.json,
    heads.csv, scores.csv, kitti_predictions.csv, permutation_null.csv, verdict.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.probe import CVRidge, scene_folds, stratified_block_permutation, total_score  # noqa: E402
from metric_grounding.eval.scene_monitor import within_scene_auroc  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, auroc_ci, spearman  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "p1c_probe.yaml"
HEADS = ("scale", "struct", "direct")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def targets(rows: list) -> dict:
    s = np.array([fnum(r["s_star"]) for r in rows])
    return {"scale": np.abs(np.log(s)), "struct": np.log([fnum(r["abs_rel_oracle_s"]) for r in rows]),
            "direct": np.log([fnum(r["abs_rel_raw"]) for r in rows])}


def load_features(run: Path, variant: str, scenes: list) -> tuple:
    """(features (n, 2C), [(scene, frame)]) in the given scene order, frames in file order; hashes checked."""
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    X, ids = [], []
    for sc in scenes:
        p = run / variant / f"{sc}.npz"
        if man["extra"]["feature_files_sha256"][f"{variant}/{sc}.npz"] != sha256_file(p):
            raise SystemExit(f"{p}: hash differs from the manifest")
        with np.load(p) as z:
            X.append(z["features"])
            ids += [(sc, str(f)) for f in z["frames"]]
    return np.concatenate(X).astype(np.float64), ids


def checked_run(d: Path, dataset: str) -> list:
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    cfg = load_yaml(d / "config.yaml")
    if man["status"] != "completed" or cfg.get("dataset") != dataset or cfg.get("limit_scenes"):
        raise SystemExit(f"{d}: not a completed full {dataset} feature run")
    if man["extra"]["per_frame_csv_sha256"] != sha256_file(d / "per_frame.csv"):
        raise SystemExit(f"{d}: per_frame.csv changed")
    return list(dict.fromkeys(r["scene"] for r in read_csv(d / "per_frame.csv")))


def criteria(score: np.ndarray, y: np.ndarray, base: np.ndarray, drives: np.ndarray, K: dict) -> dict:
    a, b = auroc(score, y), auroc(base, y)
    ci = auroc_ci(score, y, drives, K["resamples"], K["seed"])
    ws = within_scene_auroc(score, y, drives)["auroc"]
    out = {"auroc": a, "lo": ci["lo"], "hi": ci["hi"], "baseline_auroc": b, "margin": a - b,
           "within_scene_auroc": ws, "c1": bool(a >= K["auroc_min"]), "c2": bool(a - b >= K["baseline_margin"]),
           "c3": bool(ws >= K["within_scene_min"])}
    out["all"] = bool(out["c1"] and out["c2"] and out["c3"])
    return out


def run_heads(cv: CVRidge, Y: dict, Xk: np.ndarray) -> dict:
    out = {}
    for hd in HEADS:
        m = cv.select_and_fit(Y[hd])
        out[hd] = {"model": m, "pred": cv.predict(m, Xk)}
    out["total"] = {"pred": total_score(out["scale"]["pred"], out["struct"]["pred"])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ddad", required=True)
    ap.add_argument("--kitti", required=True)
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    P, K, CT = C["probe"], C["criteria"], C["controls"]
    variants = list(C["features"]["variants"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    runs = {"ddad": Path(a.ddad).resolve(), "kitti": Path(a.kitti).resolve()}
    scenes = {ds: checked_run(runs[ds], ds) for ds in runs}
    inputs = {}

    def h(p: Path) -> Path:
        inputs[str(p)] = sha256_file(p)
        return p

    run_dir = make_run_dir(REPO / paths["outputs_root"], "p1c_analysis")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("p1c_analysis")
    cfg = {"stage": "p1c_analysis", "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
           "feature_runs": {k: str(v) for k, v in runs.items()}, "probe": P, "criteria": K, "controls": CT}
    dump_yaml(cfg, run_dir / "config.yaml")
    manifest = build_manifest(run_name=run_dir.name, argv=sys.argv, config=cfg, repo_root=REPO, seed=P["seed"])
    status, head_rows, score_rows, null_rows, pred_rows, verdict = "failed", [], [], [], [], {}
    try:
        for ds in runs:
            h(runs[ds] / "manifest.json")
        lab_d = {(r["variant"], r["scene"], r["sample_idx"]): r
                 for r in read_csv(h(REPO / P["ddad"]["labels_run"] / "decomp_per_frame.csv")) if r["range"] == "r80"}
        lab_k = {(r["variant"], r["drive"], r["frame"]): r
                 for r in read_csv(h(REPO / P["kitti"]["labels_run"] / "decomp_per_frame.csv"))}
        b2_d = {(r["variant"], r["scene"], r["sample_idx"]): r
                for r in read_csv(h(REPO / P["ddad"]["b2_run"] / "signals_per_frame.csv"))}
        sig_k = {(r["variant"], r["drive"], r["frame"]): r
                 for r in read_csv(h(REPO / P["kitti"]["signals_run"] / "signals_per_frame.csv"))}
        consts = json.loads(h(REPO / P["kitti"]["constants"]).read_text(encoding="utf-8"))
        for v in variants:
            Xd, idd = load_features(runs["ddad"], v, scenes["ddad"])
            Xk, idk = load_features(runs["kitti"], v, scenes["kitti"])
            Ld = [lab_d[(v, s, f)] for s, f in idd]
            Lk = [lab_k[(v, s, f)] for s, f in idk]
            if not all(str(r["frame_valid"]) in ("1", "True", "true") for r in Ld + Lk):
                raise RuntimeError("a frame without valid ground truth")
            Yd, Yk = targets(Ld), targets(Lk)
            sd = np.array([s for s, _ in idd])
            dk = np.array([s for s, _ in idk])
            yq = np.array([fnum(r["abs_rel_raw"]) for r in Lk]) > float(consts["variants"][v]["tau_q80"])
            base = np.array([fnum(sig_k[(v, s, f)]["b1_flip_median"]) for s, f in idk])
            if not np.all(np.isfinite(base)):
                raise RuntimeError("baseline b1_flip_median missing on KITTI frames")
            fold_of = scene_folds(sd.tolist(), P["folds"], P["seed"])
            fr = np.array([fold_of[s] for s in sd])
            sets = {"features": (Xd, Xk),
                    "b2": (np.array([[fnum(b2_d[(v, s, f)][c]) for c in P["b2_features"]] for s, f in idd]),
                           np.array([[fnum(sig_k[(v, s, f)][c]) for c in P["b2_features"]] for s, f in idk]))}
            res = {}
            for kind, (XD, XK) in sets.items():
                cv = CVRidge(XD, fr, P["lambdas"])
                R = run_heads(cv, Yd, XK)
                res[kind] = R
                for hd in HEADS:
                    m, pr = R[hd]["model"], R[hd]["pred"]
                    mean_pred = float(np.mean(Yd[hd]))
                    mse = float(np.mean((pr - Yk[hd]) ** 2))
                    mse0 = float(np.mean((mean_pred - Yk[hd]) ** 2))
                    head_rows.append({"variant": v, "features": kind, "head": hd, "lambda": m["lambda"],
                                      "cv_mse": json.dumps(m["cv_mse"]), "kitti_mse": mse,
                                      "kitti_mse_mean_predictor": mse0, "kitti_r2": 1.0 - mse / mse0,
                                      "kitti_spearman_target": spearman(pr, Yk[hd])})
                for hd in (*HEADS, "total"):
                    c = criteria(R[hd]["pred"], yq, base, dk, K)
                    score_rows.append({"variant": v, "features": kind, "score": hd, "n": int(yq.size),
                                       "pos": int(yq.sum()), **c})
                log.info("%s %s: total AUROC %.3f (b1 %.3f), within %.3f", v, kind,
                         score_rows[-1]["auroc"], score_rows[-1]["baseline_auroc"], score_rows[-1]["within_scene_auroc"])
            for i, (s, f) in enumerate(idk):
                pred_rows.append({"variant": v, "drive": s, "frame": f, "q80": int(yq[i]), "b1_flip_median": base[i],
                                  **{f"feat_{hd}": res["features"][hd]["pred"][i] for hd in (*HEADS, "total")},
                                  **{f"b2_{hd}": res["b2"][hd]["pred"][i] for hd in (*HEADS, "total")}})
            # permutation null (features, primary score)
            obs = [r for r in score_rows if (r["variant"], r["features"], r["score"]) == (v, "features", "total")][0]
            cv = CVRidge(Xd, fr, P["lambdas"])
            rng = np.random.default_rng(int(CT["permutation_seed"]))
            null = []
            for i in range(int(CT["permutations"])):
                p = stratified_block_permutation(sd, rng)
                R = run_heads(cv, {hd: Yd[hd][p] for hd in HEADS}, Xk)
                null.append(auroc(R["total"]["pred"], yq))
                null_rows.append({"variant": v, "permutation": i, "auroc": null[-1],
                                  **{f"lambda_{hd}": R[hd]["model"]["lambda"] for hd in HEADS}})
            null = np.array(null)
            b2 = [r for r in score_rows if (r["variant"], r["features"], r["score"]) == (v, "b2", "total")][0]
            verdict[v] = {"features_total": {k: obs[k] for k in ("auroc", "baseline_auroc", "margin",
                                                                  "within_scene_auroc", "c1", "c2", "c3", "all")},
                          "b2_total_all": b2["all"],
                          "permutation": {"n": int(null.size), "frac_null_ge_observed": float(np.mean(null >= obs["auroc"])),
                                          "null_median": float(np.median(null)),
                                          "null_q95": float(np.percentile(null, 95))},
                          "exploratory_positive": bool(obs["all"] and not b2["all"]),
                          "explained_by_image_statistics": bool(obs["all"] and b2["all"])}
            log.info("%s verdict: %s", v, verdict[v])
        verdict["p1c"] = "exploratory positive" if any(verdict[v]["exploratory_positive"] for v in variants) \
            else "negative"
        for name, rows in (("heads.csv", head_rows), ("scores.csv", score_rows),
                           ("permutation_null.csv", null_rows), ("kitti_predictions.csv", pred_rows)):
            with open(run_dir / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        (run_dir / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("P1c analysis failed")
        raise
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s %s", status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
