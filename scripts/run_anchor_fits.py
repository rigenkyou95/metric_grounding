"""E1-5b candidate stage: per-frame OLS and Huber fits of scale-only and affine models to anchors.

Reads only a completed ``run_candidates.py`` run (``<drive>/anchors.csv``,
``<drive>/candidate_per_frame.csv``). Runs under the ground-truth guard: LiDAR of every drive,
the reference GT npz and the cached legacy GT cannot be opened, and evaluation code cannot be
imported. Fit procedure: geometry/robust_fit.py (constants fixed in docs/e1_h2h3_plan.md 3.1).

Per frame (``fits.csv``): ``s_geo`` (legacy scale); ``{scale,affine}_{ols,huber}_*`` fitted to
all ratio-valid anchors with x = 1/z_geo, y = raw; for each fit the fraction of road-mask
pixels without a depth (raw - b <= 0) and the 5-fold anchor cross-validation error; Spearman
rho(r_i, z_geo) of r_i = z_geo * raw over the ratio-valid and the IQR-retained anchors.
``selection.json``: the ground-truth-free choice between OLS and Huber
(docs/e1_h2h3_plan.md Section 3.2), fixed before any LiDAR evaluation.

Usage:
    python scripts/run_anchor_fits.py --candidates outputs/<run_candidates run>

Output: outputs/<YYYYMMDD-HHMMSS>_anchor_fits/
    manifest.json, config.yaml, run.log, fits.csv, selection.json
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
from scipy.stats import spearmanr  # noqa: E402

from metric_grounding.geometry.robust_fit import (FITTERS, HUBER_C, MAD_TO_SIGMA,  # noqa: E402
                                                  anchor_cv_error, depth_from_fit)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

MIN_POINTS = 8  # protocol iet_kitti_v1 alignment.min_ratios
CV_FOLDS = 5
ESTIMATORS = ("ols", "huber")
# selection rule (plan Section 3.2), fixed before the LiDAR evaluation
SEL_FRAME_FAIL_FRAC, SEL_ROAD_FAIL_PP, SEL_CV_TIE_REL = 0.01, 0.005, 0.01
FIT_FIELDS = ("a", "b", "n", "sigma", "delta", "iterations", "converged",
              "degenerate_scale", "downweighted_frac")


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def spearman(r, z):
    if len(r) < 3 or np.ptp(z) == 0 or np.ptp(r) == 0:
        return ""
    return float(spearmanr(r, z).statistic)


def fit_frame(drive, cand, anchors, raw, road):
    row = {"drive": drive, "frame": cand["frame"],
           "candidate_valid": int(cand["candidate_valid"]),
           "reason": cand["reason"], "s_geo": cand["s_geo"]}
    a = [r for r in anchors if r["ratio_valid"] == "1"]
    x = np.array([1.0 / float(r["z_geo"]) for r in a])
    y = np.array([float(r["raw"]) for r in a])
    z = np.array([float(r["z_geo"]) for r in a])
    keep = np.array([r["retained"] == "1" for r in a], dtype=bool)
    row["n_ratio_valid"] = len(a)
    row["n_retained"] = int(keep.sum())
    road_raw = raw[road]
    for est in ESTIMATORS:
        for model, affine in (("scale", False), ("affine", True)):
            name = f"{model}_{est}"
            f = FITTERS[est](x, y, affine=affine, min_points=MIN_POINTS)
            ok = f is not None and f.a > 0
            row[f"{name}_valid"] = int(ok)
            row[f"{name}_status"] = ("too_few_anchors" if f is None
                                     else "ok" if ok else "nonpositive_a")
            for k in FIT_FIELDS:
                row[f"{name}_{k}"] = "" if f is None else getattr(f, k)
            row[f"{name}_road_fail_frac"] = (
                float(np.mean(~np.isfinite(depth_from_fit(road_raw, f.a, f.b))))
                if ok and road_raw.size else "")
            cv = (anchor_cv_error(x, y, affine=affine, method=est, k=CV_FOLDS,
                                  min_points=MIN_POINTS) if f is not None else None)
            row[f"{name}_cv_err"] = "" if cv is None else cv
    r = z * y
    row["spearman_r_z_ratio_valid"] = spearman(r, z)
    row["spearman_r_z_retained"] = spearman(r[keep], z[keep]) if keep.any() else ""
    return row


def select_estimator(rows):
    """Ground-truth-free choice between OLS and Huber (plan Section 3.2)."""
    frames = [r for r in rows if r["candidate_valid"] == 1]
    n = len(frames)
    st = {}
    for est in ESTIMATORS:
        name = f"affine_{est}"
        fails = sum(1 for r in frames if r[f"{name}_valid"] != 1)
        road = [r[f"{name}_road_fail_frac"] for r in frames if r[f"{name}_road_fail_frac"] != ""]
        both = [r for r in frames if r["affine_ols_cv_err"] != "" and r["affine_huber_cv_err"] != ""]
        cv = [r[f"{name}_cv_err"] for r in both]
        cv_s = [r[f"scale_{est}_cv_err"] for r in frames if r[f"scale_{est}_cv_err"] != ""]
        st[est] = {"frames": n, "affine_frame_failures": fails,
                   "affine_road_fail_frac_mean": float(np.mean(road)) if road else None,
                   "affine_cv_err_mean": float(np.mean(cv)) if cv else None,
                   "affine_cv_err_median": float(np.median(cv)) if cv else None,
                   "cv_frames": len(both),
                   "scale_cv_err_mean": float(np.mean(cv_s)) if cv_s else None}
    o, h = st["ols"], st["huber"]
    reason = None
    for bad, good in (("ols", "huber"), ("huber", "ols")):
        if (st[bad]["affine_frame_failures"] - st[good]["affine_frame_failures"]
                >= SEL_FRAME_FAIL_FRAC * n):
            chosen, reason = good, f"{bad}: more affine frame failures"
            break
        if (st[bad]["affine_road_fail_frac_mean"] - st[good]["affine_road_fail_frac_mean"]
                >= SEL_ROAD_FAIL_PP):
            chosen, reason = good, f"{bad}: more road pixels without affine depth"
            break
    if reason is None:
        rel = abs(o["affine_cv_err_mean"] - h["affine_cv_err_mean"]) / min(
            o["affine_cv_err_mean"], h["affine_cv_err_mean"])
        if rel < SEL_CV_TIE_REL:
            chosen, reason = "huber", f"CV errors within {rel:.4f} relative: tie -> huber (D8)"
        else:
            chosen = "ols" if o["affine_cv_err_mean"] < h["affine_cv_err_mean"] else "huber"
            reason = f"lower mean affine anchor CV error (relative difference {rel:.4f})"
    return {"chosen": chosen, "reason": reason, "stats": st,
            "rule": {"frame_fail_frac": SEL_FRAME_FAIL_FRAC, "road_fail_pp": SEL_ROAD_FAIL_PP,
                     "cv_tie_rel": SEL_CV_TIE_REL, "cv_folds": CV_FOLDS}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="anchor_fits")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cand_dir = (REPO / args.candidates).resolve()
    cm = load_yaml(cand_dir / "config.yaml")
    drives = cm["sequences"]
    root = Path(paths["kitti_raw_root"])
    legacy = paths["legacy"]
    guard = GroundTruthGuard(
        forbidden_dirs=[root / d[:10] / d / "velodyne_points" for d in drives]
        + [legacy["cached_gt_depth"]],
        forbidden_files=[paths["monodepth2"]["eigen_gt_depths"]])
    config = {"stage": "anchor_fits", "candidates_run": str(cand_dir),
              "candidates_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "candidates_split": cm.get("split"), "drives": drives,
              "fit": {"x": "1/z_geo", "y": "raw (DA V2 output)",
                      "anchors": "ratio_valid (all, not only IQR-retained)",
                      "min_points": MIN_POINTS, "huber_c": HUBER_C,
                      "mad_to_sigma": MAD_TO_SIGMA,
                      "initial_fit": {"scale": "median(y/x)",
                                      "affine": "siegelslopes hierarchical"},
                      "irls_tol": 1e-10, "irls_max_iter": 200, "estimators": list(ESTIMATORS),
                      "cv_folds": CV_FOLDS,
                      "selection_rule": {"frame_fail_frac": SEL_FRAME_FAIL_FRAC,
                                         "road_fail_pp": SEL_ROAD_FAIL_PP,
                                         "cv_tie_rel": SEL_CV_TIE_REL},
                      "frame_valid": "fit exists and a > 0"},
              "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_anchor_fits")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status, rows = "failed", []
    try:
        with guard:
            for d in drives:
                cands = read_csv(cand_dir / d / "candidate_per_frame.csv")
                anchors = read_csv(cand_dir / d / "anchors.csv")
                by_frame = {}
                for a in anchors:
                    by_frame.setdefault(a["frame"], []).append(a)
                for c in cands:
                    fr = c["frame"]
                    raw = np.load(cand_dir / d / "depth_rel" / f"{fr}.npy")
                    road = np.load(cand_dir / d / "masks" / f"{fr}.npz")["road"] > 0
                    rows.append(fit_frame(d, c, by_frame.get(fr, []), raw, road))
        with open(run_dir / "fits.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        selection = select_estimator(rows)
        (run_dir / "selection.json").write_text(json.dumps(selection, indent=2),
                                                encoding="utf-8")
        log.info("estimator selection: %s", json.dumps(selection))
        counts = {}
        for name in [f"{m}_{e}" for e in ESTIMATORS for m in ("scale", "affine")]:
            vals = [r[f"{name}_status"] for r in rows]
            counts[name] = {s: vals.count(s) for s in sorted(set(vals))}
            counts[name]["not_converged"] = sum(1 for r in rows
                                                if r[f"{name}_converged"] is False)
            counts[name]["degenerate_scale"] = sum(1 for r in rows
                                                   if r[f"{name}_degenerate_scale"] is True)
        log.info("frames %d, fit status %s", len(rows), counts)
        ids = [f"{r['drive']}/{r['frame']}" for r in rows]
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        manifest["extra"] = {"fit_status": counts, "selection": selection,
                             "gt_guard": {"forbidden_dirs": guard.forbidden_dirs,
                                          "forbidden_files": sorted(guard.forbidden_files),
                                          "blocked_open_attempts": guard.blocked,
                                          "eval_package_imported": any(
                                              m.startswith("metric_grounding.eval")
                                              for m in sys.modules)}}
        status = "completed"
    except Exception:
        log.exception("anchor fits failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
