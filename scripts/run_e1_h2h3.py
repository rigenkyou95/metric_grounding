"""E1-5b / E1-6 evaluation: H2 (scale-only vs affine alignment) and H3 (geometry anchor error).

Evaluation stage (reads LiDAR; every LiDAR-fitted quantity is named ``oracle_*``). Inputs:
a completed ``run_candidates.py --split eigen_test`` run (raw DA V2 output, road masks,
anchors) and the ``run_anchor_fits.py`` run made from it (fits from anchors only).
Design and decision rules: docs/e1_h2h3_plan.md (D6-D9).

GT definitions: ``monodepth2`` (Velodyne x; regenerated and checked bitwise against
gt_depths.npz) and ``camz`` (``legacy_v1`` projection, camera Z). H2 primary = monodepth2,
H3 primary = camz (D7).

H2, per frame with a valid candidate, for each GT definition and pixel set
(``road_heldout`` = standard_eigen pixels in the road mask minus the anchor pixels;
``all`` = standard_eigen pixels):
- group ``anchor``: scale_legacy (s_geo / raw) and {scale,affine}_{ols,huber}, scored on the
  pixels valid for all five (standard_eigen rule; affine pixels with raw - b <= 0 fail);
- group ``oracle``: oracle_{scale,affine}_{ols,huber} fitted to that GT on the frame's road
  pixels (in-sample on the road set; analysis only).
The D6 rule is applied to the estimator chosen GT-free in the fits run (``selection.json``)
and, as secondary, to the other one.
H3, per anchor: LiDAR depth at the exact anchor pixel (0 = none), signed relative error
(z_geo - z_lidar) / z_lidar, and the features of the plan (Section 4).

Usage:
    python scripts/run_e1_h2h3.py --candidates outputs/<cands> --fits outputs/<fits>

Output: outputs/<YYYYMMDD-HHMMSS>_e1_h2h3/
    manifest.json, config.yaml, run.log, frames.txt, h2_per_frame.csv, h3_anchors.csv,
    summary.json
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
from scipy.ndimage import distance_transform_edt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from metric_grounding.data.gt_monodepth2 import (project_velodyne_monodepth2,  # noqa: E402
                                                 rect_image_size)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.eval.protocols import (STANDARD_EIGEN,  # noqa: E402
                                             evaluate_standard_frame, standard_eigen_mask)
from metric_grounding.geometry.alignment import rel_from_raw  # noqa: E402
from metric_grounding.geometry.robust_fit import FITTERS, depth_from_fit  # noqa: E402
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"
GT_DEFS = ("monodepth2", "camz")
SETS = ("road_heldout", "all")
ESTIMATORS = ("ols", "huber")
ANCHOR_METHODS = ("scale_legacy",) + tuple(f"{m}_{e}" for e in ESTIMATORS
                                           for m in ("scale", "affine"))
ORACLE_METHODS = tuple(f"oracle_{m}" for m in ANCHOR_METHODS[1:])
METRICS = ("AbsRel", "RMSE", "delta1")
RAW_CLIP_MIN = 1e-6  # iet_kitti_v1 alignment.raw_clip_min
MIN_POINTS = 8
DEPTH_BINS = ((8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40))
ROW_BINS = tuple((a, a + 20) for a in range(180, 380, 20))
LAT_BINS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 100))
EDGE_BINS = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 10000))
# D6 decision rule (pre-registered)
D6_NEEDED_REL, D6_NEEDED_WIN, D6_NOT_NEEDED_REL = 0.10, 0.60, 0.03


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def h2_frame(gt, raw, road, anchor_px, fit, preds, gt_name, drive, frame):
    """H2 rows of one frame and one GT definition (both pixel sets, both groups)."""
    rows = []
    base = standard_eigen_mask(gt, STANDARD_EIGEN)
    # oracle fits on the frame's road pixels with valid GT and positive finite raw
    sel = base & road & np.isfinite(raw) & (raw > 0)
    x, y = 1.0 / gt[sel].astype(np.float64), raw[sel].astype(np.float64)
    ofits = {f"oracle_{m}_{e}": FITTERS[e](x, y, affine=(m == "affine"), min_points=MIN_POINTS)
             for e in ESTIMATORS for m in ("scale", "affine")}
    opreds = {k: depth_from_fit(raw, f.a, f.b) for k, f in ofits.items()
              if f is not None and f.a > 0}
    held = road & ~anchor_px
    for set_name in SETS:
        g = np.where(held, gt, 0).astype(gt.dtype) if set_name == "road_heldout" else gt
        for group, p in (("anchor", preds), ("oracle", opreds)):
            row = {"drive": drive, "frame": frame, "gt": gt_name, "set": set_name,
                   "group": group, "road_fit_pixels": int(sel.sum())}
            if group == "oracle":
                for k, f in ofits.items():
                    row[f"{k}_a"] = "" if f is None else f.a
                    row[f"{k}_b"] = "" if f is None else f.b
                    row[f"{k}_n"] = "" if f is None else f.n
            if group == "oracle" and len(p) < len(ORACLE_METHODS):
                row["status"] = "oracle_fit_invalid"
                rows.append(row)
                continue
            try:
                r = evaluate_standard_frame(g, p, STANDARD_EIGEN)
            except ValueError as exc:
                row["status"] = f"skipped: {exc}"
                rows.append(row)
                continue
            row["status"] = "ok"
            row["gt_pixels"] = r["gt_pixels"]
            row["common_pixels"] = r["common_pixels"]
            for m in p:
                row[f"{m}_failed_frac"] = r[f"{m}_failed_frac"]
                for k in METRICS:
                    row[f"{m}_{k}"] = r[f"{m}_{k}"]
            rows.append(row)
    return rows


def h3_rows(anchors, lidar, road_dist, cx, fx, drive, frame):
    out = []
    for a in anchors:
        xx, yy = int(a["x"]), int(a["y"])
        z = float(a["z_geo"])
        row = {"drive": drive, "date": drive[:10], "frame": frame, "x": xx, "y": yy,
               "z_geo": z, "ratio_valid": int(a["ratio_valid"]),
               "retained": int(a["retained"]), "u_offset_px": xx - cx,
               "lateral_m": (xx - cx) * z / fx, "dist_road_edge_px": float(road_dist[yy, xx])}
        for name, d in lidar.items():
            v = float(d[yy, xx])
            row[f"lidar_{name}"] = v
            row[f"err_{name}"] = (z - v) / v if v > 0 else ""
        out.append(row)
    return out


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def summarize_h2(rows, subsets):
    out = {}
    for sub, drives in subsets.items():
        for gt_name in GT_DEFS:
            for set_name in SETS:
                key = f"{sub}|{gt_name}|{set_name}"
                s = {}
                rs = [r for r in rows if r["drive"] in drives and r["gt"] == gt_name
                      and r["set"] == set_name and r["group"] == "anchor" and r["status"] == "ok"]
                s["frames"] = len(rs)
                for m in ANCHOR_METHODS:
                    for k in METRICS:
                        s[f"{m}_{k}"] = _mean([r[f"{m}_{k}"] for r in rs])
                    s[f"{m}_failed_frac_mean"] = _mean([r[f"{m}_failed_frac"] for r in rs])
                    s[f"{m}_frames_with_failures"] = sum(1 for r in rs
                                                         if r[f"{m}_failed_frac"] > 0)
                for e in ESTIMATORS if rs else ():
                    sc, af = s[f"scale_{e}_AbsRel"], s[f"affine_{e}_AbsRel"]
                    s[f"{e}|affine_vs_scale_rel_improvement"] = (sc - af) / sc
                    s[f"{e}|affine_wins_frac"] = _mean([r[f"affine_{e}_AbsRel"]
                                                        < r[f"scale_{e}_AbsRel"] for r in rs])
                    lg = s["scale_legacy_AbsRel"]
                    s[f"{e}|affine_vs_scale_legacy_rel_improvement"] = (lg - af) / lg
                    s[f"{e}|affine_wins_vs_legacy_frac"] = _mean(
                        [r[f"affine_{e}_AbsRel"] < r["scale_legacy_AbsRel"] for r in rs])
                    s[f"{e}|d6_verdict"] = d6_verdict(s, e)
                ro = [r for r in rows if r["drive"] in drives and r["gt"] == gt_name
                      and r["set"] == set_name and r["group"] == "oracle" and r["status"] == "ok"]
                s["oracle_frames"] = len(ro)
                for m in ORACLE_METHODS:
                    for k in METRICS:
                        s[f"{m}_{k}"] = _mean([r[f"{m}_{k}"] for r in ro])
                    s[f"{m}_failed_frac_mean"] = _mean([r[f"{m}_failed_frac"] for r in ro])
                for e in ESTIMATORS if ro else ():
                    sc, af = s[f"oracle_scale_{e}_AbsRel"], s[f"oracle_affine_{e}_AbsRel"]
                    s[f"{e}|oracle_affine_vs_scale_rel_improvement"] = (sc - af) / sc
                    s[f"{e}|oracle_affine_wins_frac"] = _mean(
                        [r[f"oracle_affine_{e}_AbsRel"] < r[f"oracle_scale_{e}_AbsRel"]
                         for r in ro])
                out[key] = s
    return out


def d6_verdict(s, est):
    imp, win = s.get(f"{est}|affine_vs_scale_rel_improvement"), s.get(f"{est}|affine_wins_frac")
    if imp is None:
        return "no_frames"
    if imp >= D6_NEEDED_REL and win >= D6_NEEDED_WIN:
        return "shift_term_needed"
    if imp < D6_NOT_NEEDED_REL:
        return "shift_term_not_needed"
    return "inconclusive"


def bin_stats(rows, key, bins, err):
    out = []
    for a, b in bins:
        rs = [r for r in rows if a <= r[key] < b]
        e = np.array([r[err] for r in rs if r[err] != ""], dtype=float)
        out.append({"bin": f"{a}-{b}", "anchors": len(rs), "with_lidar": int(e.size),
                    "coverage": e.size / len(rs) if rs else None,
                    "median_signed": float(np.median(e)) if e.size else None,
                    "median_abs": float(np.median(np.abs(e))) if e.size else None,
                    "mean_abs": float(np.mean(np.abs(e))) if e.size else None,
                    "p90_abs": float(np.percentile(np.abs(e), 90)) if e.size else None})
    return out


def summarize_h3(rows, subsets):
    out = {}
    for sub, drives in subsets.items():
        rs_all = [r for r in rows if r["drive"] in drives]
        for gt_name in GT_DEFS:
            err = f"err_{gt_name}"
            for which, rs in (("all_anchors", rs_all),
                              ("retained", [r for r in rs_all if r["retained"] == 1])):
                e = np.array([r[err] for r in rs if r[err] != ""], dtype=float)
                s = {"anchors": len(rs), "with_lidar": int(e.size),
                     "coverage": e.size / len(rs) if rs else None,
                     "median_signed": float(np.median(e)) if e.size else None,
                     "median_abs": float(np.median(np.abs(e))) if e.size else None,
                     "mean_abs": float(np.mean(np.abs(e))) if e.size else None}
                cov = [r for r in rs if r[err] != ""]
                for feat in ("z_geo", "y", "lateral_m", "dist_road_edge_px"):
                    vals = np.array([abs(r[feat]) if feat == "lateral_m" else r[feat]
                                     for r in cov], dtype=float)
                    s[f"spearman_abs_err_vs_{feat}"] = (
                        float(spearmanr(np.abs([r[err] for r in cov]), vals).statistic)
                        if len(cov) > 2 else None)
                s["by_depth"] = bin_stats(rs, "z_geo", DEPTH_BINS, err)
                s["by_row"] = bin_stats(rs, "y", ROW_BINS, err)
                lat = [dict(r, abs_lateral_m=abs(r["lateral_m"])) for r in rs]
                s["by_abs_lateral_m"] = bin_stats(lat, "abs_lateral_m", LAT_BINS, err)
                s["by_dist_road_edge_px"] = bin_stats(rs, "dist_road_edge_px", EDGE_BINS, err)
                by_drive = {}
                for d in sorted({r["drive"] for r in rs}):
                    ed = np.array([r[err] for r in rs if r["drive"] == d and r[err] != ""],
                                  dtype=float)
                    nd = sum(1 for r in rs if r["drive"] == d)
                    by_drive[d] = {"anchors": nd, "with_lidar": int(ed.size),
                                   "median_signed": float(np.median(ed)) if ed.size else None,
                                   "median_abs": float(np.median(np.abs(ed))) if ed.size else None}
                s["by_drive"] = by_drive
                out[f"{sub}|{gt_name}|{which}"] = s
    return out


def ratio_depth_bins(anchor_rows):
    """Pooled r_i / median_frame(r) per depth bin over ratio-valid anchors (H2 correlation)."""
    per_frame = {}
    for r in anchor_rows:
        per_frame.setdefault((r["drive"], r["frame"]), []).append(r)
    norm = []
    for rs in per_frame.values():
        rr = np.array([r["z_geo"] * r["raw"] for r in rs])
        med = np.median(rr)
        norm += [(r["z_geo"], v / med) for r, v in zip(rs, rr)]
    z = np.array([a for a, _ in norm])
    v = np.array([b for _, b in norm])
    return [{"bin": f"{a}-{b}", "anchors": int(((z >= a) & (z < b)).sum()),
             "median_r_over_frame_median": float(np.median(v[(z >= a) & (z < b)]))
             if ((z >= a) & (z < b)).any() else None} for a, b in DEPTH_BINS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="e1_h2h3")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    e1 = load_yaml(REPO / PROTOCOL)
    cand_dir = (REPO / args.candidates).resolve()
    fits_dir = (REPO / args.fits).resolve()
    fits_cfg = load_yaml(fits_dir / "config.yaml")
    selection = json.loads((fits_dir / "selection.json").read_text(encoding="utf-8"))
    chosen = selection["chosen"]
    other = next(e for e in ESTIMATORS if e != chosen)
    if Path(fits_cfg["candidates_run"]).resolve() != cand_dir:
        raise RuntimeError("the fits run was not made from this candidate run")
    for d in (cand_dir, fits_dir):
        if json.loads((d / "manifest.json").read_text(encoding="utf-8"))["status"] != "completed":
            raise RuntimeError(f"{d} is not a completed run")
    split_file = Path(paths["monodepth2"]["eigen_test_files"])
    gt_npz = Path(paths["monodepth2"]["eigen_gt_depths"])
    if sha256_file(split_file) != e1["split"]["file_sha256"]:
        raise RuntimeError("split file hash mismatch")
    if sha256_file(gt_npz) != e1["ground_truth"]["reference_sha256"]:
        raise RuntimeError("reference GT hash mismatch")
    entries = {(e.drive, e.frame): e for e in read_split_file(split_file)}
    subsets = {name: {e.drive for e in entries.values()
                      if e.drive not in s["exclude_drives"]}
               for name, s in e1["split"]["subsets"].items()}
    root = Path(paths["kitti_raw_root"])
    config = {"stage": "e1_h2h3", "protocol_file": PROTOCOL,
              "protocol_sha256": sha256_file(REPO / PROTOCOL),
              "candidates_run": str(cand_dir),
              "candidates_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "fits_run": str(fits_dir),
              "fits_manifest_sha256": sha256_file(fits_dir / "manifest.json"),
              "estimator_selection": selection,
              "gt_definitions": list(GT_DEFS), "h2_primary_gt": "monodepth2",
              "h3_primary_gt": "camz", "sets": list(SETS),
              "anchor_methods": list(ANCHOR_METHODS), "oracle_methods": list(ORACLE_METHODS),
              "d6_rule": {"needed_rel_improvement": D6_NEEDED_REL,
                          "needed_win_frac": D6_NEEDED_WIN,
                          "not_needed_rel_improvement_below": D6_NOT_NEEDED_REL,
                          "applies_to": "all|monodepth2|road_heldout, affine vs scale with "
                                        "the GT-free chosen estimator, AbsRel"},
              "bins": {"depth": DEPTH_BINS, "row": ROW_BINS, "abs_lateral_m": LAT_BINS,
                       "dist_road_edge_px": EDGE_BINS},
              "subsets": {k: sorted(v) for k, v in subsets.items()}, "paths": paths}

    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_e1_h2h3")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status = "failed"
    try:
        fits = read_csv(fits_dir / "fits.csv")
        ref_gt = np.load(gt_npz, allow_pickle=True)["data"]
        calib, h2, h3, anchor_rows, ids = {}, [], [], [], []
        anchors_by = {}
        for d in sorted({f["drive"] for f in fits}):
            for a in read_csv(cand_dir / d / "anchors.csv"):
                anchors_by.setdefault((d, a["frame"]), []).append(a)
        for f in fits:
            if f["candidate_valid"] != "1":
                continue
            drive, frame = f["drive"], f["frame"]
            e = entries[(drive, frame)]
            if e.date not in calib:
                calib[e.date] = (load_kitti_calib(root / e.date), rect_image_size(root / e.date))
            cal = calib[e.date][0]
            velo = root / e.date / drive / "velodyne_points" / "data" / f"{frame}.bin"
            pts = load_velodyne_bin(velo)
            gt_md2 = project_velodyne_monodepth2(pts, *calib[e.date])
            ref = ref_gt[e.index]
            if not (gt_md2.dtype == ref.dtype and gt_md2.shape == ref.shape
                    and gt_md2.tobytes() == ref.tobytes()):
                raise RuntimeError(f"GT of {drive}/{frame} differs from gt_depths.npz")
            raw = np.load(cand_dir / drive / "depth_rel" / f"{frame}.npy")
            if raw.shape != gt_md2.shape:
                raise RuntimeError(f"{drive}/{frame}: raw {raw.shape} != gt {gt_md2.shape}")
            gt_camz = project_velodyne_legacy_v1(pts, cal, *raw.shape)
            road = np.load(cand_dir / drive / "masks" / f"{frame}.npz")["road"] > 0
            anchors = anchors_by.get((drive, frame), [])
            anchor_px = np.zeros(raw.shape, dtype=bool)
            for a in anchors:
                anchor_px[int(a["y"]), int(a["x"])] = True
            preds = {"scale_legacy": float(f["s_geo"]) * rel_from_raw(raw, RAW_CLIP_MIN)
                     .astype(np.float64)}
            for name in ANCHOR_METHODS[1:]:
                if f[f"{name}_valid"] == "1":
                    preds[name] = depth_from_fit(raw, float(f[f"{name}_a"]),
                                                 float(f[f"{name}_b"]))
            ids.append(f"{drive}/{frame}")
            if len(preds) == len(ANCHOR_METHODS):
                for gt_name, gt in (("monodepth2", gt_md2), ("camz", gt_camz)):
                    h2 += h2_frame(gt, raw, road, anchor_px, f, preds, gt_name, drive, frame)
            intr = cal.intrinsics()
            dist = distance_transform_edt(road)
            h3 += h3_rows(anchors, {"camz": gt_camz, "monodepth2": gt_md2}, dist,
                          float(intr["cx"]), float(intr["fx"]), drive, frame)
            anchor_rows += [{"drive": drive, "frame": frame, "z_geo": float(a["z_geo"]),
                             "raw": float(a["raw"])} for a in anchors if a["ratio_valid"] == "1"]
        log.info("frames with a valid candidate: %d; GT bitwise identical to gt_depths.npz",
                 len(ids))
        h2_sum = summarize_h2(h2, subsets)
        rho = {}
        for sub, drives in subsets.items():
            fr = [f for f in fits if f["drive"] in drives and f["candidate_valid"] == "1"]
            for col in ("spearman_r_z_ratio_valid", "spearman_r_z_retained"):
                v = np.array([float(f[col]) for f in fr if f[col] != ""])
                rho[f"{sub}|{col}"] = {"frames": int(v.size), "median": float(np.median(v)),
                                       "frac_negative": float(np.mean(v < 0)),
                                       "p25": float(np.percentile(v, 25)),
                                       "p75": float(np.percentile(v, 75))}
            # b / a: the shift expressed as an inverse-depth offset (1/m): raw = a (1/Z + b/a)
            ba = np.array([float(f[f"affine_{chosen}_b"]) / float(f[f"affine_{chosen}_a"])
                           for f in fr if f[f"affine_{chosen}_valid"] == "1"])
            rho[f"{sub}|affine_b_over_a_per_m"] = {
                "frames": int(ba.size), "median": float(np.median(ba)),
                "p25": float(np.percentile(ba, 25)), "p75": float(np.percentile(ba, 75)),
                "frac_positive": float(np.mean(ba > 0))}
        prim = h2_sum["all|monodepth2|road_heldout"]
        summary = {"frames_valid_candidate": len(ids), "estimator_selection": selection,
                   "h2": h2_sum,
                   "h2_primary_verdict": {"estimator": chosen,
                                          "verdict": prim.get(f"{chosen}|d6_verdict"),
                                          "secondary_estimator": other,
                                          "secondary_verdict": prim.get(f"{other}|d6_verdict")},
                   "h2_ratio_depth": {"spearman": rho,
                                      "pooled_bins_all": ratio_depth_bins(anchor_rows)},
                   "h3": summarize_h3(h3, subsets)}
        log.info("H2 primary (all, monodepth2, road_heldout): %s",
                 json.dumps({k: v for k, v in h2_sum["all|monodepth2|road_heldout"].items()
                             if not isinstance(v, (list, dict))}))
        s3 = summary["h3"]["all|camz|all_anchors"]
        log.info("H3 primary (all, camz): coverage %.3f median signed %.4f median abs %.4f",
                 s3["coverage"], s3["median_signed"], s3["median_abs"])
        (run_dir / "frames.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        write_csv(run_dir / "h2_per_frame.csv", h2)
        write_csv(run_dir / "h3_anchors.csv", h3)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        manifest["extra"] = {"h2_primary_verdict": summary["h2_primary_verdict"]}
        status = "completed"
    except Exception:
        log.exception("H2/H3 evaluation failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
