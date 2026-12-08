"""E1-6b: oracle camera height / pitch from LiDAR, and their effect on H3 and H2 (analysis only).

Evaluation stage. Inputs: the E1-5a candidate run (masks, raw DA V2 output, protocol) and the
E1-5b/E1-6 evaluation run (``h3_anchors.csv``: anchor pixels with exact-pixel camera-Z LiDAR).
Design: docs/e1_h2h3_plan.md Section 6.

1. Fit (H, pitch) with eval/oracle_extrinsics.py at the levels ``oracle_global``,
   ``oracle_date``, ``oracle_drive`` and ``oracle_date_lodo`` (other drives of the same date).
2. For every level, re-run the unchanged geometry candidate with the oracle camera on all
   frames of the candidate run, and refit scale_huber / affine_huber on the new anchors.
3. Score: per-anchor error against exact-pixel camera-Z LiDAR (H3); H2 metrics on road pixels
   minus the anchor pixels of both the fixed and the oracle anchor sets (identical pixels for
   all methods), for GT monodepth2 and camera Z, on frames valid under both cameras.

Usage:
    python scripts/run_e1_oracle_extrinsics.py --candidates outputs/<cands> --h2h3 outputs/<eval>

Output: outputs/<YYYYMMDD-HHMMSS>_e1_oracle_extrinsics/
    manifest.json, config.yaml, run.log, extrinsics.csv, per_frame.csv, anchors.csv,
    summary.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_monodepth2 import (project_velodyne_monodepth2,  # noqa: E402
                                                 rect_image_size)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.eval.oracle_extrinsics import fit_road_extrinsics  # noqa: E402
from metric_grounding.eval.protocols import STANDARD_EIGEN, evaluate_standard_frame  # noqa: E402
from metric_grounding.geometry.alignment import rel_from_raw  # noqa: E402
from metric_grounding.geometry.candidate import compute_frame_candidate_with_anchors  # noqa: E402
from metric_grounding.geometry.robust_fit import depth_from_fit, huber_fit  # noqa: E402
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"
LEVELS = ("fixed", "oracle_global", "oracle_date", "oracle_drive", "oracle_date_lodo")
METHODS = ("scale_legacy", "scale_huber", "affine_huber")
METRICS = ("AbsRel", "RMSE", "delta1")
DEPTH_BINS = ((8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40))
MIN_POINTS = 8


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fit_levels(h3, intr_by_date, drives):
    """{level: {drive: (H, pitch_deg) or None}} plus rows for extrinsics.csv."""
    pts = [r for r in h3 if r["lidar_camz"] not in ("", "0.0") and float(r["lidar_camz"]) > 0]

    def fit(rows):
        if not rows:
            return None
        y = np.array([float(r["y"]) for r in rows])
        z = np.array([float(r["lidar_camz"]) for r in rows])
        fy = np.array([intr_by_date[r["date"]]["fy"] for r in rows])
        cy = np.array([intr_by_date[r["date"]]["cy"] for r in rows])
        return fit_road_extrinsics(y, z, fy, cy, min_points=MIN_POINTS)

    out, table = {lv: {} for lv in LEVELS}, []

    def put(level, key, res, targets):
        table.append({"level": level, "group": key, **(res or {"status": "no_fit"})})
        for d in targets:
            out[level][d] = None if res is None else (res["H"], res["pitch_deg"])

    for d in drives:
        out["fixed"][d] = None  # filled by the caller with the protocol camera
    put("oracle_global", "all", fit(pts), drives)
    dates = sorted({d[:10] for d in drives})
    for date in dates:
        dd = [d for d in drives if d[:10] == date]
        put("oracle_date", date, fit([r for r in pts if r["date"] == date]), dd)
        for d in dd:
            put("oracle_drive", d, fit([r for r in pts if r["drive"] == d]), [d])
            others = [r for r in pts if r["date"] == date and r["drive"] != d]
            if len({r["drive"] for r in others}) >= 1:
                put("oracle_date_lodo", d, fit(others), [d])
            else:
                put("oracle_date_lodo", d, None, [d])
    return out, table


def anchor_fits(anchors):
    a = [r for r in anchors if r["ratio_valid"] == 1]
    x = np.array([1.0 / r["z_geo"] for r in a])
    y = np.array([r["raw"] for r in a])
    res = {}
    for name, affine in (("scale_huber", False), ("affine_huber", True)):
        f = huber_fit(x, y, affine=affine, min_points=MIN_POINTS)
        res[name] = f if f is not None and f.a > 0 else None
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--h2h3", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="e1_oracle_extrinsics")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    e1 = load_yaml(REPO / PROTOCOL)
    cand_dir = (REPO / args.candidates).resolve()
    ev_dir = (REPO / args.h2h3).resolve()
    ev_cfg = load_yaml(ev_dir / "config.yaml")
    if Path(ev_cfg["candidates_run"]).resolve() != cand_dir:
        raise RuntimeError("the H2/H3 run was not made from this candidate run")
    cand_cfg = load_yaml(cand_dir / "config.yaml")
    protocol = cand_cfg["protocol"]
    drives = cand_cfg["sequences"]
    split_file = Path(paths["monodepth2"]["eigen_test_files"])
    gt_npz = Path(paths["monodepth2"]["eigen_gt_depths"])
    if sha256_file(gt_npz) != e1["ground_truth"]["reference_sha256"]:
        raise RuntimeError("reference GT hash mismatch")
    entries = {(e.drive, e.frame): e for e in read_split_file(split_file)}
    subsets = {name: {e.drive for e in entries.values() if e.drive not in s["exclude_drives"]}
               for name, s in e1["split"]["subsets"].items()}
    root = Path(paths["kitti_raw_root"])
    config = {"stage": "e1_oracle_extrinsics", "candidates_run": str(cand_dir),
              "candidates_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "h2h3_run": str(ev_dir), "h2h3_manifest_sha256": sha256_file(ev_dir / "manifest.json"),
              "levels": list(LEVELS), "methods": list(METHODS),
              "fit_points": "E1-5 anchors with exact-pixel camera-Z LiDAR",
              "heldout": "road mask minus anchor pixels of the fixed and the oracle anchor set",
              "subsets": {k: sorted(v) for k, v in subsets.items()}, "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_e1_oracle_extrinsics")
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
        calib = {}
        for d in drives:
            date = d[:10]
            if date not in calib:
                calib[date] = (load_kitti_calib(root / date), rect_image_size(root / date))
        intr = {date: c[0].intrinsics() for date, c in calib.items()}
        h3 = read_csv(ev_dir / "h3_anchors.csv")
        cams, table = fit_levels(h3, intr, drives)
        fixed = (protocol["camera"]["cam_height_m"], protocol["camera"]["pitch_deg"])
        for d in drives:
            cams["fixed"][d] = fixed
        for r in table:
            log.info("%s %s %s", r["level"], r["group"],
                     {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()
                      if k in ("H", "pitch_deg", "n", "status")})
        write_csv(run_dir / "extrinsics.csv", table)

        ref_gt = np.load(gt_npz, allow_pickle=True)["data"]
        frame_rows, anchor_rows, ids = [], [], []
        for d in drives:
            for c in read_csv(cand_dir / d / "candidate_per_frame.csv"):
                frame = c["frame"]
                e = entries[(d, frame)]
                cal, size = calib[e.date]
                k = intr[e.date]
                raw = np.load(cand_dir / d / "depth_rel" / f"{frame}.npy")
                m = np.load(cand_dir / d / "masks" / f"{frame}.npz")
                road, lane = m["road"], m["lane"]
                velo = root / e.date / d / "velodyne_points" / "data" / f"{frame}.bin"
                pts = load_velodyne_bin(velo)
                gt_md2 = project_velodyne_monodepth2(pts, cal, size)
                ref = ref_gt[e.index]
                if gt_md2.tobytes() != ref.tobytes() or gt_md2.shape != ref.shape:
                    raise RuntimeError(f"GT of {d}/{frame} differs from gt_depths.npz")
                gt_camz = project_velodyne_legacy_v1(pts, cal, *raw.shape)
                ids.append(f"{d}/{frame}")
                per_level = {}
                for lv in LEVELS:
                    cam = cams[lv].get(d)
                    if cam is None:
                        per_level[lv] = None
                        continue
                    proto = copy.deepcopy(protocol)
                    proto["camera"]["cam_height_m"] = float(cam[0])
                    proto["camera"]["pitch_deg"] = float(cam[1])
                    row, anchors = compute_frame_candidate_with_anchors(
                        frame, road, lane, raw, k, proto)
                    for a in anchors:
                        v = float(gt_camz[a["y"], a["x"]])
                        anchor_rows.append({"level": lv, "drive": d, "date": e.date,
                                            "frame": frame, "y": a["y"], "z_geo": a["z_geo"],
                                            "retained": a["retained"], "lidar_camz": v,
                                            "err_camz": (a["z_geo"] - v) / v if v > 0 else ""})
                    if lv == "fixed" and str(row["s_geo"] if row["s_geo"] is not None else "")                             != c["s_geo"]:
                        raise RuntimeError(f"{d}/{frame}: fixed camera does not reproduce the "
                                           f"stored s_geo ({row['s_geo']} vs {c['s_geo']})")
                    per_level[lv] = (row, anchors)
                road_b = road > 0
                excl = np.zeros(raw.shape, dtype=bool)
                for v in per_level.values():
                    if v is not None:
                        for a in v[1]:
                            excl[a["y"], a["x"]] = True
                held = road_b & ~excl
                for lv, v in per_level.items():
                    out = {"level": lv, "drive": d, "frame": frame,
                           "H": "" if cams[lv].get(d) is None else cams[lv][d][0],
                           "pitch_deg": "" if cams[lv].get(d) is None else cams[lv][d][1],
                           "candidate_valid": 0 if v is None else v[0]["candidate_valid"]}
                    if v is None or not v[0]["candidate_valid"]:
                        out["status"] = "no_candidate"
                        frame_rows.append(out)
                        continue
                    row, anchors = v
                    fits = anchor_fits(anchors)
                    out["s_geo"] = row["s_geo"]
                    preds = {"scale_legacy": float(row["s_geo"]) * rel_from_raw(raw, 1e-6)
                             .astype(np.float64)}
                    for name, f in fits.items():
                        out[f"{name}_valid"] = int(f is not None)
                        if f is not None:
                            out[f"{name}_a"], out[f"{name}_b"] = f.a, f.b
                            preds[name] = depth_from_fit(raw, f.a, f.b)
                    if len(preds) < len(METHODS):
                        out["status"] = "fit_invalid"
                        frame_rows.append(out)
                        continue
                    out["status"] = "ok"
                    for gt_name, gt in (("monodepth2", gt_md2), ("camz", gt_camz)):
                        g = np.where(held, gt, 0).astype(gt.dtype)
                        try:
                            r = evaluate_standard_frame(g, preds, STANDARD_EIGEN)
                        except ValueError as exc:
                            out[f"{gt_name}_status"] = f"skipped: {exc}"
                            continue
                        out[f"{gt_name}_status"] = "ok"
                        out[f"{gt_name}_common_pixels"] = r["common_pixels"]
                        out[f"{gt_name}_mask_sha256"] = r["mask_sha256"]
                        for mth in METHODS:
                            out[f"{gt_name}_{mth}_failed_frac"] = r[f"{mth}_failed_frac"]
                            for kk in METRICS:
                                out[f"{gt_name}_{mth}_{kk}"] = r[f"{mth}_{kk}"]
                    frame_rows.append(out)
        write_csv(run_dir / "per_frame.csv", frame_rows)
        write_csv(run_dir / "anchors.csv", anchor_rows)
        summary = summarize(frame_rows, anchor_rows, table, subsets)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for key, s in summary["h2"].items():
            if key.startswith("all|monodepth2"):
                log.info("%s %s", key, {k: round(v, 4) if isinstance(v, float) else v
                                        for k, v in s.items()})
        for key, s in summary["h3"].items():
            if key.startswith("all|"):
                log.info("%s %s", key, {k: round(v, 4) if isinstance(v, float) else v
                                        for k, v in s.items() if not isinstance(v, (list, dict))})
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    except Exception:
        log.exception("oracle extrinsics analysis failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


def summarize(frame_rows, anchor_rows, table, subsets):
    out = {"extrinsics": table, "h2": {}, "h3": {}, "validity": {}}
    by = {}
    for r in frame_rows:
        by.setdefault((r["drive"], r["frame"]), {})[r["level"]] = r
    for sub, drives in subsets.items():
        for lv in LEVELS:
            out["validity"][f"{sub}|{lv}"] = sum(
                1 for (d, _), v in by.items() if d in drives and v[lv]["candidate_valid"])
        for gt_name in ("monodepth2", "camz"):
            for lv in LEVELS[1:]:
                pairs = [(v["fixed"], v[lv]) for (d, _), v in by.items() if d in drives
                         and v["fixed"].get(f"{gt_name}_status") == "ok"
                         and v[lv].get(f"{gt_name}_status") == "ok"]
                s = {"frames": len(pairs)}
                if pairs:
                    for mth in METHODS:
                        s[f"fixed_{mth}_AbsRel"] = float(np.mean(
                            [a[f"{gt_name}_{mth}_AbsRel"] for a, _ in pairs]))
                        s[f"{lv}_{mth}_AbsRel"] = float(np.mean(
                            [b[f"{gt_name}_{mth}_AbsRel"] for _, b in pairs]))
                        s[f"{lv}_{mth}_RMSE"] = float(np.mean(
                            [b[f"{gt_name}_{mth}_RMSE"] for _, b in pairs]))
                    for pre in ("fixed", lv):
                        sc, af = s[f"{pre}_scale_huber_AbsRel"], s[f"{pre}_affine_huber_AbsRel"]
                        idx = 0 if pre == "fixed" else 1
                        s[f"{pre}|affine_vs_scale_rel_improvement"] = (sc - af) / sc
                        s[f"{pre}|affine_wins_frac"] = float(np.mean(
                            [p[idx][f"{gt_name}_affine_huber_AbsRel"]
                             < p[idx][f"{gt_name}_scale_huber_AbsRel"] for p in pairs]))
                    f0 = s["fixed_scale_legacy_AbsRel"]
                    s[f"{lv}|scale_legacy_rel_improvement_vs_fixed"] = (
                        (f0 - s[f"{lv}_scale_legacy_AbsRel"]) / f0)
                out["h2"][f"{sub}|{gt_name}|{lv}"] = s
        for lv in LEVELS:
            rs = [r for r in anchor_rows if r["level"] == lv and r["drive"] in drives]
            e = np.array([r["err_camz"] for r in rs if r["err_camz"] != ""], dtype=float)
            s = {"anchors": len(rs), "with_lidar": int(e.size),
                 "median_signed": float(np.median(e)) if e.size else None,
                 "median_abs": float(np.median(np.abs(e))) if e.size else None,
                 "mean_abs": float(np.mean(np.abs(e))) if e.size else None}
            s["by_date"] = {}
            for date in sorted({r["date"] for r in rs}):
                ed = np.array([r["err_camz"] for r in rs if r["date"] == date
                               and r["err_camz"] != ""], dtype=float)
                s["by_date"][date] = {"with_lidar": int(ed.size),
                                      "median_signed": float(np.median(ed)) if ed.size else None,
                                      "median_abs": float(np.median(np.abs(ed))) if ed.size else None}
            s["by_depth"] = []
            for a, b in DEPTH_BINS:
                eb = np.array([r["err_camz"] for r in rs if a <= r["z_geo"] < b
                               and r["err_camz"] != ""], dtype=float)
                s["by_depth"].append({"bin": f"{a}-{b}", "with_lidar": int(eb.size),
                                      "median_signed": float(np.median(eb)) if eb.size else None,
                                      "median_abs": float(np.median(np.abs(eb))) if eb.size else None})
            out["h3"][f"{sub}|{lv}"] = s
    return out


if __name__ == "__main__":
    raise SystemExit(main())
