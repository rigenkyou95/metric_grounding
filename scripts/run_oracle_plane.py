"""O2 ``oracle_frame_plane``: per-frame LiDAR road plane (pitch, roll, H). Oracle stage.

Reads Velodyne scans (evaluation-side code, eval/oracle_plane.py); never part of a method.
Constants come from ``oracle_plane`` of the sequence protocol and are fixed before the run.

Primary variant ``o2`` is mask-free and runs on every frame with a scan. Optional secondary
variant ``o2_roadmask`` (``--masks-run``) keeps only points whose pixel lies in the
TwinLiteNet++ road mask of a candidate run (E1-5 for the Eigen-697 frames); the mask files are
hashed into ``input_sha256.json`` and the candidate manifest hash is recorded.

Validation (protocol ``oracle_plane.validation``): per date, the median of O2 pitch and H
over the date's Eigen-697 frames against the E1-6b ``oracle_date`` fit; pass if within the
declared tolerance. Per-drive medians against ``oracle_drive`` are reported descriptively.

Usage:
    python scripts/run_oracle_plane.py [--splits test] [--drives ...] [--masks-run outputs/<run>]

Output: outputs/<YYYYMMDD-HHMMSS>_oracle_plane/
    manifest.json, config.yaml, run.log, per_frame.csv, [per_frame_roadmask.csv,
    input_sha256.json], validation.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin, png_size  # noqa: E402
from metric_grounding.data.sequences import (check_disjoint_splits, drive_dir,  # noqa: E402
                                             list_drive_frames, protocol_drives)
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.eval.oracle_plane import PlaneFitConfig, oracle_frame_plane  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
E1_PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"


def plane_config(op: dict) -> PlaneFitConfig:
    if op["roi"].get("road_mask", "none") != "none":
        raise ValueError("primary O2 must be mask-free")
    return PlaneFitConfig(
        z_min=float(op["roi"]["z_min_m"]), z_max=float(op["roi"]["z_max_m"]),
        x_half_width=float(op["roi"]["x_half_width_m"]),
        ransac_iterations=int(op["ransac"]["iterations"]),
        ransac_threshold=float(op["ransac"]["threshold_m"]), seed=int(op["ransac"]["seed"]),
        refine_threshold=float(op["refine"]["threshold_m"]),
        refine_iterations=int(op["refine"]["iterations"]),
        max_tilt_deg=float(op["admissible"]["max_tilt_deg"]),
        h_min=float(op["admissible"]["h_min_m"]), h_max=float(op["admissible"]["h_max_m"]),
        min_inliers=int(op["min_inliers"]))


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def med(rows, key):
    v = [float(r[key]) for r in rows if r.get("status") == "ok"]
    return float(np.median(v)) if v else None


def validate(rows, e1_rows, tol):
    ref = {(r["level"], r["group"]): r for r in e1_rows}
    eig = [r for r in rows if r["eigen697"] == 1]
    # None = not applicable (no Eigen-697 frame among the processed drives, e.g. dev drives)
    out = {"tolerance": tol, "by_date": {}, "by_drive": {},
           "all_dates_pass": True if eig else None}
    for date in sorted({r["date"] for r in eig}):
        rs = [r for r in eig if r["date"] == date]
        e = ref.get(("oracle_date", date))
        p, h = med(rs, "pitch_deg"), med(rs, "H")
        s = {"frames": len(rs), "frames_ok": sum(r["status"] == "ok" for r in rs),
             "o2_median_pitch_deg": p, "o2_median_H": h,
             "o2_median_roll_deg": med(rs, "roll_deg")}
        if e and e["H"] and p is not None:
            s.update(e1_pitch_deg=float(e["pitch_deg"]), e1_H=float(e["H"]),
                     diff_pitch_deg=p - float(e["pitch_deg"]), diff_H=h - float(e["H"]))
            s["pass"] = bool(abs(s["diff_pitch_deg"]) <= tol["pitch_deg"]
                             and abs(s["diff_H"]) <= tol["H_m"])
        else:
            s["pass"] = False
        out["all_dates_pass"] &= s["pass"]
        out["by_date"][date] = s
    for drive in sorted({r["drive"] for r in eig}):
        rs = [r for r in eig if r["drive"] == drive]
        e = ref.get(("oracle_drive", drive))
        s = {"frames": len(rs), "o2_median_pitch_deg": med(rs, "pitch_deg"),
             "o2_median_H": med(rs, "H")}
        if e and e["H"] and s["o2_median_H"] is not None:
            s.update(diff_pitch_deg=s["o2_median_pitch_deg"] - float(e["pitch_deg"]),
                     diff_H=s["o2_median_H"] - float(e["H"]))
        out["by_drive"][drive] = s
    return out


def describe(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    out = {"frames": len(rows), "frames_ok": len(ok),
           "status_counts": {s: sum(r["status"] == s for r in rows)
                             for s in sorted({r["status"] for r in rows})}}
    if ok:
        for k in ("pitch_deg", "roll_deg", "H", "rms_m", "n_inliers", "std_pitch_deg",
                  "std_roll_deg", "std_H_m", "inlier_frac"):
            v = np.array([float(r[k]) for r in ok])
            out[k] = {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
                      "p95": float(np.percentile(v, 95))}
        out["by_date"] = {}
        for date in sorted({r["date"] for r in ok}):
            v = [r for r in ok if r["date"] == date]
            out["by_date"][date] = {"frames_ok": len(v), "median_pitch_deg": med(v, "pitch_deg"),
                                    "median_roll_deg": med(v, "roll_deg"),
                                    "median_H": med(v, "H")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--drives", nargs="*", default=None)
    ap.add_argument("--masks-run", default=None, help="candidate run with masks/<frame>.npz")
    ap.add_argument("--name", default="oracle_plane")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    e1 = load_yaml(REPO / E1_PROTOCOL)
    check_disjoint_splits(protocol)
    op = protocol["oracle_plane"]
    cfg = plane_config(op)
    root = Path(paths["kitti_raw_root"])
    drives = [d for s in args.splits for d in protocol_drives(protocol, s)]
    if args.drives:
        unknown = set(args.drives) - set(drives)
        if unknown:
            raise ValueError(f"drives not in the selected splits: {sorted(unknown)}")
        drives = [d for d in drives if d in set(args.drives)]
    split_file = Path(paths["monodepth2"]["eigen_test_files"])
    if sha256_file(split_file) != e1["split"]["file_sha256"]:
        raise RuntimeError("Eigen split file hash mismatch")
    eigen = {(e.drive, e.frame) for e in read_split_file(split_file)}
    ref_dir = REPO / op["validation"]["reference_run"]
    masks_dir = Path(args.masks_run).resolve() if args.masks_run else None

    config = {"stage": "oracle_plane", "variant": "oracle_frame_plane (O2)",
              "protocol": args.protocol, "protocol_sha256": sha256_file(REPO / args.protocol),
              "plane_fit": cfg.__dict__, "splits": args.splits, "drives": drives,
              "validation_reference_run": str(ref_dir),
              "validation_reference_manifest_sha256": sha256_file(ref_dir / "manifest.json"),
              "validation_reference_extrinsics_sha256": sha256_file(ref_dir / "extrinsics.csv"),
              "masks_run": str(masks_dir) if masks_dir else None,
              "masks_run_manifest_sha256":
                  sha256_file(masks_dir / "manifest.json") if masks_dir else None,
              "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_oracle_plane")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=cfg.seed)
    status = "failed"
    try:
        rows, mask_rows, ids, mask_hashes = [], [], [], {}
        for drive in drives:
            t0 = time.time()
            date = drive[:10]
            calib = load_kitti_calib(root / date)
            df = list_drive_frames(root, drive, with_velodyne=True)
            d = drive_dir(root, drive)
            for frame in df.velodyne_frames():
                fid = f"{drive}/{frame}"
                pts = load_velodyne_bin(d / "velodyne_points" / "data" / f"{frame}.bin")
                shape = png_size(d / "image_02" / "data" / f"{frame}.png")
                base = {"drive": drive, "date": date, "frame": frame,
                        "eigen697": int((drive, frame) in eigen)}
                rows.append({**base, **oracle_frame_plane(pts, calib, shape, cfg, fid)})
                ids.append(fid)
                if masks_dir is not None:
                    mp = masks_dir / drive / "masks" / f"{frame}.npz"
                    if mp.is_file():
                        mask_hashes[str(mp)] = sha256_file(mp)
                        road = np.load(mp)["road"]
                        mask_rows.append({**base, **oracle_frame_plane(
                            pts, calib, shape, cfg, fid, road_mask=road)})
            n_ok = sum(1 for r in rows if r["drive"] == drive and r["status"] == "ok")
            log.info("%s: %d frames, %d ok (%.0f s)", drive,
                     sum(1 for r in rows if r["drive"] == drive), n_ok, time.time() - t0)
        write_csv(run_dir / "per_frame.csv", rows)
        e1_rows = read_csv(ref_dir / "extrinsics.csv")
        result = {"o2": {"describe": describe(rows),
                         "validation": validate(rows, e1_rows, op["validation"]["tolerance"])}}
        if masks_dir is not None:
            write_csv(run_dir / "per_frame_roadmask.csv", mask_rows)
            (run_dir / "input_sha256.json").write_text(json.dumps(mask_hashes, indent=1),
                                                       encoding="utf-8")
            result["o2_roadmask"] = {"describe": describe(mask_rows),
                                     "validation": validate(mask_rows, e1_rows,
                                                            op["validation"]["tolerance"])}
            # paired difference primary vs road-mask variant on the same frames
            by = {(r["drive"], r["frame"]): r for r in rows}
            dp, dh = [], []
            for r in mask_rows:
                p = by[(r["drive"], r["frame"])]
                if r["status"] == "ok" and p["status"] == "ok":
                    dp.append(p["pitch_deg"] - r["pitch_deg"])
                    dh.append(p["H"] - r["H"])
            result["o2_minus_roadmask"] = {
                "frames": len(dp),
                "median_pitch_deg": float(np.median(dp)) if dp else None,
                "median_abs_pitch_deg": float(np.median(np.abs(dp))) if dp else None,
                "median_H": float(np.median(dh)) if dh else None,
                "median_abs_H": float(np.median(np.abs(dh))) if dh else None}
        (run_dir / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        for date, s in result["o2"]["validation"]["by_date"].items():
            log.info("validation %s %s", date, {k: round(v, 4) if isinstance(v, float) else v
                                                for k, v in s.items()})
        log.info("all dates pass: %s", result["o2"]["validation"]["all_dates_pass"])
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    except Exception:
        log.exception("oracle plane failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
