"""E3D-1b evaluation-side check: is the calibrated camera height H the height above the road?

The method side uses H = z of the calibrated CAMERA_01 extrinsic (vehicle origin assumed on the
ground; plan Section 4, marked unchecked). Here, on development frames only, the LiDAR road plane is
fitted in the camera frame (calibration only, no ego poses): LiDAR points (vehicle frame = LiDAR
frame, identity extrinsic) are mapped with the inverse camera extrinsic, pre-selected to
4 <= Z <= 30 m, |X| <= 4 m, Y >= 0.8 m (below the camera), and fitted with the same LMedS plane as
F1. Its distance c is the LiDAR camera height; the normal gives pitch / roll. Descriptive check, an
``oracle_*`` analysis; nothing here feeds a method.

Usage (mg-repro):
    python scripts/run_e3_ddad_height_check.py --frames <run> [--every 10]

Output: outputs/<YYYYMMDD-HHMMSS>_oracle_ddad_height_check/ manifest.json, config.yaml, run.log,
    per_frame.csv, summary.json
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

from metric_grounding.data.ddad import CAMERA, load_calibration, load_lidar, scene_frames  # noqa: E402
from metric_grounding.geometry.plane import pitch_roll_from_normal  # noqa: E402
from metric_grounding.geometry.plane_estimates import frame_seed, lmeds_plane  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

BOX = {"z": (4.0, 30.0), "abs_x": 4.0, "y_min": 0.8}
SAMPLES, SEED = 1000, 0


def ground_candidates(points_vehicle: np.ndarray, T_vehicle_cam: np.ndarray) -> np.ndarray:
    T = np.linalg.inv(T_vehicle_cam)
    X = points_vehicle @ T[:3, :3].T + T[:3, 3]
    sel = ((X[:, 2] >= BOX["z"][0]) & (X[:, 2] <= BOX["z"][1]) & (np.abs(X[:, 0]) <= BOX["abs_x"])
           & (X[:, 1] >= BOX["y_min"]))
    return X[sel]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    root = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val"
    fdir = Path(a.frames).resolve()
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == "development"]
    frames = [r for r in frames if int(r["time_rank"]) % a.every == 0]
    name = "oracle_ddad_height_check"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    cfg = {"stage": "oracle_ddad_height_check", "frames_run": str(fdir),
           "frames_csv_sha256": sha256_file(fdir / "frames.csv"), "every": a.every, "box": BOX,
           "lmeds_samples": SAMPLES, "seed": SEED, "role": "development"}
    dump_yaml(cfg, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
    rows, cache = [], {}
    for r in frames:
        sc = r["scene"]
        if sc not in cache:
            cache[sc] = {fr.sample_idx: fr for fr in scene_frames(root / sc)}
        fr = cache[sc][int(r["sample_idx"])]
        cal = load_calibration(root / sc / "calibration" / f"{fr.calibration_key}.json")
        X = ground_candidates(load_lidar(root / sc / fr.lidar), cal.extrinsics[CAMERA])
        row = {"scene": sc, "sample_idx": r["sample_idx"], "n_points": len(X), "h_cal": float(r["cam_height_m"]),
               "pitch_cal_deg": float(r["cam_pitch_deg"]), "roll_cal_deg": float(r["cam_roll_deg"])}
        if len(X) >= 200:
            res = lmeds_plane(X, frame_seed(SEED, f"{sc}/{r['sample_idx']}"), SAMPLES)
            if res["valid"]:
                phi, psi = pitch_roll_from_normal(res["n"])
                row.update({"h_lidar": float(res["c"]), "pitch_lidar_deg": math.degrees(phi),
                            "roll_lidar_deg": math.degrees(psi), "sigma": float(res["sigma"]),
                            "log_h_ratio": math.log(float(res["c"]) / float(r["cam_height_m"]))})
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    lr = np.array([r["log_h_ratio"] for r in rows if "log_h_ratio" in r])
    per_scene = {}
    for r in rows:
        if "log_h_ratio" in r:
            per_scene.setdefault(r["scene"], []).append(r["log_h_ratio"])
    summ = {"frames": len(rows), "fitted": int(lr.size), "h_cal_values": sorted({r["h_cal"] for r in rows}),
            "log_h_ratio": {"median": float(np.median(lr)), "p10": float(np.percentile(lr, 10)),
                            "p90": float(np.percentile(lr, 90)), "mad": float(np.median(np.abs(lr - np.median(lr))))},
            "scene_median_log_h_ratio": {"min": float(min(np.median(v) for v in per_scene.values())),
                                         "max": float(max(np.median(v) for v in per_scene.values()))},
            "pitch_lidar_minus_cal_deg_median": float(np.median(
                [r["pitch_lidar_deg"] - r["pitch_cal_deg"] for r in rows if "pitch_lidar_deg" in r]))}
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    manifest["extra"] = {"summary": summ}
    write_manifest(run_dir, finalize_manifest(manifest))
    logging.info("all done %s %s", run_dir, summ)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
