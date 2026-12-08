"""Diagnostic: why O2 (3-D plane) and E1-6b ``oracle_date`` (zero-roll 1/Z line) differ.

Analysis only (reads LiDAR). Not pre-declared; its numbers are descriptive.

Part A (real data, per date, Eigen-697 frames of the E1-6b run):
  1. E1-6b estimator (eval/oracle_extrinsics.fit_road_extrinsics) on the E1 anchors
     (reproduces the stored oracle_date fit);
  2. 3-D orthogonal plane (PCA, 10 trimming rounds at 0.08 m) on the same anchors,
     back-projected with their camera-Z LiDAR depth;
  3. E1-6b estimator on the pooled O2 inlier points of the same frames (8000-point
     subsample, seed 0, because the Siegel initialisation is O(N^2)), all and Z <= 12 m;
  4. 3-D PCA plane on the same pooled O2 inliers, all and Z <= 12 m.
Part B (synthetic): E1-6b estimator on exact plane points (pitch 1 deg, H 1.65 m,
  |X| <= 4 m) with roll 0 / 1 deg, normal noise 0 / 2 cm, Z in 8-40 / 8-12 m.

Usage:
    python scripts/diag_o2_vs_e1_extrinsics.py --e1-run outputs/<e1_oracle_extrinsics>
Output: outputs/<YYYYMMDD-HHMMSS>_diag_o2_vs_e1/ (manifest.json, config.yaml, result.json)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin, png_size  # noqa: E402
from metric_grounding.eval.oracle_extrinsics import fit_road_extrinsics  # noqa: E402
from metric_grounding.eval.oracle_plane import (fit_road_plane, frame_seed,  # noqa: E402
                                                select_roi, velodyne_to_cam2)
from metric_grounding.geometry.plane import (normal_from_pitch_roll,  # noqa: E402
                                             pitch_roll_from_normal)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

sys.path.insert(0, str(REPO / "scripts"))
from run_oracle_plane import plane_config  # noqa: E402


def pca_plane(P, trim=0.08, rounds=10):
    def fit(Q):
        c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
        n = n if n[1] > 0 else -n
        return n, float(n @ c)
    n, h = fit(P)
    for _ in range(rounds):
        n, h = fit(P[np.abs(P @ n - h) < trim])
    p, r = pitch_roll_from_normal(n)
    return {"pitch_deg": math.degrees(p), "roll_deg": math.degrees(r), "H": h}


def e1_fit(P, fy, cy, max_points=8000):
    P = P[np.random.default_rng(0).permutation(len(P))[:max_points]]
    v = fy * P[:, 1] / P[:, 2] + cy
    r = fit_road_extrinsics(v, P[:, 2], fy, cy)
    return None if r is None else {"pitch_deg": r["pitch_deg"], "H": r["H"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-run", required=True)
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    args = ap.parse_args()
    paths = load_yaml(REPO / args.paths)
    cfg = plane_config(load_yaml(REPO / args.protocol)["oracle_plane"])
    e1_dir = (REPO / args.e1_run).resolve()
    h2h3 = Path(load_yaml(e1_dir / "config.yaml")["h2h3_run"])
    root = Path(paths["kitti_raw_root"])
    config = {"stage": "diag_o2_vs_e1", "e1_run": str(e1_dir),
              "e1_manifest_sha256": sha256_file(e1_dir / "manifest.json"),
              "h3_anchors": str(h2h3 / "h3_anchors.csv"),
              "h3_anchors_sha256": sha256_file(h2h3 / "h3_anchors.csv"),
              "protocol_sha256": sha256_file(REPO / args.protocol), "plane_fit": cfg.__dict__}
    run_dir = make_run_dir(REPO / paths["outputs_root"], "diag_o2_vs_e1")
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name="diag_o2_vs_e1", argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=0)
    status = "failed"
    try:
        with open(h2h3 / "h3_anchors.csv", newline="", encoding="utf-8") as f:
            anch = [r for r in csv.DictReader(f)
                    if r["lidar_camz"] not in ("", "0.0") and float(r["lidar_camz"]) > 0]
        res = {"real": {}, "synthetic": []}
        for date in sorted({r["date"] for r in anch}):
            cal = load_kitti_calib(root / date)
            k = cal.intrinsics()
            rs = [r for r in anch if r["date"] == date]
            x = np.array([float(r["x"]) for r in rs])
            y = np.array([float(r["y"]) for r in rs])
            z = np.array([float(r["lidar_camz"]) for r in rs])
            a = fit_road_extrinsics(y, z, k["fy"], k["cy"])
            P = np.column_stack([(x - k["cx"]) / k["fx"] * z, (y - k["cy"]) / k["fy"] * z, z])
            pts = []
            for d, fr in sorted({(r["drive"], r["frame"]) for r in rs}):
                X = velodyne_to_cam2(load_velodyne_bin(
                    root / date / d / "velodyne_points" / "data" / f"{fr}.bin"), cal)
                X = X[select_roi(X, cal, png_size(root / date / d / "image_02" / "data"
                                                  / f"{fr}.png"), cfg)]
                o = fit_road_plane(X, cfg, frame_seed(cfg.seed, f"{d}/{fr}"))
                if o["status"] == "ok":
                    n = np.array([o["nx"], o["ny"], o["nz"]])
                    pts.append(X[np.abs(X @ n - o["H"]) < cfg.refine_threshold])
            Q = np.vstack(pts)
            near = Q[Q[:, 2] <= 12.0]
            res["real"][date] = {
                "anchors": len(rs), "anchor_z_median": float(np.median(z)),
                "anchor_xbar_mean": float(np.mean((x - k["cx"]) / k["fx"])),
                "e1_line_on_anchors": {"pitch_deg": a["pitch_deg"], "H": a["H"]},
                "pca3d_on_anchors": pca_plane(P),
                "e1_line_on_o2_inliers": e1_fit(Q, k["fy"], k["cy"]),
                "e1_line_on_o2_inliers_z12": e1_fit(near, k["fy"], k["cy"]),
                "pca3d_on_o2_inliers": pca_plane(Q),
                "pca3d_on_o2_inliers_z12": pca_plane(near),
                "o2_inlier_points": int(len(Q))}
            print(date, json.dumps(res["real"][date]))
        rng = np.random.default_rng(0)
        for roll in (0.0, 1.0):
            for noise in (0.0, 0.02):
                for zr in ((8.0, 40.0), (8.0, 12.0)):
                    n = normal_from_pitch_roll(math.radians(1.0), math.radians(roll))
                    X = rng.uniform(-4, 4, 8000)
                    Z = rng.uniform(*zr, 8000)
                    Y = (1.65 - n[0] * X - n[2] * Z) / n[1]
                    P = np.column_stack([X, Y, Z]) + noise * rng.standard_normal((8000, 1)) * n
                    r = e1_fit(P, 721.5377, 172.854)
                    res["synthetic"].append({"roll_deg": roll, "noise_m": noise, "z_range": zr,
                                             "truth": {"pitch_deg": 1.0, "H": 1.65}, **r})
                    print(res["synthetic"][-1])
        (run_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        status = "completed"
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        print(run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
