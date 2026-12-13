"""E3-DDAD evaluation side: LiDAR ground-truth depth for the frame list, and the E3D-1 check.

Projects each frame's LiDAR scan into CAMERA_01 with the DGP-compatible projection
(``data/ddad.py``), stores it sparsely (``<scene>/<sample_idx>.npz``: idx, depth, shape), and, for
frames with an official ``gt_val`` index, compares with ``gt_val.zip`` (rule D-A21.7).
Evaluation entry point: reads LiDAR and datum poses; never imported by method-side code.

Usage:
    python scripts/run_ddad_gt.py --frames outputs/<run>_ddad_frames [--name ddad_gt]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/ manifest.json, config.yaml, run.log, input_sha256.json,
    <scene>/<sample_idx>.npz, e3d1_per_frame.csv, e3d1_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.ddad import CAMERA, load_calibration, load_lidar, project_lidar_dgp, scene_frames  # noqa: E402
from metric_grounding.eval.ddad_gt import compare_with_official, e3d1_pass, to_sparse  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--name", default="ddad_gt")
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    e = paths["e3_ddad"]
    root = Path(e["ddad_root"])
    fdir = Path(a.frames).resolve()
    fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
    if fman["status"] != "completed" or fman["extra"]["frames_csv_sha256"] != sha256_file(fdir / "frames.csv"):
        raise SystemExit("frame list run incomplete or changed")
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    log = logging.getLogger("ddad_gt")
    cfg = {"stage": "ddad_gt", "projection": "DGP generate_depth_map replica (data/ddad.py)",
           "e3d1_rule": {"validity_agree_frac_min": 0.999, "max_abs_diff_m": 0.01},
           "frames_run": str(fdir), "gt_val_zip": e["gt_val_zip"]}
    dump_yaml(cfg, run_dir / "config.yaml")
    (run_dir / "input_sha256.json").write_text(json.dumps(
        {"frames_run/manifest.json": sha256_file(fdir / "manifest.json"),
         "frames_run/frames.csv": sha256_file(fdir / "frames.csv"),
         "gt_val.zip": sha256_file(e["gt_val_zip"])}, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in rows])

    zf = zipfile.ZipFile(e["gt_val_zip"])
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene"], []).append(r)
    out_rows, n_done = [], 0
    for sc, srows in by_scene.items():
        frames = {fr.sample_idx: fr for fr in scene_frames(root / "ddad_train_val" / sc)}
        calib = {}
        (run_dir / sc).mkdir()
        for r in srows:
            fr = frames[int(r["sample_idx"])]
            if fr.calibration_key not in calib:
                calib[fr.calibration_key] = load_calibration(
                    root / "ddad_train_val" / sc / "calibration" / f"{fr.calibration_key}.json")
            depth = project_lidar_dgp(load_lidar(root / "ddad_train_val" / sc / fr.lidar), fr.T_world_lidar,
                                      fr.T_world_cam, calib[fr.calibration_key].intrinsics[CAMERA],
                                      fr.height, fr.width)
            np.savez_compressed(run_dir / sc / f"{fr.sample_idx:04d}.npz", **to_sparse(depth))
            n_done += 1
            if r["gt_val_index"] != "":
                k = int(r["gt_val_index"])
                png = cv2.imdecode(np.frombuffer(zf.read(f"val_{k:010d}_gt.png"), np.uint8), cv2.IMREAD_UNCHANGED)
                st = compare_with_official(depth, png)
                out_rows.append({"scene": sc, "sample_idx": fr.sample_idx, "gt_val_index": k, **st,
                                 "pass": e3d1_pass(st)})
        log.info("%s: %d frames", sc, len(srows))

    if out_rows:
        with open(run_dir / "e3d1_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
    summ = {"frames_compared": len(out_rows), "frames_pass": sum(r["pass"] for r in out_rows),
            "all_pass": bool(out_rows) and all(r["pass"] for r in out_rows)}
    for k in ("validity_agree_frac", "jaccard", "official_covered_frac", "max_abs_diff_m", "p99_abs_diff_m"):
        v = np.array([r[k] for r in out_rows], dtype=float)
        if v.size:
            summ[k] = {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
    (run_dir / "e3d1_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    manifest["extra"] = {"frames_projected": n_done, "e3d1": summ}
    write_manifest(run_dir, finalize_manifest(manifest))
    log.info("E3D-1: %s; all done %s", summ, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
