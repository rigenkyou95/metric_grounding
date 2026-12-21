"""alpha'-0 stage 0: frame lists and calibration tables of the new rigs (AV2 train sample, vKITTI2).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Sections 5.2-5.3 and smoke checks 6.3 (b), (d). Preparation stage, no model:
- AV2: one frame per LiDAR sweep, paired with the nearest ``ring_front_center`` image; pairs with
  |t_C - t_L| > max_dt_ms are dropped and listed (``dropped_av2.csv``). Only file names are read for the pairing.
  Calibration: undistortion coefficients, H_cal = camera height above the ground plane z_ego = ground_z_ego_m
  (gamma-0a), fallback plane from the extrinsic.
- vKITTI2: Camera_0 frames of the configured scenes / variants; intrinsics; fallback plane normal = world down axis
  from the per-frame extrinsic; H_cal per scene-variant from the object boxes (``pose.txt``, calibration step).
The method stages read these tables as calibration (like DDAD's calibration file); no depth or LiDAR is read here.

Usage (mg-ff3d):
    python scripts/run_alpha0_frames.py [--smoke]

Output: outputs/<YYYYMMDD-HHMMSS>_alpha0_frames[_smoke]/ manifest.json, config.yaml, run.log, input_sha256.json,
    frames_av2.csv, dropped_av2.csv, frames_vkitti2.csv, calib_check.csv, summary.json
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

from metric_grounding.alpha0.common import json_safe, setup_log, write_csv  # noqa: E402
from metric_grounding.data import av2_sensor as av  # noqa: E402
from metric_grounding.data import vkitti2 as vk  # noqa: E402
from metric_grounding.geometry.av2_sync import match_nearest  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"


def av2_rows(C, paths, logs, inputs, log):
    A = C["rigs"]["av2"]
    data, meta = Path(paths[A["data_root_key"]]), Path(paths[A["meta_root_key"]])
    max_dt = int(round(float(A["max_dt_ms"]) * 1e6))
    rows, dropped, calib_rows = [], [], []
    for lg in logs:
        cal = av.load_camera_calib(meta, lg, A["camera"])
        for f in ("intrinsics.feather", "egovehicle_SE3_sensor.feather"):
            p = meta / lg / "calibration" / f
            inputs[str(p)] = sha256_file(p)
        tc = av.timestamps(av.camera_dir(data, lg, A["camera"]), ".jpg")
        tl = av.timestamps(av.lidar_dir(data, lg), ".feather")
        if len(tc) == 0 or len(tl) == 0:
            raise SystemExit(f"{lg}: no camera or lidar files (download incomplete?)")
        idx, dt, ok = match_nearest(tl, tc, max_dt)
        n, c = av.ground_plane_camera(cal["T_ego_cam"], float(A["ground_z_ego_m"]))
        h_cal = float(cal["T_ego_cam"][2, 3] - float(A["ground_z_ego_m"]))
        calib_rows.append({"rig": "av2", "group": lg, "h_cal_m": h_cal, "plane_c_m": c, "k1": cal["k1"],
                           "k2": cal["k2"], "k3": cal["k3"], "n_sweeps": len(tl), "n_images": len(tc),
                           "n_dropped": int((~ok).sum())})
        base = {"rig": "av2", "group": lg, "split": "train", **{k: cal[k] for k in
                ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "width", "height")},
                "h_cal": h_cal, "fb_nx": n[0], "fb_ny": n[1], "fb_nz": n[2], "fb_c": c}
        for r, (i, d, o) in enumerate(zip(idx, dt, ok)):
            row = dict(base, frame=str(int(tc[i])), lidar_ts=str(int(tl[r])), dt_ns=int(d), index=r,
                       image=f"{lg}/sensors/cameras/{A['camera']}/{int(tc[i])}.jpg")
            (rows if o else dropped).append(row)
        log.info("av2 %s: %d sweeps, %d dropped, H_cal %.3f", lg, len(tl), int((~ok).sum()), h_cal)
    return rows, dropped, calib_rows


def vkitti_rows(C, paths, groups, inputs, log):
    V = C["rigs"]["vkitti2"]
    root = Path(paths[V["root_key"]])
    cam = int(V["camera"])
    rows, calib_rows = [], []
    for sc, var in groups:
        for f in ("intrinsic.txt", "extrinsic.txt", "pose.txt"):
            p = root / "textgt" / sc / var / f
            inputs[str(p)] = sha256_file(p)
        K = vk.intrinsics(root, sc, var, cam)
        E = vk.extrinsics(root, sc, var, cam)
        ho = vk.height_from_objects(root, sc, var, cam)
        g = f"{sc}_{var}"
        calib_rows.append({"rig": "vkitti2", "group": g, "h_cal_m": ho["h_objects_m"], "h_objects_n": ho["n"],
                           "h_objects_iqr_m": ho["iqr_m"]})
        for i, fr in enumerate(vk.frame_ids(root, sc, var, cam)):
            n = vk.world_down_in_camera(E[fr])
            rows.append({"rig": "vkitti2", "group": g, "split": "train", "frame": f"{fr:05d}", "index": i,
                         "scene": sc, "variant": var, **K[fr], "width": 1242, "height": 375,
                         "h_cal": ho["h_objects_m"], "fb_nx": n[0], "fb_ny": n[1], "fb_nz": n[2],
                         "fb_c": ho["h_objects_m"],
                         "image": str(vk.rgb_path(Path("."), sc, var, fr, cam).as_posix())})
        log.info("vkitti2 %s: %d frames, H_cal %.3f (n=%d, IQR %.3f)", g, len(E), ho["h_objects_m"], ho["n"],
                 ho["iqr_m"])
    return rows, calib_rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--av2-logs", nargs="*", default=None, help="smoke: explicit log ids")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    A, V = C["rigs"]["av2"], C["rigs"]["vkitti2"]
    inputs = {}
    sample = Path(paths[A["sample_csv_key"]])
    inputs[str(sample)] = sha256_file(sample)
    logs = av.sampled_logs(sample)
    groups = [(s, v) for s in V["scenes"] for v in V["variants"]]
    if a.smoke:
        logs = [av.check_log(x, logs) for x in a.av2_logs] if a.av2_logs else logs[: int(C["smoke"]["av2_logs"])]
        groups = groups[: int(C["smoke"]["vkitti2_scene_variants"])]
    name = "alpha0_frames" + ("_smoke" if a.smoke else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    log = setup_log(run_dir, name)
    cfg = {"stage": "alpha0_frames", "smoke": a.smoke, "config_file": CONFIG,
           "config_sha256": sha256_file(REPO / CONFIG), "av2_logs": logs,
           "vkitti2_groups": [f"{s}_{v}" for s, v in groups], "rigs": {"av2": A, "vkitti2": V}}
    dump_yaml(cfg, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO)
    status, t0 = "failed", time.perf_counter()
    try:
        ra, dropped, ca = av2_rows(C, paths, logs, inputs, log)
        rv, cv = vkitti_rows(C, paths, groups, inputs, log)
        write_csv(run_dir / "frames_av2.csv", ra)
        write_csv(run_dir / "dropped_av2.csv", dropped, list(ra[0]) if ra else None)
        write_csv(run_dir / "frames_vkitti2.csv", rv)
        write_csv(run_dir / "calib_check.csv", ca + cv, sorted({k for r in ca + cv for k in r}))
        dt = np.abs(np.array([r["dt_ns"] for r in ra + dropped], dtype=np.float64)) / 1e6
        summ = {"av2": {"logs": len(logs), "sweeps": len(ra) + len(dropped), "kept": len(ra), "dropped": len(dropped),
                        "abs_dt_ms": {q: float(np.percentile(dt, q)) for q in (0, 50, 90, 99, 100)} if dt.size else {},
                        "h_cal_m": [float(np.min([r["h_cal_m"] for r in ca])), float(np.max([r["h_cal_m"] for r in ca]))]},
                "vkitti2": {"groups": len(groups), "frames": len(rv),
                            "h_cal_m": {r["group"]: r["h_cal_m"] for r in cv}}}
        (run_dir / "summary.json").write_text(json.dumps(json_safe(summ), indent=1), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ra) + len(rv),
                                  "sha256": sha256_lines([f"{r['rig']}/{r['group']}/{r['frame']}" for r in ra + rv])}
        manifest["extra"] = {"summary": json_safe(summ)}
        status = "completed"
        log.info("summary %s", json.dumps(json_safe(summ)))
    finally:
        manifest.setdefault("extra", {})["wall_seconds"] = round(time.perf_counter() - t0, 1)
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s; %s", name, status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
