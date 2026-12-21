"""alpha'-0 evaluation-side labels: d* (1.0 m and 1.5 m), obstacle flag and main-corridor occupancy profile (CPU).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Sections 1.1, 2.3, 5.3; CLAUDE.md Section 6 (D-A34.1: training labels from
the training rigs only; this stage writes labels for every rig, and the training / evaluation entry points decide
which rig's labels they may read). Reference points:
- KITTI: Velodyne in the image_02 frame; DDAD: LiDAR with the scene-JSON datum poses (as D-A33);
- AV2: LiDAR sweep at t_L moved to the camera at the paired t_C (``geometry/av2_sync.py``, pose interpolation);
- vKITTI2: dense depth (FM-style support).
Road plane: LMedS on the reference points near the calibration plane (``eval/x0_eval.lidar_road_plane``), the
calibration plane as fallback. Common ROI as the method (crop of each rig, ``geometry/alpha_roi.roi_mask``).

Usage (mg-ff3d):
    python scripts/run_alpha0_labels.py --rig kitti|ddad [--smoke] [--workers 6]
    python scripts/run_alpha0_labels.py --rig av2|vkitti2 --frames-run outputs/<run> [--smoke]

Output: outputs/<YYYYMMDD-HHMMSS>_alpha0_labels_<rig>[_smoke]/ labels_per_frame.csv, profiles/<group>.npz
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0 import features as ft  # noqa: E402
from metric_grounding.alpha0 import rigs  # noqa: E402
from metric_grounding.alpha0.common import consume, fnum, read_csv, setup_log, write_csv  # noqa: E402
from metric_grounding.eval import alpha0_labels as al  # noqa: E402
from metric_grounding.eval import alpha_pre as ap_  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.geometry import alpha_roi as ar  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"
NAN = float("nan")


def reference_points(fr, job, hashes):
    """Camera-frame reference points (N, 3), or ('dense', depth) for vKITTI2, or None (no scan)."""
    rig, g = fr["rig"], fr["group"]
    if rig == "kitti":
        from metric_grounding.data.kitti_calib import load_kitti_calib
        from metric_grounding.data.kitti_raw import load_velodyne_bin
        vp = Path(job["kitti_root"]) / g[:10] / g / "velodyne_points" / "data" / f"{fr['frame']}.bin"
        if not vp.is_file():
            return None
        hashes[str(vp)] = sha256_file(vp)
        return xe.kitti_velo_to_cam2(load_velodyne_bin(vp), load_kitti_calib(Path(job["kitti_root"]) / g[:10]))
    if rig == "ddad":
        from metric_grounding.data.ddad import load_lidar
        f = job["ddad_frames"][int(fr["frame"])]
        lp = Path(job["ddad_scene_dir"]) / f.lidar
        hashes[str(lp)] = sha256_file(lp)
        return xe.ddad_lidar_to_cam(load_lidar(lp), f.T_world_lidar, f.T_world_cam)
    if rig == "av2":
        from metric_grounding.data import av2_sensor as av
        from metric_grounding.geometry import av2_sync as sy
        meta = job["av2_meta"]
        lp = av.lidar_dir(job["av2_data"], g) / f"{fr['lidar_ts']}.feather"
        hashes[str(lp)] = sha256_file(lp)
        ts, q, t = job["poses"]
        T_l = sy.interp_pose(ts, q, t, int(fr["lidar_ts"]))
        T_c = sy.interp_pose(ts, q, t, int(fr["frame"]))
        return sy.lidar_to_camera(av.load_lidar(lp), T_l, T_c, meta["T_ego_cam"])
    from metric_grounding.data import vkitti2 as vk
    sc, var = g.split("_", 1)
    p = vk.depth_path(job["vk_root"], sc, var, int(fr["frame"]), 0)
    hashes[str(p)] = sha256_file(p)
    return ("dense", vk.load_depth(p, job["vk_scale"], job["vk_invalid"]))


def work(job):
    C = job["cfg"]
    G, E = C["geometry"], C["evaluation"]
    LP = E["lidar_plane"]
    sup = xc.Support(**G["support"])
    cors = {"w10": xc.Corridor(half_width_m=float(G["half_width_m"]), **G["corridor"]),
            "w15": xc.Corridor(half_width_m=float(G["half_width_sensitivity_m"]), **G["corridor"])}
    edges = ft.profile_edges(**{k: float(v) for k, v in G["profile_bins"].items()})
    dmax = float(G["d_max_m"])
    hashes, rows, profs = {}, [], []
    if job["rig"] == "ddad":
        from metric_grounding.data.ddad import scene_frames, scene_json_path
        sdir = Path(job["ddad_root"]) / "ddad_train_val" / job["group"]
        job["ddad_scene_dir"] = str(sdir)
        job["ddad_frames"] = {f.sample_idx: f for f in scene_frames(sdir)}
        hashes[str(scene_json_path(sdir))] = sha256_file(scene_json_path(sdir))
    if job["rig"] == "av2":
        from metric_grounding.data import av2_sensor as av
        job["poses"] = av.load_poses(job["av2_meta_root"], job["group"])
        p = Path(job["av2_meta_root"]) / job["group"] / "city_SE3_egovehicle.feather"
        hashes[str(p)] = sha256_file(p)
        job["av2_meta"] = av.load_camera_calib(job["av2_meta_root"], job["group"])
    roi_cache = {}
    for fr in job["frames"]:
        t0 = time.perf_counter()
        size = C["input"][fr["rig"]]
        r = {"rig": fr["rig"], "group": fr["group"], "frame": fr["frame"], "split": fr["split"], "index": fr["index"]}
        ref = reference_points(fr, job, hashes)
        if ref is None:
            rows.append(r | {"status": "no_scan"})
            profs.append(np.zeros(len(edges) - 1, np.uint8))
            continue
        if isinstance(ref, tuple):
            depth = ref[1]
            shape = depth.shape
        else:
            shape = (int(fr["height"]), int(fr["width"])) if "height" in fr else job["shape"]
        if shape not in roi_cache:
            roi_cache[shape] = ar.roi_mask(zc.crop_geometry(shape[1], shape[0], int(size["width"]),
                                                            int(size["height"])))
        roi = roi_cache[shape]
        intr = fr["K"]
        if isinstance(ref, tuple):
            X = xc.backproject(np.where(roi, depth, np.nan)[::4, ::4], {"fx": intr["fx"] / 4, "fy": intr["fy"] / 4,
                                                                         "cx": intr["cx"] / 4,
                                                                         "cy": intr["cy"] / 4})[0]
        else:
            X = ref
        pl = xe.lidar_road_plane(X, fr["fallback"], int(C["seed"]), f"{fr['group']}/{fr['frame']}",
                                 int(LP["lmeds_samples"]), tuple(LP["z_range_m"]), float(LP["half_width_m"]),
                                 float(LP["band_m"]), int(LP["min_points"]))
        plane = (pl["n"], pl["c"])
        r.update(status="ok", plane_source=pl["source"], plane_reason=pl["reason"], plane_c=pl["c"])
        for tag, cor in cors.items():
            if isinstance(ref, tuple):
                nr = al.dense_near_roi(depth, intr, roi, plane, cor, sup)
            else:
                nr = ap_.lidar_near_roi(X, intr, roi, plane, cor, sup)
            r[f"d_star_{tag}"] = nr["d_star"]
            r[f"n_window_{tag}"] = nr["n_window"]
            if tag == "w10":
                if isinstance(ref, tuple):
                    z, rr, cc, kind = nr["z"], nr["rows"], nr["cols"], "fm"
                else:
                    rr, cc, inside = xe.lidar_to_image(X, intr, roi.shape)
                    inside = inside.copy()
                    inside[inside] = roi[rr[inside], cc[inside]]
                    Xi = X[inside]
                    m = xc.in_corridor(Xi, xc.heights_above_plane(Xi, *plane), cor)
                    z, rr, cc, kind = Xi[m, 2], rr[inside][m], cc[inside][m], "lidar"
                profs.append(al.occupancy_profile(z, rr, cc, edges, sup, kind, shape[0] * shape[1]))
        d = r["d_star_w10"]
        r["obstacle"] = int(math.isfinite(d) and d <= dmax)
        r["log_dstar_c"] = math.log(min(d, dmax)) if math.isfinite(d) else math.log(dmax)
        r["d_star_prev_w10"] = job["prev"].get(fr["frame"], "")
        r["seconds"] = round(time.perf_counter() - t0, 4)
        rows.append(r)
    np.savez(Path(job["run_dir"]) / "profiles" / f"{job['group']}.npz", occupancy=np.stack(profs),
             frame=np.array([f["frame"] for f in job["frames"]]))
    return job["group"], rows, hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", required=True, choices=list(rigs.RIGS))
    ap.add_argument("--frames-run", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    inputs = {}
    fr_run = (REPO / a.frames_run).resolve() if a.frames_run else None
    if fr_run is not None:
        consume(fr_run, [], inputs)
    frames = rigs.frames_for(a.rig, C, paths, REPO, inputs, fr_run)
    if a.rig in ("av2",):
        extra = {(r["group"], r["frame"]): r for r in read_csv(fr_run / "frames_av2.csv")}
        for f in frames:
            f["lidar_ts"] = extra[(f["group"], f["frame"])]["lidar_ts"]
    if a.smoke or a.groups:
        n = int(C["smoke"][{"kitti": "kitti_drives", "ddad": "ddad_scenes", "av2": "av2_logs",
                            "vkitti2": "vkitti2_scene_variants"}[a.rig]])
        frames = rigs.smoke_subset(frames, n, a.groups)
    prev = {}
    if a.rig in ("kitti", "ddad"):
        ev = (REPO / "outputs/20261221-033450_alpha_pre_eval").resolve()
        consume(ev, ["gt_per_frame.csv"], inputs)
        for r in read_csv(ev / "gt_per_frame.csv"):
            if r["dataset"] == a.rig:
                prev.setdefault(r["group"], {})[r["frame"]] = fnum(r.get("d_star_w10", ""))
    groups = list(dict.fromkeys(r["group"] for r in frames))
    name = f"alpha0_labels_{a.rig}" + ("_smoke" if a.smoke else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    (run_dir / "profiles").mkdir()
    log = setup_log(run_dir, name)
    rc = {"stage": "alpha0_labels", "rig": a.rig, "smoke": a.smoke, "frames_run": str(fr_run) if fr_run else "",
          "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "groups": groups,
          "geometry": C["geometry"], "evaluation": C["evaluation"], "reference_alpha_pre_eval":
          "outputs/20261221-033450_alpha_pre_eval" if prev else ""}
    dump_yaml(rc, run_dir / "config.yaml")
    jobs = []
    for g in groups:
        jobs.append({"rig": a.rig, "group": g, "frames": sorted((r for r in frames if r["group"] == g),
                                                                 key=lambda r: r["index"]),
                     "cfg": C, "run_dir": str(run_dir), "prev": prev.get(g, {}),
                     "kitti_root": paths["kitti_raw_root"], "ddad_root": paths["e3_ddad"]["ddad_root"],
                     "shape": (375, 1242) if a.rig == "kitti" else (1216, 1936),
                     "av2_data": paths["av2_sensor_train_alpha0"], "av2_meta_root": paths["av2_sensor_train_meta"],
                     "vk_root": paths["vkitti2_root"], "vk_scale": float(C["rigs"]["vkitti2"]["depth_scale_m"]),
                     "vk_invalid": int(C["rigs"]["vkitti2"]["depth_invalid"])})
    if a.rig == "kitti":
        for j in jobs:          # KITTI image size per drive from the first image header
            import cv2
            im = cv2.imread(str(j["frames"][0]["image"]), cv2.IMREAD_UNCHANGED)
            j["shape"] = im.shape[:2]
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, rows, t0 = "failed", [], time.perf_counter()
    try:
        with ProcessPoolExecutor(a.workers) as ex:
            for g, rws, hs in ex.map(work, jobs):
                rows += rws
                inputs.update(hs)
                log.info("%s done (%d frames, %d)", g, len(rws), len(rows))
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("rig", "group", "frame"), k))
        write_csv(run_dir / "labels_per_frame.csv", rows, fields)
        manifest["frame_list"] = {"count": len(rows), "sha256": sha256_lines([f"{r['group']}/{r['frame']}" for r in rows])}
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"rows": len(rows), "wall_seconds": round(time.perf_counter() - t0, 1),
                             "status": dict(Counter(r.get("status", "") for r in rows)),
                             "obstacle": dict(Counter(str(r.get("obstacle", "")) for r in rows)),
                             **({"labels_csv_sha256": sha256_file(run_dir / "labels_per_frame.csv")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s; %s", name, status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
