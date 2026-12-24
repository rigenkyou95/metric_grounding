"""M0-a: clean polar free-space labels from LiDAR only (plan docs/m/m0_plan.md v2, Sections 2, 3.2, 3.3; CPU).

Evaluation side. Reads LiDAR, calibration, timestamps and ego poses. It opens NO model output: the run stops if a
cache, feature or training run of alpha'-0 appears among its inputs.

Writes labels_per_frame.csv, profiles/<scene>.npz (per-bin arrays) and, per scene, the points of r*.
--measure: one middle frame per scene; prints the return density and lowest elevation used by rule F1 / F2.

Usage (mg-ff3d):
  python scripts/run_m0_labels.py --rig kitti [--smoke | --groups ...] [--workers 6]
  python scripts/run_m0_labels.py --rig av2 --frames-run outputs/20261221-172445_alpha0_frames
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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

from metric_grounding.alpha0 import rigs  # noqa: E402
from metric_grounding.alpha0.common import consume, read_csv, setup_log, write_csv  # noqa: E402
from metric_grounding.eval import m0_labels as ml  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.eval.m0_sources import SceneSource  # noqa: E402
from metric_grounding.geometry import alpha_roi as ar  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.geometry.polar_profile import Sector, fit_curvature, polar  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.x0_corridor import heights_above_plane  # noqa: E402

CONFIG = "configs/experiments/m0_v1.yaml"
MODEL_RUNS = ("_cache_", "_features_", "_train_", "_infer_", "_signals_")          # forbidden inputs
KEEP = ("r_first", "r_next", "r_obs", "n", "n_exp", "pen", "foot", "h_med", "f1", "f2", "f3", "status")
INT_KEYS = ("f1", "f2", "f3", "status")
MAX_POINTS = 24                                                                     # stored points of r* per bin


def roi_for(shape, size):
    return ar.roi_mask(zc.crop_geometry(shape[1], shape[0], int(size["width"]), int(size["height"])))


def in_roi(X, K, roi):
    rows, cols, inside = xe.lidar_to_image(X, K, roi.shape)
    inside = inside.copy()
    inside[inside] = roi[rows[inside], cols[inside]]
    return inside


def plane_of(X, fr, B):
    lp = B["evaluation"]["lidar_plane"]                                # same call and seed as the alpha'-0 labels
    return xe.lidar_road_plane(X, fr["fallback"], int(B["seed"]), f"{fr['group']}/{fr['frame']}",
                               int(lp["lmeds_samples"]), tuple(lp["z_range_m"]), float(lp["half_width_m"]),
                               float(lp["band_m"]), int(lp["min_points"]))


def frame_labels(src, fr, roi, M, B, sec, rule, points=False):
    """Row, per-bin arrays (primary and h_min sensitivity) and the prepared frame of one sampled frame."""
    r = {"rig": fr["rig"], "group": fr["group"], "frame": fr["frame"], "index": fr["index"]}
    X = src.sweep(fr, src.sweep_index(fr))
    if X is None:
        return r | {"status": "no_scan"}, None, None
    pl = plane_of(X, fr, B)
    plane, org = (pl["n"], pl["c"]), src.origin(fr)
    f = ml.prepare(X, heights_above_plane(X, *plane), in_roi(X, fr["K"], roi), org, sec)
    spec = ml.LidarSpec(float(M["lidar_density_per_deg2"][fr["rig"]]), ml.lowest_beam(f, float(M["el_min_percentile"])))
    nb = [ml.prepare(Y, heights_above_plane(Y, *plane), in_roi(Y, fr["K"], roi), org, sec) for Y in src.neighbours(fr)]
    lo = Sector(**{**M["sector"], "h_min_m": float(M["sensitivity_h_min_m"])})
    P = {}
    for tag, s in (("", sec), ("_h03", lo)):
        nbp = [(g.theta[q], g.r[q]) for g in nb for q in [ml.band(g, s)]]
        P[tag] = ml.bin_profile(f, s, rule, spec, nbp)
    p = P[""]
    rs, st = ml.r_star(p), p["status"]
    uv = np.stack([fr["K"]["fx"] * X[:, 0], fr["K"]["fy"] * X[:, 1]], 1) / np.maximum(X[:, 2:3], 1e-6)
    p["front"], pts = np.full(sec.n_bins, np.nan), []
    for b in np.flatnonzero(st == ml.CLEAN):
        k = np.flatnonzero(p["member"] & (f.bin == b))
        p["front"][b] = ml.front_share(f, uv, k)
        k = k[np.unique(np.linspace(0, k.size - 1, min(k.size, MAX_POINTS)).astype(int))]
        pts.append(np.column_stack([np.full(k.size, b), X[k]]))
    p["points"] = np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 4), np.float32)
    scored = (st == ml.CLEAN) | ((st == ml.NONE) & np.isfinite(p["r_obs"]))
    ok = pl["source"] == "lidar" and scored.mean() >= float(M["pool"]["min_scoreable_bin_share"])
    hit, tot = ml.overtop_cells(f, rs, sec)
    r |= {"status": "ok", "plane_source": pl["source"], "plane_c": pl["c"], "n_x": pl["n"][0], "n_y": pl["n"][1],
          "n_z": pl["n"][2], "el_min": spec.el_min_deg, "neighbours": len(nb), "bins_scored": int(scored.sum()), "bins_clean": int((st == 1).sum()),
          "bins_suspect": int((st == 2).sum()), "scoreable": int(ok), "obstacle": int(ok and (st == 1).any()),
          "overtop_hit": hit, "overtop_cells": tot}
    H, use = M["path"], ml.band(f, sec) & ~p["rejected"]
    xz, span = src.future_xz(fr, float(H["horizon_s"]))
    r["path_valid"] = int(span >= float(H["min_span_s"]))
    kap, straight = fit_curvature(xz, float(H["min_disp_m"]))
    r |= {"kappa": kap, "path_straight": int(straight), "path_span_s": span}
    kw = dict(half_m=float(H["truth_half_m"]), sec=sec, min_points=int(H["min_points"]))
    r["s_path"] = ml.first_on_path(f, use, kap, **kw)
    sus = ml.first_on_path(f, p["rejected"], kap, **{**kw, "min_points": 1})
    r["path_suspect"] = int(math.isfinite(sus) and not r["s_path"] <= sus)      # a rejected cluster comes first
    for k in H["fan_kappa"]:
        r[f"s_fan_{k:+.2f}"] = ml.first_on_path(f, use, float(k), **kw)
    return r, P, (f, nb) if points else None


def work(job):
    M, B = job["m0"], job["base"]
    sec, rule = Sector(**M["sector"]), ml.Rule(**M["filter"])
    src = SceneSource(job["rig"], job["group"], job["paths"], tuple(M["neighbour_dt_s"]), M["ddad_origin_cam_m"])
    shape = (src.recs[0].height, src.recs[0].width) if job["rig"] == "ddad" else job["shape"]
    roi = roi_for(shape, B["input"][job["rig"]])
    rows, prof, pts = [], {}, []
    t0 = time.perf_counter()
    for i, fr in enumerate(job["frames"]):
        r, P, _ = frame_labels(src, fr, roi, M, B, sec, rule)
        rows.append(r)
        if P:
            q = P[""]["points"]
            pts.append(np.column_stack([np.full(len(q), i, np.float32), q]))
            prof.setdefault("front", []).append(P[""]["front"])
        else:
            prof.setdefault("front", []).append(np.full(sec.n_bins, np.nan))
        for tag in ("", "_h03"):
            for k in KEEP:
                prof.setdefault(k + tag, []).append(
                    P[tag][k] if P else np.full(sec.n_bins, *((-1, np.int8) if k in INT_KEYS else (np.nan,))))
    if not np.isfinite(np.stack(prof["r_obs"])).any():
        raise RuntimeError(f"{job['group']}: no LiDAR return inside the image ROI in any frame (projection error?)")
    np.savez_compressed(Path(job["run_dir"]) / "profiles" / f"{job['group']}.npz",
                        frame=np.array([f["frame"] for f in job["frames"]]),
                        points=np.concatenate(pts) if pts else np.zeros((0, 5), np.float32),    # frame row, bin, X, Y, Z
                        **{k: np.stack(v) for k, v in prof.items()})
    return job["group"], rows, src.hashes, time.perf_counter() - t0


def measure(job):
    """Density of returns per square degree at elevations [-8, -1] deg and the lowest elevation with returns, seen
    from the sensor within 20 deg of straight ahead."""
    src = SceneSource(job["rig"], job["group"], job["paths"], ddad_origin=job["m0"]["ddad_origin_cam_m"])
    fr = job["frames"][len(job["frames"]) // 2]
    X = src.sweep(fr, src.sweep_index(fr))
    if X is None:
        return None
    V = X - src.origin(fr)
    rng = np.linalg.norm(V, axis=1)
    V, rng = V[rng > 1.0], rng[rng > 1.0]
    az, el = np.degrees(np.arctan2(V[:, 0], V[:, 2])), np.degrees(np.arcsin(-V[:, 1] / rng))
    a = np.abs(az) <= 20
    return {"group": job["group"], "density_per_deg2": float((a & (el >= -8) & (el <= -1)).sum() / (40 * 7)),
            "el_min_deg": float(np.percentile(el[a], 0.5))}


def build_jobs(rig, M, B, paths, inputs, frames_run, groups=None, smoke=False, run_dir="", cap=None):
    frames = rigs.frames_for(rig, B, paths, REPO, inputs, frames_run)
    if rig == "av2":
        ts = {(r["group"], r["frame"]): r["lidar_ts"] for r in read_csv(frames_run / "frames_av2.csv")}
        for f in frames:
            f["lidar_ts"] = ts[(f["group"], f["frame"])]
    names = list(dict.fromkeys(f["group"] for f in frames))
    if groups:
        names = [g for g in names if any(g.startswith(x) for x in groups)]
    elif smoke:
        names = names[:1]
    jobs = []
    for g in names:
        fs = sorted((f for f in frames if f["group"] == g), key=lambda f: f["index"])
        fs = [fs[i] for i in ml.pick_frames(len(fs), int(cap or M["frames"]["max_per_scene"]))]
        if rig == "kitti":
            from metric_grounding.data.kitti_raw import png_size
            h, w = png_size(fs[0]["image"])
            shape = (h, w)
        else:
            shape = (int(fs[0]["height"]), int(fs[0]["width"])) if rig == "av2" else None    # DDAD: scene JSON
        jobs.append({"rig": rig, "group": g, "frames": fs, "shape": shape, "m0": M, "base": B, "paths": paths,
                     "run_dir": str(run_dir)})
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", required=True, choices=("kitti", "ddad", "av2"))
    ap.add_argument("--frames-run", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="smoke only: frames per scene")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.max_frames and not (a.smoke or a.groups):
        raise SystemExit("--max-frames is for smoke runs")
    M, paths = load_yaml(REPO / CONFIG), load_yaml(REPO / "configs" / "paths.yaml")
    B = load_yaml(REPO / M["base_config"])
    inputs, fr_run = {}, (REPO / a.frames_run).resolve() if a.frames_run else None
    if fr_run is not None:
        consume(fr_run, [], inputs)
    name = f"m0_{'lidar_density' if a.measure else 'labels'}_{a.rig}" + ("_smoke" if a.smoke or a.groups else "")
    jobs = build_jobs(a.rig, M, B, paths, inputs, fr_run, a.groups, a.smoke, cap=a.max_frames)
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    for j in jobs:
        j["run_dir"] = str(run_dir)
    log = setup_log(run_dir, name)
    rc = {"stage": name, "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "config": M,
          "groups": [j["group"] for j in jobs]}
    dump_yaml(rc, run_dir / "config.yaml")
    man = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO, seed=int(M["seed"]))
    status, rows, t0 = "failed", [], time.perf_counter()
    try:
        with ProcessPoolExecutor(a.workers) as ex:
            if a.measure:
                rows = [r for r in ex.map(measure, jobs) if r]
                write_csv(run_dir / "lidar_density.csv", rows)
                for k in ("density_per_deg2", "el_min_deg"):
                    log.info("%s %s: median %.2f, p10 %.2f, p90 %.2f (%d scenes)", a.rig, k,
                             *np.percentile([r[k] for r in rows], [50, 10, 90]), len(rows))
            else:
                (run_dir / "profiles").mkdir()
                for g, rws, hs, sec in ex.map(work, jobs):
                    rows += rws
                    inputs.update(hs)
                    log.info("%s done (%d frames, %.2f s/frame)", g, len(rws), sec / max(1, len(rws)))
                fields = list(dict.fromkeys(k for r in rows for k in r))
                write_csv(run_dir / "labels_per_frame.csv", [{k: r.get(k, "") for k in fields} for r in rows], fields)
                man["frame_list"] = {"count": len(rows), "sha256": sha256_lines([f"{r['group']}/{r['frame']}" for r in rows])}
        bad = [p for p in inputs if any(x in Path(p).as_posix() for x in MODEL_RUNS) and "/outputs/" in Path(p).as_posix()]
        if bad:
            raise SystemExit(f"model output among the label inputs: {bad[:3]}")
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        man["extra"] = {"rows": len(rows), "wall_seconds": round(time.perf_counter() - t0, 1),
                        "status": dict(Counter(str(r.get("status", "")) for r in rows))}
        if status == "completed" and not a.measure:
            man["extra"]["labels_csv_sha256"] = sha256_file(run_dir / "labels_per_frame.csv")
        write_manifest(run_dir, finalize_manifest(man, status))
        log.info("== %s: %s; %.1f s; %s", name, status, time.perf_counter() - t0, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
