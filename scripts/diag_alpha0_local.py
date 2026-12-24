"""Post-hoc local attribution of alpha'-0 baseline (ii) road violations (exploratory; D-A35.5; evaluation side, CPU).

Frames: every violating GT obstacle frame at the mean CRC lambda of (ii) (detected or missed) and, as reference,
every ``--step``-th detected GT obstacle frame of each scene. Per frame, from stored FM depth and LiDAR:
- d_road: recomputed (ii) (check against the stored value);
- d_rescaled: corridor membership decided after scaling (depth x h_ratio, F1 normal, height H_cal) - no GT used;
- d_oplane: as d_rescaled with the LiDAR road plane (oracle plane);
- d_oscale: depth x oracle frame scale (median LiDAR Z / FM Z on the ROI), F1 normal; d_oboth: both oracles;
- d_star_08 / d_star_12: GT distance for half widths 0.8 / 1.2 m;
- r_obj: median log(FM depth x h_ratio / d*) at the pixels of the GT near window: did the FM see the obstacle?
- GT window geometry (|X|, height, points), plane angle F1 vs LiDAR, GT plane source.

Usage (mg-ff3d): python scripts/diag_alpha0_local.py --ceiling outputs/<alpha0_ceiling_diag run> [--limit N]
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
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

import diag_alpha0_ceiling as dc  # noqa: E402
import run_alpha0_labels as rl  # noqa: E402
from metric_grounding.alpha0 import rigs  # noqa: E402
from metric_grounding.alpha0.common import read_csv, write_csv  # noqa: E402
from metric_grounding.eval import alpha_pre as ap_  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.geometry import alpha_roi as aroi  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CACHES = {"kitti": "20261221-180505_alpha0_cache_kitti", "ddad": "20261221-183829_alpha0_cache_ddad",
          "av2": "20261221-185619_alpha0_cache_av2"}
FRAMES_RUN = "20261221-172445_alpha0_frames"
NAN = float("nan")


def near(P, rr, cc, scale, n, c, cor, sup, area):
    """d_hat of the scaled FM points with plane (n, c) in the scaled metric frame."""
    X = P * scale
    return xc.near_from_points(X, rr, cc, xc.heights_above_plane(X, n, c), cor, sup, area)["d_hat"]


def frame_diag(fr, feat, D, geo, roi, X, C):
    G, LP = C["geometry"], C["evaluation"]["lidar_plane"]
    sup = xc.Support(**G["support"])
    cor = {w: xc.Corridor(half_width_m=w, **G["corridor"]) for w in (0.8, 1.0, 1.2)}
    f = lambda k: rl.fnum(feat[k])  # noqa: E731
    n1, c1 = np.array([f("plane_nx"), f("plane_ny"), f("plane_nz")]), f("plane_c")
    hr = f("h_ratio") if int(feat["f1_valid"]) and math.isfinite(f("h_ratio")) else 1.0
    depth = aroi.canvas_nearest(D, geo)
    area = depth.size
    P, rr, cc = xc.backproject(depth, fr["K"])
    keep = np.abs(P[:, 0]) <= 4.0                       # every variant scales by < 4 / 1.2 in practice (checked below)
    P, rr, cc = P[keep], rr[keep], cc[keep]
    out = {"h_ratio_used": hr, "d_road": near(P, rr, cc, 1.0, n1, c1, cor[1.0], sup, area) * hr}
    pl = xe.lidar_road_plane(X, fr["fallback"], int(C["seed"]), f"{fr['group']}/{fr['frame']}",
                             int(LP["lmeds_samples"]), tuple(LP["z_range_m"]), float(LP["half_width_m"]),
                             float(LP["band_m"]), int(LP["min_points"]))
    nl, cl = pl["n"], pl["c"]
    r_, c_, ins = xe.lidar_to_image(X, fr["K"], roi.shape)
    ins = ins.copy()
    ins[ins] = roi[r_[ins], c_[ins]]
    zf = depth[r_[ins], c_[ins]]
    zl = X[ins, 2]
    ok = np.isfinite(zf) & (zf > 0) & (zl > 1) & (zl < 80)
    g = float(np.median(zl[ok] / zf[ok])) if ok.sum() >= 50 else NAN
    out.update(oracle_scale=g, plane_source=pl["source"],
               plane_angle_deg=math.degrees(math.acos(min(1.0, float(abs(n1 @ nl))))), lidar_c=cl,
               scale_ok=int(max(hr, g if math.isfinite(g) else 0) <= 3.3 and min(hr, g if math.isfinite(g) else 1) > 0.25))
    out["d_rescaled"] = near(P, rr, cc, hr, n1, c1 * hr, cor[1.0], sup, area)
    out["d_oplane"] = near(P, rr, cc, hr, nl, cl, cor[1.0], sup, area)
    if math.isfinite(g):
        out["d_oscale"] = near(P, rr, cc, g, n1, c1 * g, cor[1.0], sup, area)
        out["d_oboth"] = near(P, rr, cc, g, nl, cl, cor[1.0], sup, area)
    for w in (0.8, 1.0, 1.2):
        nr = ap_.lidar_near_roi(X, fr["K"], roi, (nl, cl), cor[w], sup)
        out[f"d_star_{int(w * 10):02d}"] = nr["d_star"]
        if w == 1.0 and len(nr["rows"]):
            z = depth[nr["rows"], nr["cols"]]
            z = z[np.isfinite(z) & (z > 0)]
            out["r_obj"] = float(np.median(np.log(z * hr / nr["d_star"]))) if z.size else NAN
            out["gt_n"] = nr["n_window"]
            Xi = X[ins]
            m = xc.in_corridor(Xi, xc.heights_above_plane(Xi, nl, cl), cor[1.0]) & (np.abs(Xi[:, 2] - nr["d_star"]) <= 1)
            out.update(gt_absx_med=float(np.median(np.abs(Xi[m, 0]))), gt_absx_min=float(np.abs(Xi[m, 0]).min()),
                       gt_h_med=float(np.median(xc.heights_above_plane(Xi[m], nl, cl))),
                       gt_h_max=float(xc.heights_above_plane(Xi[m], nl, cl).max()))
    return out


def work(job):
    C, rig, g = job["cfg"], job["rig"], job["group"]
    if rig == "ddad":
        from metric_grounding.data.ddad import scene_frames
        sdir = Path(job["ddad_root"]) / "ddad_train_val" / g
        job["ddad_scene_dir"], job["ddad_frames"] = str(sdir), {f.sample_idx: f for f in scene_frames(sdir)}
    if rig == "av2":
        from metric_grounding.data import av2_sensor as av
        job["poses"], job["av2_meta"] = av.load_poses(job["av2_meta_root"], g), av.load_camera_calib(job["av2_meta_root"], g)
    with np.load(Path(job["cache"]) / "maps" / f"{g}.npz") as z:
        D, geo, keys = z["depth_z"], zc.CropGeometry(*(int(x) for x in z["geo"])), [str(x) for x in z["frame"]]
    pos, roi, rows = {k: i for i, k in enumerate(keys)}, aroi.roi_mask(geo), []
    for fr, feat, tag in job["items"]:
        X = rl.reference_points(fr, job, {})
        r = {"rig": rig, "group": g, "frame": fr["frame"], "index": fr["index"], **tag}
        rows.append(r | frame_diag(fr, feat, D[pos[fr["frame"]]].astype(np.float32), geo, roi, X, C))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ceiling", required=True)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="timing check only: frames per rig")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C, paths, o = load_yaml(REPO / rl.CONFIG), load_yaml(REPO / "configs" / "paths.yaml"), REPO / "outputs"
    lam = {r["rig"]: float(r["crc_lambda"]) for r in read_csv(REPO / a.ceiling / "oracle_combinations.csv")
           if r["scene_shift"] == "none" and r["missed"] == "keep"}
    jobs = []
    for rig in dc.RUNS:
        T = dc.load(rig)
        fr_run = o / FRAMES_RUN if rig == "av2" else None
        meta = {(f["group"], f["frame"]): f for f in rigs.frames_for(rig, C, paths, REPO, {}, fr_run)}
        if rig == "av2":
            for r in read_csv(fr_run / "frames_av2.csv"):
                meta[(r["group"], r["frame"])]["lidar_ts"] = r["lidar_ts"]
        det = np.isfinite(T["log_road"])
        res = np.where(det, np.minimum(dc.LD, T["log_road"]), dc.LD) - T["y"]
        viol = T["obs"] & (res > lam[rig])
        ref = np.zeros(len(det), bool)
        for s in np.unique(T["scene"]):
            i = np.flatnonzero((T["scene"] == s) & T["obs"] & det)
            ref[i[a.step // 2::a.step]] = True
        sel = np.flatnonzero(viol | ref)
        if a.limit:
            sel = sel[:: max(1, len(sel) // a.limit)]
        by = {}
        for i in sel:
            x = T["rows"][i]
            tag = {"lab_d_star": float(T["d_star"][i]), "stored_d_road": rl.fnum(x["d_hat_road"]), "resid": float(res[i]),
                   "violating": int(viol[i]), "detected": int(det[i]), "reference": int(ref[i]), "lambda": lam[rig]}
            feat = {k: x[k] for k in ("plane_nx", "plane_ny", "plane_nz", "plane_c", "h_ratio", "f1_valid")}
            by.setdefault(x["group"], []).append((meta[(x["group"], x["frame"])], feat, tag))
        for g, it in by.items():
            for k in range(0, len(it), 40):
                jobs.append({"rig": rig, "group": g, "items": it[k:k + 40], "cfg": C, "cache": str(o / CACHES[rig]),
                             "kitti_root": paths["kitti_raw_root"], "ddad_root": paths["e3_ddad"]["ddad_root"],
                             "av2_data": paths["av2_sensor_train_alpha0"], "av2_meta_root": paths["av2_sensor_train_meta"]})
    name = "alpha0_local_diag" + ("_timing" if a.limit else "")
    rd = make_run_dir(o, name)
    cfg = {"stage": "alpha0 post-hoc local attribution (exploratory)", "ceiling_run": a.ceiling, "step": a.step,
           "limit": a.limit, "lambda": lam, "runs": {k: list(v) for k, v in dc.RUNS.items()}, "caches": CACHES,
           "script_sha256": sha256_file(__file__)}
    dump_yaml(cfg, rd / "config.yaml")
    man = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO)
    inp = {p: sha256_file(REPO / p) for p in
           [f"{a.ceiling}/oracle_combinations.csv", f"{a.ceiling}/manifest.json"]
           + [f"outputs/{d}/manifest.json" for v in (*dc.RUNS.values(), CACHES.values()) for d in v]}
    (rd / "input_sha256.json").write_text(json.dumps(inp, indent=0), encoding="utf-8")
    t0, rows = time.perf_counter(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(work, jobs):
            rows += r
    write_csv(rd / "per_frame.csv", rows, sorted({k for r in rows for k in r}))
    man["extra"] = {"frames": len(rows), "wall_seconds": round(time.perf_counter() - t0, 1)}
    write_manifest(rd, finalize_manifest(man, "completed"))
    e1 = [abs(r["d_road"] - r["stored_d_road"]) for r in rows if r["detected"]]
    e2 = [abs(r["d_star_10"] - r["lab_d_star"]) for r in rows]
    print(rd, len(rows), "frames", man["extra"]["wall_seconds"], "s; max |d_road - stored|", max(e1), "max |d* - label|",
          max(e2), "scale_ok", min(r["scale_ok"] for r in rows), len(jobs), "jobs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
