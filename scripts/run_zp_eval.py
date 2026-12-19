"""Zp evaluation stage: window labels (scale, structure, pose) and the LiDAR road height (CPU, evaluation side).

Plan ``docs/z/zp_plan.md`` v2 Sections 2.3 / 2.4 (D-A30), config ``configs/experiments/zp_precheck.yaml``
(``labels``), functions ``eval/zp_labels.py``. Reads ground truth: DDAD LiDAR depth (E3D-1 run, matches the official
``gt_val``), DDAD LiDAR points and ``T_world_cam`` / ``T_world_lidar`` from the scene JSON, the KITTI annotated depth
(``data_depth_annotated.zip``, aligned (0, 0) with ``image_02``), KITTI Velodyne and OXTS. Consumes one completed
``run_zp_infer.py`` run per dataset (manifest and window files hashed).

Per window (view 0 = reference = latest frame):
- prediction: each view's ``depth_z`` placed on the original-size canvas (``to_canvas``: bilinear inside the crop box,
  NaN outside), so only the original sub-region of the centre crop is evaluated; KITTI also intersected with the
  Garg crop. Valid pixels: 1 < gt < 80 m and a finite positive prediction; >= 50 per frame.
- depth labels only when all ``labels.min_gt_frames`` views have a usable GT frame (KITTI: the first and last 5 frames
  of a drive have no annotation): s* = median gt / pred over the window (scale failure |log s*| > 0.10); structure =
  mean over views of AbsRel(clip(s* pred), clip(gt)) with clip [1, 80] (failure > 0.10, sensitivity 0.15).
- pose: relative poses to the reference camera, model (``cam2world`` of the infer run) and GT (DDAD ``T_world_cam``;
  KITTI OXTS -> IMU -> Velodyne -> rect cam2); e_R = max over the 7 views, e_t = max over views whose true translation
  is >= 2.0 m (collapse of the predicted translation = 180 deg); failure e_R > 1 deg or e_t > 5 deg (sensitivity 2 / 10).
- Zp-B: per frame the LiDAR road plane (``eval/x0_eval.lidar_road_plane``, X0 parameters; source "lidar" or
  "calib_fallback"); c_lidar_w = median of the frames with source "lidar" when >= ``anchor_min_frames``.

Usage (mg-repro):
    python scripts/run_zp_eval.py --dataset ddad --infer-run outputs/<ts>_zp_infer_ddad_dev --workers 4
    python scripts/run_zp_eval.py --dataset kitti --infer-run outputs/<ts>_zp_infer_kitti_dev --workers 4

Output: outputs/<YYYYMMDD-HHMMSS>_zp_eval_<dataset>_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    labels_per_window.csv, lidar_plane_per_frame.csv
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.eval import zp_labels as zl  # noqa: E402
from metric_grounding.eval.crops import crop_mask  # noqa: E402
from metric_grounding.eval.ddad_gt import from_sparse  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/zp_precheck.yaml"
NAN = float("nan")
LAB_FIELDS = ["dataset", "group", "t", "frames", "n_gt_frames", "s_star", "log_s_star", "scale_fail",
              "struct_absrel", "struct_fail", "struct_fail_sens", "e_R_max_deg", "e_t_max_deg", "n_t_evaluable",
              "gt_trans_max_m", "pred_trans_ratio_oldest", "pose_fail", "pose_fail_sens", "c_lidar_w", "n_c_lidar"]
PLANE_FIELDS = ["dataset", "group", "frame", "lidar", "source", "reason", "n_points", "c", "nx", "ny", "nz"]


def sparse(d: np.ndarray) -> tuple:
    """Compact GT storage: (shape, flat indices of finite pixels, values)."""
    flat = d.reshape(-1)
    idx = np.flatnonzero(np.isfinite(flat)).astype(np.int64)
    return d.shape, idx, flat[idx].astype(np.float32)


def dense(sp: tuple) -> np.ndarray:
    shape, idx, val = sp
    out = np.full(int(np.prod(shape)), np.nan, dtype=np.float32)
    out[idx] = val
    return out.reshape(shape)


def window_label_row(preds, gts, T_pred_rel, T_gt_rel, L: dict) -> dict:
    """Depth and pose labels of one window from per-view prediction canvases, GT maps (NaN = no GT; None = no GT
    frame) and relative poses (non-reference views)."""
    lo, hi, mp = float(L["depth_min_m"]), float(L["depth_max_m"]), int(L["min_valid_pixels"])
    usable = [g is not None and int(zl.valid_pairs(p, g, lo, hi).sum()) >= mp for p, g in zip(preds, gts)]
    row = {"n_gt_frames": int(sum(usable))}
    if sum(usable) >= int(L["min_gt_frames"]):
        P = [p for p, u in zip(preds, usable) if u]
        G = [g for g, u in zip(gts, usable) if u]
        s = zl.window_scale(P, G, lo, hi, mp)
        st = zl.window_structure_absrel(P, G, s, lo, hi, mp)
        row.update(s_star=s, log_s_star=math.log(s), scale_fail=int(abs(math.log(s)) > float(L["scale_log_tol"])),
                   struct_absrel=st["abs_rel"], struct_fail=int(st["abs_rel"] > float(L["struct_tol"])),
                   struct_fail_sens=int(st["abs_rel"] > float(L["struct_tol_sens"])))
    else:
        row.update(s_star=NAN, log_s_star=NAN, scale_fail="", struct_absrel=NAN, struct_fail="", struct_fail_sens="")
    e = zl.window_pose_errors(T_pred_rel, T_gt_rel, float(L["pose_min_trans_m"]))
    et = e["e_t_max_deg"]
    tp, tg = np.linalg.norm(T_pred_rel[-1][:3, 3]), np.linalg.norm(T_gt_rel[-1][:3, 3])
    row.update(e_R_max_deg=e["e_R_max_deg"], e_t_max_deg=et, n_t_evaluable=e["n_t_evaluable"],
               gt_trans_max_m=e["gt_trans_max_m"], pred_trans_ratio_oldest=float(tp / tg) if tg > 0 else NAN,
               pose_fail=int(e["e_R_max_deg"] > float(L["pose_rot_deg"])
                             or (math.isfinite(et) and et > float(L["pose_trans_deg"]))),
               pose_fail_sens=int(e["e_R_max_deg"] > float(L["pose_rot_deg_sens"])
                                  or (math.isfinite(et) and et > float(L["pose_trans_deg_sens"]))))
    return row


def work(job):
    ds, group, C = job["dataset"], job["group"], job["cfg"]
    L, LP = C["labels"], C["labels"]["lidar_plane"]
    seed = int(C["seed"])
    hashes, lab_rows, plane_rows = {}, [], []

    def load(p: Path) -> bytes:
        b = p.read_bytes()
        hashes[str(p)] = sha256_bytes(b)
        return b

    frames_needed = sorted({x for w in job["windows"] for x in w["frames"].split()}, key=int)
    gt, T_world, planes = {}, {}, {}

    def plane(fr: str, X: np.ndarray, calib_plane) -> None:
        pl = xe.lidar_road_plane(X, calib_plane, seed, f"{group}/{fr}", int(LP["lmeds_samples"]),
                                 tuple(LP["z_range_m"]), float(LP["half_width_m"]), float(LP["band_m"]),
                                 int(LP["min_points"]))
        planes[fr] = pl
        plane_rows.append({"dataset": ds, "group": group, "frame": fr, "lidar": "ok", "source": pl["source"],
                           "reason": pl["reason"], "n_points": pl["n_points"], "c": float(pl["c"]),
                           "nx": float(pl["n"][0]), "ny": float(pl["n"][1]), "nz": float(pl["n"][2])})

    if ds == "ddad":
        from metric_grounding.data.ddad import load_lidar, scene_frames, scene_json_path
        sdir = Path(job["ddad_root"]) / "ddad_train_val" / group
        hashes[str(scene_json_path(sdir))] = sha256_file(scene_json_path(sdir))
        recs = {str(r.sample_idx): r for r in scene_frames(sdir)}
        for fr in frames_needed:
            with np.load(io.BytesIO(load(Path(job["gt_run"]) / group / f"{int(fr):04d}.npz"))) as z:
                d = from_sparse({k: z[k] for k in ("idx", "depth", "shape")})
            gt[fr] = sparse(np.where(d > 0, d, np.nan).astype(np.float32))
            rec = recs[fr]
            T_world[fr] = rec.T_world_cam
            lp = sdir / rec.lidar
            X = xe.ddad_lidar_to_cam(load_lidar(io.BytesIO(load(lp))), rec.T_world_lidar, rec.T_world_cam)
            m = job["frame_meta"][fr]
            calib_plane = xc.plane_from_pitch_roll(math.radians(float(m["cam_pitch_deg"])),
                                                   math.radians(float(m["cam_roll_deg"])), float(m["cam_height_m"]))
            plane(fr, X, calib_plane)
    else:
        from metric_grounding.data.kitti_annotated import AnnotatedDepth
        from metric_grounding.data.kitti_calib import load_kitti_calib
        from metric_grounding.data.kitti_raw import load_velodyne_bin
        from metric_grounding.data.oxts import read_oxts_drive
        root = Path(job["kitti_root"])
        calib = load_kitti_calib(root / group[:10])
        T_vi = zl.read_imu_to_velo(job["imu_to_velo"])
        hashes[job["imu_to_velo"]] = sha256_file(job["imu_to_velo"])
        ofr, packets, _ = read_oxts_drive(root, group)
        for fr in frames_needed:
            op = root / group[:10] / group / "oxts" / "data" / f"{fr}.txt"
            hashes[str(op)] = sha256_file(op)
        Tw = zl.kitti_world_cam2(packets, calib, T_vi)
        pos = {f: i for i, f in enumerate(ofr)}
        ann = AnnotatedDepth(job["annotated_zip"])
        k = L["calib_plane_kitti"]
        calib_plane = xc.plane_from_pitch_roll(math.radians(k["pitch_deg"]), math.radians(k["roll_deg"]),
                                               k["height_m"])
        for fr in frames_needed:
            T_world[fr] = Tw[pos[fr]]
            b = ann.read_bytes(group, fr)
            if b is None:
                gt[fr] = None
            else:
                hashes[f"{job['annotated_zip']}::{ann.member(group, fr)}"] = sha256_bytes(b)
                d = ann.depth(group, fr)
                d = np.where(d > 0, d, np.nan).astype(np.float32)
                gt[fr] = sparse(np.where(crop_mask(d.shape[0], d.shape[1], "garg"), d, np.nan))
            vp = root / group[:10] / group / "velodyne_points" / "data" / f"{fr}.bin"
            if vp.is_file():
                hashes[str(vp)] = sha256_file(vp)
                plane(fr, xe.kitti_velo_to_cam2(load_velodyne_bin(vp), calib), calib_plane)
            else:
                planes[fr] = None
                plane_rows.append({"dataset": ds, "group": group, "frame": fr, "lidar": "no_scan"})
        ann.close()
    for w in job["windows"]:
        t = w["t"]
        with np.load(io.BytesIO(load(Path(job["infer_run"]) / "windows" / group / f"{t}.npz"))) as z:
            frames = [str(x) for x in z["frames"]]
            depth = z["depth_z"].astype(np.float32)
            c2w = z["cam2world"].astype(np.float64)
        if frames != w["frames"].split():
            raise RuntimeError(f"{group}/{t}: frames differ from windows.csv")
        g = zc.CropGeometry(*(int(w[k]) for k in ("orig_w", "orig_h", "rw", "rh", "ox", "oy", "out_w", "out_h")))
        preds = [zc.to_canvas(depth[j], g) for j in range(len(frames))]
        gts = [None if gt[fr] is None else dense(gt[fr]) for fr in frames]
        for p, q in zip(preds, gts):
            if q is not None and q.shape != p.shape:
                raise RuntimeError(f"{group}/{t}: GT {q.shape} != image {p.shape}")
        Tp = [zl.relative_pose(c2w[0], c2w[j]) for j in range(1, len(frames))]
        Tg = [zl.relative_pose(T_world[frames[0]], T_world[fr]) for fr in frames[1:]]
        row = window_label_row(preds, gts, Tp, Tg, L)
        cl = [planes[fr]["c"] for fr in frames if planes[fr] is not None and planes[fr]["source"] == "lidar"]
        row.update(c_lidar_w=zl.window_median(cl, int(L["anchor_min_frames"])), n_c_lidar=len(cl))
        lab_rows.append({"dataset": ds, "group": group, "t": t, "frames": w["frames"], **row})
    return group, lab_rows, plane_rows, hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--infer-run", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-groups", type=int, default=0, help="smoke: only the first N scenes / drives")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    ds = a.dataset
    infer_run = (REPO / a.infer_run).resolve()
    im = json.loads((infer_run / "manifest.json").read_text(encoding="utf-8"))
    if im["status"] != "completed" or im["config"]["dataset"] != ds or im["config"]["smoke"]:
        raise SystemExit(f"{infer_run}: not a completed full {ds} zp_infer run")
    if im["extra"]["windows_csv_sha256"] != sha256_file(infer_run / "windows.csv"):
        raise SystemExit(f"{infer_run}: windows.csv changed")
    inputs = {str(infer_run / "manifest.json"): sha256_file(infer_run / "manifest.json"),
              str(infer_run / "windows.csv"): sha256_file(infer_run / "windows.csv")}
    with open(infer_run / "windows.csv", newline="", encoding="utf-8") as f:
        wins = list(csv.DictReader(f))
    by = {}
    for r in wins:
        by.setdefault(r["group"], []).append(r)
    jobs = []
    if ds == "ddad":
        gt_run = (REPO / C["labels"]["ddad_gt_run"]).resolve()
        gm = json.loads((gt_run / "manifest.json").read_text(encoding="utf-8"))
        if gm["status"] != "completed" or not gm["extra"]["e3d1"]["all_pass"]:
            raise SystemExit(f"{gt_run}: not a completed GT run that passed E3D-1")
        inputs[str(gt_run / "manifest.json")] = sha256_file(gt_run / "manifest.json")
        fdir = REPO / C["inputs"]["ddad"]["frames_run"]
        inputs[str(fdir / "frames.csv")] = sha256_file(fdir / "frames.csv")
        with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
            meta = {(r["scene"], r["sample_idx"]): r for r in csv.DictReader(f) if r["role"] == "development"}
        for g in sorted(by):
            frs = {x for w in by[g] for x in w["frames"].split()}
            jobs.append({"dataset": ds, "group": g, "windows": sorted(by[g], key=lambda r: int(r["t"])), "cfg": C,
                         "infer_run": str(infer_run), "gt_run": str(gt_run), "ddad_root": paths["e3_ddad"]["ddad_root"],
                         "frame_meta": {fr: meta[(g, fr)] for fr in frs}})
    else:
        az = Path(paths["e2_0"]["kitti_depth_annotated_zip"])
        inputs[str(az)] = sha256_file(az)
        root = Path(paths["kitti_raw_root"])
        for g in sorted(by):
            date = g[:10]
            iv = root / date / "calib_imu_to_velo.txt"
            if not iv.is_file():
                iv = Path(paths["zp"]["kitti_imu_to_velo_extra"][date])
            for fn in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
                inputs[str(root / date / fn)] = sha256_file(root / date / fn)
            jobs.append({"dataset": ds, "group": g, "windows": sorted(by[g], key=lambda r: int(r["t"])), "cfg": C,
                         "infer_run": str(infer_run), "kitti_root": str(root), "annotated_zip": str(az),
                         "imu_to_velo": str(iv)})
    if a.limit_groups:
        jobs = jobs[:a.limit_groups]
        wins = [w for j in jobs for w in j["windows"]]
    name = f"zp_eval_{ds}_dev" + ("_smoke" if a.limit_groups else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("zp_eval")
    rc = {"stage": "zp_eval", "dataset": ds, "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "labels": C["labels"], "seed": C["seed"], "infer_run": str(infer_run.relative_to(REPO)),
          "infer_manifest_sha256": inputs[str(infer_run / "manifest.json")], "groups": len(jobs), "windows": len(wins),
          "limit_groups": a.limit_groups}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, labs, planes = "failed", [], []
    try:
        with ProcessPoolExecutor(a.workers) as ex:
            for g, lr, pr, hs in ex.map(work, jobs):
                labs += lr
                planes += pr
                inputs.update(hs)
                log.info("%s done (%d windows)", g, len(lr))
        if len(labs) != len(wins):
            raise RuntimeError("window count differs from the infer run")
        labs.sort(key=lambda r: (r["group"], int(r["t"])))
        planes.sort(key=lambda r: (r["group"], int(r["frame"])))
        for fn, fields, rows in (("labels_per_window.csv", LAB_FIELDS, labs),
                                 ("lidar_plane_per_frame.csv", PLANE_FIELDS, planes)):
            with open(run_dir / fn, "x", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                wr.writeheader()
                wr.writerows(rows)
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"windows": len(labs),
                             "depth_labelled": sum(1 for r in labs if r["scale_fail"] != ""),
                             "input_sha256_sha256": sha256_file(run_dir / "input_sha256.json"),
                             **({fn.replace(".", "_") + "_sha256": sha256_file(run_dir / fn)
                                 for fn in ("labels_per_window.csv", "lidar_plane_per_frame.csv")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
