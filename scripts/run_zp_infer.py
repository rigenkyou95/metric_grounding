"""Zp method stage: MapAnything (Apache) on 8-frame windows of the development data (GT guard, GPU).

Plan ``docs/z/zp_plan.md`` v2 Sections 2.1 / 2.2 (D-A30), config ``configs/experiments/zp_precheck.yaml``, wrapper
``models/fm_mapanything.py``, crop geometry ``geometry/zp_crop.py``. One run per dataset.

Windows: per scene / drive, 8 consecutive frames ending at frame t, t = 7, 11, 15, ... (stride 4); view order
t, t-1, ..., t-7 (view 0 = reference = latest frame, causal). A window is only formed from consecutive frame indices.
Variant ``K``: the calibrated intrinsics, transformed to the crop, are given to the model (plan Q-c: main row only).

Per window ``windows/<group>/<t>.npz``: ``frames``; ``depth_z``, learned ``conf`` and multi-view depth-consistency
``mv_conf`` (same forward pass; float16, crop resolution), ``nonamb`` (bool); ``cam2world``, ``camera_poses`` (float64, model world frame), ``intr_pred``, ``intr_in``;
``scale`` (metric_scaling_factor); pooled features ``f_<name>`` (float16). ``windows.csv``: one row per window
(timing, peak GPU memory, crop geometry). Smoke (``--smoke``): the first scene / drive, ``smoke.windows`` windows,
each run a second time through the upstream ``use_multiview_confidence=True`` path, for the timing comparison and
to check that its confidence equals ``mv_conf`` (``mvconf_max_abs_diff_upstream``; that output is not stored).
``seconds`` includes the ``mv_conf`` computation.

Everything after the frame list runs inside a GroundTruthGuard with a strict list (as ``run_x0_signals.py``):
``ddad_guard_lists`` (LiDAR, scene JSON / poses, ddad.json, official GT, DDAD evaluation runs); ``velodyne_points`` and
``oxts`` of every drive under ``kitti_raw_root``; the KITTI annotated depth zip, monodepth2 ``gt_depths.npz``, the
legacy result / cache directories and ``zp.kitti_imu_to_velo_extra``; every entry of ``outputs/`` except this run's
directory (the frame list is read, and hashed into ``input_sha256.json``, before the guard starts).

Usage (mg-ff3d):
    python scripts/run_zp_infer.py --dataset ddad [--smoke]
    python scripts/run_zp_infer.py --dataset kitti [--smoke]

Output: outputs/<YYYYMMDD-HHMMSS>_zp_infer_<dataset>_dev[_smoke]/ manifest.json, config.yaml, run.log,
    input_sha256.json, windows.csv, windows/<group>/<t>.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.ddad_guard import ddad_guard_lists  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "zp_precheck.yaml"
FIELDS = ["group", "t", "frames", "variant", "seconds", "peak_mem_gb", "seconds_mvconf", "peak_mem_gb_mvconf",
          "scale", "conf_mean", "conf_min", "conf_max", "mv_conf_mean", "mv_conf_min", "depth_min", "depth_max",
          "feat_absmax", "nonfinite_depth_f32", "nonfinite_conf_f32", "nonfinite_depth_f16", "nonfinite_conf_f16",
          "nonfinite_mvconf_f16", "nonfinite_feat_f16", "mvconf_max_abs_diff_upstream",
          "orig_w", "orig_h", "rw", "rh", "ox", "oy", "out_w", "out_h"]


def fp16_stats(out: dict) -> dict:
    """float64 extremes of conf / depth / features and non-finite counts before and after the float16 cast
    (MapAnything conf = 1 + exp(x) and depth have no upper bound; float16 overflows above 65504)."""
    with np.errstate(over="ignore"):                       # the overflow is what is being counted
        return _fp16_stats(out)


def _fp16_stats(out: dict) -> dict:
    d = out["depth_z"].astype(np.float64)
    c = out["conf"].astype(np.float64)
    fin_c, fin_d = c[np.isfinite(c)], d[np.isfinite(d)]
    feats = out["features"]
    nan = float("nan")
    mv = out["mv_conf"].astype(np.float64)
    fin_m = mv[np.isfinite(mv)]
    return {"conf_mean": float(fin_c.mean()) if fin_c.size else nan,
            "conf_min": float(fin_c.min()) if fin_c.size else nan,
            "conf_max": float(fin_c.max()) if fin_c.size else nan,
            "mv_conf_mean": float(fin_m.mean()) if fin_m.size else nan,
            "mv_conf_min": float(fin_m.min()) if fin_m.size else nan,
            "depth_min": float(fin_d.min()) if fin_d.size else nan,
            "depth_max": float(fin_d.max()) if fin_d.size else nan,
            "feat_absmax": float(max(np.nanmax(np.abs(v.astype(np.float64))) for v in feats.values())),
            "nonfinite_depth_f32": int((~np.isfinite(d)).sum()), "nonfinite_conf_f32": int((~np.isfinite(c)).sum()),
            "nonfinite_depth_f16": int((~np.isfinite(out["depth_z"].astype(np.float16))).sum()),
            "nonfinite_conf_f16": int((~np.isfinite(out["conf"].astype(np.float16))).sum()),
            "nonfinite_mvconf_f16": int((~np.isfinite(out["mv_conf"].astype(np.float16))).sum()),
            "nonfinite_feat_f16": int(sum((~np.isfinite(v.astype(np.float16))).sum() for v in feats.values()))}


def guard_lists(paths: dict, run_dir: Path):
    """Forbidden (dirs, files) of the Zp method stage; the same lists for both datasets."""
    out_root = REPO / paths["outputs_root"]
    dirs, files = ddad_guard_lists(paths, out_root)
    dirs, files = list(dirs), list(files)
    kr = Path(paths["kitti_raw_root"])
    for date in sorted(kr.iterdir()) if kr.is_dir() else []:
        for drive in sorted(date.iterdir()) if date.is_dir() else []:
            if drive.is_dir():
                dirs += [drive / "velodyne_points", drive / "oxts"]
    leg = paths["legacy"]
    dirs += [Path(leg["cached_gt_depth"]), Path(leg["cached_relative_depth"]), Path(leg["reference_primary"])]
    dirs += [Path(x) for x in leg["reference_secondary"].values()]
    dirs += [Path(x) for x in leg["cached_dav2_metric"].values()]
    dirs += [Path(x) for x in paths.get("legacy_fm_predictions", {}).values()]
    files += [Path(paths["e2_0"]["kitti_depth_annotated_zip"]), Path(paths["monodepth2"]["eigen_gt_depths"])]
    files += [Path(x) for x in paths["zp"]["kitti_imu_to_velo_extra"].values()]
    keep = Path(run_dir).resolve()
    for p in sorted(out_root.iterdir()) if out_root.is_dir() else []:      # every other run under outputs/
        if p.resolve() != keep:
            (dirs if p.is_dir() else files).append(p)
    return [str(x) for x in dirs], [str(x) for x in files]


def eval_imported() -> bool:
    return any(m == "metric_grounding.eval" or m.startswith("metric_grounding.eval.") for m in sys.modules)


def frame_list(dataset: str, I: dict, paths: dict, hashes: dict) -> list:
    """[{group, frame, index, image, K}] in group / time order (K: original-image intrinsics). The SHA256 of every
    list / manifest file read is added to ``hashes``."""
    if dataset == "ddad":
        fdir = REPO / I["frames_run"]
        fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
        if fman["status"] != "completed" or fman["extra"]["frames_csv_sha256"] != sha256_file(fdir / "frames.csv"):
            raise SystemExit("DDAD frame list run incomplete or changed")
        for f in ("manifest.json", "frames.csv"):
            hashes[str(fdir / f)] = sha256_file(fdir / f)
        with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["role"] == "development"]
        rows.sort(key=lambda r: (r["scene"], int(r["time_rank"])))
        root = Path(paths["e3_ddad"]["ddad_root"])
        return [{"group": r["scene"], "frame": r["sample_idx"], "index": int(r["time_rank"]),
                 "image": root / r["image"], "K": {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}}
                for r in rows]
    from metric_grounding.data.kitti_calib import load_kitti_calib

    hashes[str(REPO / I["frames_file"])] = sha256_file(REPO / I["frames_file"])
    ids = [ln.strip() for ln in (REPO / I["frames_file"]).read_text().splitlines() if ln.strip()]
    ids.sort(key=lambda x: (x.split("/")[0], int(x.split("/")[1])))
    root, calib = Path(paths["kitti_raw_root"]), {}
    out = []
    for x in ids:
        drive, fr = x.split("/")
        date = drive[:10]
        if date not in calib:
            calib[date] = load_kitti_calib(root / date).intrinsics()
            for f in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
                hashes[str(root / date / f)] = sha256_file(root / date / f)
        out.append({"group": drive, "frame": fr, "index": int(fr),
                    "image": root / date / drive / "image_02" / "data" / f"{fr}.png", "K": calib[date]})
    return out


def windows(frames: list, n: int, stride: int) -> list:
    """[(group, [frame dicts, latest first])] for windows of n consecutive frame indices ending at t = n-1,
    n-1+stride, ... within each group (index positions in the sorted group list)."""
    out = []
    groups = list(dict.fromkeys(r["group"] for r in frames))
    for g in groups:
        fs = [r for r in frames if r["group"] == g]
        for t in range(n - 1, len(fs), stride):
            w = fs[t - n + 1:t + 1]
            idx = [r["index"] for r in w]
            if idx != list(range(idx[0], idx[0] + n)):
                continue
            out.append((g, w[::-1]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    I = C["inputs"][a.dataset]
    W, M = C["window"], C["model"]
    MV = (float(M["mv_conf"]["abs_thresh"]), float(M["mv_conf"]["rel_thresh"])) if M["mv_conf"]["enabled"] else None
    if MV is None:
        raise SystemExit("zp_precheck: mv_conf must be enabled (plan 2.2, conf baselines)")
    size = C["input"][a.dataset]
    inputs: dict = {}
    frames = frame_list(a.dataset, I, paths, inputs)
    if len(frames) != I["frames"]:
        raise SystemExit(f"{len(frames)} frames != {I['frames']}")
    wins = windows(frames, int(W["frames"]), int(W["stride"]))
    if a.smoke:
        g0 = wins[0][0]
        wins = [w for w in wins if w[0] == g0][:int(C["smoke"]["windows"])]
    name = f"zp_infer_{a.dataset}_dev" + ("_smoke" if a.smoke else "")
    weights_dir, hub_dir = REPO / M["weights_dir"], REPO / M["torch_hub_dir"]
    config = {"stage": "zp_infer", "dataset": a.dataset, "smoke": a.smoke, "windows": len(wins),
              "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
              "model": M, "window": W, "input": size, "features": C["features"], "seed": C["seed"]}
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    dump_yaml(config, run_dir / "config.yaml")
    log = logging.getLogger("zp_infer")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.info("== %s: %d frames, %d windows", name, len(frames), len(wins))

    import torch
    torch.manual_seed(int(C["seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from metric_grounding.models.fm_mapanything import MapAnythingWindow

    dirs, files = guard_lists(paths, run_dir)
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    status, manifest, n_done, ev = "failed", None, 0, eval_imported()
    csv_path = run_dir / "windows.csv"
    try:
        with guard:
            wfile = weights_dir / "model.safetensors"
            if sha256_file(wfile) != M["weights_sha256"]:
                raise RuntimeError("MapAnything weights SHA256 mismatch")
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO,
                                      checkpoints={"model.safetensors": wfile,
                                                   "config.json": weights_dir / "config.json"},
                                      seed=int(C["seed"]),
                                      frame_list=[f"{g}/{w[0]['frame']}" for g, w in wins])
            manifest.setdefault("extra", {})
            model = MapAnythingWindow(weights_dir, hub_dir, intermediate_layers=[
                x for x in C["features"]["info_sharing"] if x != "final"], amp_dtype=M["amp_dtype"],
                memory_efficient=bool(M["memory_efficient_inference"]), minibatch_size=M["minibatch_size"])
            manifest["extra"]["dinov2_hub_commit"] = model.dinov2_commit
            with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
                wr = csv.DictWriter(fcsv, fieldnames=FIELDS, lineterminator="\n")
                wr.writeheader()
                for g, w in wins:
                    imgs, ks, geo = [], [], None
                    for r in w:
                        if str(r["image"]) not in inputs:
                            inputs[str(r["image"])] = sha256_file(r["image"])
                        bgr = cv2.imread(str(r["image"]), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise RuntimeError(f"cannot read {r['image']}")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        gi = zc.crop_geometry(rgb.shape[1], rgb.shape[0], int(size["width"]), int(size["height"]))
                        if geo is None:
                            geo = gi
                        elif gi != geo:
                            raise RuntimeError(f"{g}: image size changes inside a window")
                        imgs.append(zc.crop_image(rgb, gi))
                        ks.append(zc.crop_intrinsics(r["K"], gi))
                    row = {"group": g, "t": w[0]["frame"], "frames": " ".join(r["frame"] for r in w),
                           "variant": "K", **{k: getattr(geo, k) for k in ("rw", "rh", "ox", "oy", "out_w", "out_h")},
                           "orig_w": geo.w, "orig_h": geo.h}
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model.run(imgs, ks, mv_conf_thresh=MV)
                    torch.cuda.synchronize()
                    row["seconds"] = round(time.perf_counter() - t0, 3)
                    row["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
                    row["scale"] = out["metric_scaling_factor"]
                    row.update(fp16_stats(out))
                    if a.smoke:
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        up = model.run(imgs, ks, use_multiview_confidence=True, mv_conf_thresh=None)
                        torch.cuda.synchronize()
                        row["seconds_mvconf"] = round(time.perf_counter() - t0, 3)
                        row["peak_mem_gb_mvconf"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
                        # the upstream path replaces conf by the multi-view confidence: must equal our mv_conf
                        row["mvconf_max_abs_diff_upstream"] = float(np.max(np.abs(
                            up["conf"].astype(np.float64) - out["mv_conf"].astype(np.float64))))
                    (run_dir / "windows" / g).mkdir(parents=True, exist_ok=True)
                    kin = np.array([[k["fx"], k["fy"], k["cx"], k["cy"]] for k in ks], dtype=np.float64)
                    np.savez(run_dir / "windows" / g / f"{w[0]['frame']}.npz",
                             frames=np.array([r["frame"] for r in w]),
                             depth_z=out["depth_z"].astype(np.float16), conf=out["conf"].astype(np.float16),
                             mv_conf=out["mv_conf"].astype(np.float16),
                             nonamb=out["non_ambiguous_mask"], cam2world=out["cam2world"],
                             camera_poses=out["camera_poses"], intr_pred=out["intrinsics_pred"], intr_in=kin,
                             scale=np.array(out["metric_scaling_factor"]),
                             **{f"f_{k}": v.astype(np.float16) for k, v in out["features"].items()})
                    wr.writerow(row)
                    fcsv.flush()
                    n_done += 1
                    if n_done % 50 == 0 or a.smoke:
                        log.info("%s/%s: %.2f s, %.2f GB, scale %.4f (%d / %d)", g, w[0]["frame"], row["seconds"],
                                 row["peak_mem_gb"], row["scale"], n_done, len(wins))
            if guard.blocked or eval_imported():
                raise RuntimeError(f"guard: blocked={guard.blocked[:3]} eval_imported={eval_imported()}")
        status = "completed"
    except Exception:
        log.exception("Zp inference failed")
        raise
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        if manifest is not None:
            ev = ev or eval_imported()
            manifest["extra"].update({"windows_done": n_done,
                                      "gt_guard": {"blocked_open_attempts": list(guard.blocked),
                                                   "eval_package_imported": ev,
                                                   "n_forbidden_dirs": len(dirs), "n_forbidden_files": len(files)}})
            if status == "completed":
                manifest["extra"]["windows_csv_sha256"] = sha256_file(csv_path)
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d windows; %s", name, status, n_done, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
