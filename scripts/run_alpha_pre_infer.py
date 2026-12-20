"""alpha' pre-check method stage 1: MapAnything (Apache) single-view inference, +K (GT guard, GPU).

Plan ``docs/alpha/alpha_precheck_plan.md`` v2 Section 2, config ``configs/experiments/alpha_pre_v1.yaml``, wrapper
``models/fm_mapanything.py`` (one view per forward pass), crop ``geometry/zp_crop.py``. One run per dataset.
KITTI: the 7 development drives and the 28 retired Eigen-test drives (D-A31.5), all frames.

Per frame ``frames/<group>/<frame>.npz``: ``depth_z`` and learned ``conf`` (float16, crop resolution), ``nonamb``
(np.packbits of the non-ambiguous mask, with ``shape``), ``scale`` (metric_scaling_factor), ``intr_in`` (fx, fy,
cx, cy of the crop) and ``intr_pred`` (3x3), crop geometry ``geo`` (w, h, rw, rh, ox, oy, out_w, out_h).
``frames.csv``: one row per frame (timing, peak GPU memory, scale, depth / conf ranges, non-finite counts).

Everything after the frame list runs inside a GroundTruthGuard with the strict Zp lists (``data/zp_guard.py``);
only this run's directory is exempt (the frame lists are read and hashed before the guard starts).

Usage (mg-ff3d):
    python scripts/run_alpha_pre_infer.py --dataset ddad [--smoke]
    python scripts/run_alpha_pre_infer.py --dataset kitti [--smoke]

Output: outputs/<YYYYMMDD-HHMMSS>_alpha_pre_infer_<dataset>[_smoke]/ manifest.json, config.yaml, run.log,
    input_sha256.json, frames.csv, frames/<group>/<frame>.npz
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.zp_guard import zp_guard_lists  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "alpha_pre_v1.yaml"
FIELDS = ["group", "frame", "split", "seconds", "peak_mem_gb", "scale", "depth_min", "depth_median", "depth_max",
          "conf_min", "conf_max", "nonfinite_depth_f32", "nonfinite_depth_f16", "nonfinite_conf_f16", "nonamb_frac",
          "fx_in", "fx_pred", "orig_w", "orig_h", "rw", "rh", "ox", "oy", "out_w", "out_h"]
BYTES_PER_PIXEL = 5          # depth fp16 + conf fp16 + packed mask, for the disk check
MARGIN_BYTES = 20 * 2 ** 30


def frame_list(dataset: str, C: dict, paths: dict, hashes: dict) -> list:
    """[{group, frame, index, split, image, K}] in group / time order; SHA256 of every list file read."""
    I = C["inputs"][dataset]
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
        out = [{"group": r["scene"], "frame": f"{int(r['sample_idx']):04d}", "index": int(r["time_rank"]),
                "split": "dev", "image": root / r["image"], "K": {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}}
               for r in rows]
        if len(out) != int(I["frames"]) or len({r["group"] for r in out}) != int(I["scenes"]):
            raise SystemExit("unexpected DDAD development frames / scenes")
        return out
    from metric_grounding.data.kitti_calib import load_kitti_calib

    root, calib, out = Path(paths["kitti_raw_root"]), {}, []
    for split in ("dev", "retired"):
        sdir = REPO / I["seq_inputs"][split]
        fman = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
        if fman["status"] != "completed":
            raise SystemExit(f"{sdir}: not completed")
        ff = sdir / "frames.txt"
        hashes[str(ff)] = sha256_file(ff)
        hashes[str(sdir / "manifest.json")] = sha256_file(sdir / "manifest.json")
        ids = [ln.strip() for ln in ff.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(ids) != int(I["frames"][split]):
            raise SystemExit(f"{ff}: {len(ids)} frames, expected {I['frames'][split]}")
        ids.sort(key=lambda x: (x.split("/")[0], int(x.split("/")[1])))
        for x in ids:
            drive, fr = x.split("/")
            date = drive[:10]
            if date not in calib:
                calib[date] = load_kitti_calib(root / date).intrinsics()
                for f in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
                    hashes[str(root / date / f)] = sha256_file(root / date / f)
            out.append({"group": drive, "frame": fr, "index": int(fr), "split": split,
                        "image": root / date / drive / "image_02" / "data" / f"{fr}.png", "K": calib[date]})
    if len({r["group"] for r in out}) != len({(r["group"], r["split"]) for r in out}):
        raise SystemExit("a KITTI drive appears in both the dev and the retired list")
    return out


def stats(out: dict) -> dict:
    d = out["depth_z"][0].astype(np.float64)
    c = out["conf"][0].astype(np.float64)
    fd, fc = d[np.isfinite(d)], c[np.isfinite(c)]
    nan = float("nan")
    with np.errstate(over="ignore"):
        return {"depth_min": float(fd.min()) if fd.size else nan,
                "depth_median": float(np.median(fd)) if fd.size else nan,
                "depth_max": float(fd.max()) if fd.size else nan,
                "conf_min": float(fc.min()) if fc.size else nan, "conf_max": float(fc.max()) if fc.size else nan,
                "nonfinite_depth_f32": int((~np.isfinite(d)).sum()),
                "nonfinite_depth_f16": int((~np.isfinite(out["depth_z"][0].astype(np.float16))).sum()),
                "nonfinite_conf_f16": int((~np.isfinite(out["conf"][0].astype(np.float16))).sum()),
                "nonamb_frac": float(out["non_ambiguous_mask"][0].mean())}


def eval_imported() -> bool:
    return any(m == "metric_grounding.eval" or m.startswith("metric_grounding.eval.") for m in sys.modules)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--smoke", action="store_true", help="first scene / first dev drive only")
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    M, size = C["model"], C["input"][a.dataset]
    if int(M["views"]) != 1 or M["intrinsics"] != "K":
        raise SystemExit("alpha_pre_v1: single view with +K only")
    inputs: dict = {}
    frames = frame_list(a.dataset, C, paths, inputs)
    if a.smoke:
        n = int(C["smoke"]["ddad_scenes" if a.dataset == "ddad" else "kitti_drives"])
        keep = list(dict.fromkeys(r["group"] for r in frames))[:n]
        frames = [r for r in frames if r["group"] in keep]
    name = f"alpha_pre_infer_{a.dataset}" + ("_smoke" if a.smoke else "")
    out_root = REPO / paths["outputs_root"]
    need = len(frames) * int(size["width"]) * int(size["height"]) * BYTES_PER_PIXEL + MARGIN_BYTES
    free = shutil.disk_usage(out_root).free
    if free < need:
        raise SystemExit(f"not enough free disk space: {free / 2 ** 30:.1f} GiB free, {need / 2 ** 30:.1f} needed")
    weights_dir, hub_dir = REPO / M["weights_dir"], REPO / M["torch_hub_dir"]
    config = {"stage": "alpha_pre_infer", "dataset": a.dataset, "smoke": a.smoke, "frames": len(frames),
              "groups": list(dict.fromkeys(r["group"] for r in frames)),
              "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
              "model": M, "input": size, "seed": C["seed"]}
    run_dir = make_run_dir(out_root, name)
    dump_yaml(config, run_dir / "config.yaml")
    log = logging.getLogger("alpha_pre_infer")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.info("== %s: %d frames, %d groups; %.1f GiB free", name, len(frames), len(config["groups"]),
             free / 2 ** 30)

    import torch
    torch.manual_seed(int(C["seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from metric_grounding.models.fm_mapanything import MapAnythingWindow

    dirs, files = zp_guard_lists(paths, out_root, [run_dir])
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    status, manifest, n_done, ev = "failed", None, 0, eval_imported()
    csv_path = run_dir / "frames.csv"
    t_start = time.perf_counter()
    try:
        with guard:
            wfile = weights_dir / "model.safetensors"
            if sha256_file(wfile) != M["weights_sha256"]:
                raise RuntimeError("MapAnything weights SHA256 mismatch")
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO,
                                      checkpoints={"model.safetensors": wfile,
                                                   "config.json": weights_dir / "config.json"},
                                      seed=int(C["seed"]), frame_list=[f"{r['group']}/{r['frame']}" for r in frames])
            manifest.setdefault("extra", {})
            model = MapAnythingWindow(weights_dir, hub_dir, intermediate_layers=list(M["intermediate_layers"]),
                                      amp_dtype=M["amp_dtype"], memory_efficient=bool(M["memory_efficient_inference"]),
                                      minibatch_size=M["minibatch_size"])
            manifest["extra"]["dinov2_hub_commit"] = model.dinov2_commit
            with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
                wr = csv.DictWriter(fcsv, fieldnames=FIELDS, lineterminator="\n")
                wr.writeheader()
                for r in frames:
                    inputs[str(r["image"])] = sha256_file(r["image"])
                    bgr = cv2.imread(str(r["image"]), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"cannot read {r['image']}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    geo = zc.crop_geometry(rgb.shape[1], rgb.shape[0], int(size["width"]), int(size["height"]))
                    k = zc.crop_intrinsics(r["K"], geo)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model.run([zc.crop_image(rgb, geo)], [k], mv_conf_thresh=None)
                    torch.cuda.synchronize()
                    row = {"group": r["group"], "frame": r["frame"], "split": r["split"],
                           "seconds": round(time.perf_counter() - t0, 4),
                           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                           "scale": out["metric_scaling_factor"], "fx_in": k["fx"],
                           "fx_pred": float(out["intrinsics_pred"][0][0, 0]),
                           "orig_w": geo.w, "orig_h": geo.h,
                           **{f: getattr(geo, f) for f in ("rw", "rh", "ox", "oy", "out_w", "out_h")}}
                    row.update(stats(out))
                    (run_dir / "frames" / r["group"]).mkdir(parents=True, exist_ok=True)
                    nonamb = out["non_ambiguous_mask"][0]
                    np.savez(run_dir / "frames" / r["group"] / f"{r['frame']}.npz",
                             depth_z=out["depth_z"][0].astype(np.float16), conf=out["conf"][0].astype(np.float16),
                             nonamb=np.packbits(nonamb.ravel()), nonamb_shape=np.array(nonamb.shape),
                             scale=np.array(out["metric_scaling_factor"]),
                             intr_in=np.array([k["fx"], k["fy"], k["cx"], k["cy"]], dtype=np.float64),
                             intr_pred=out["intrinsics_pred"][0].astype(np.float64),
                             geo=np.array([geo.w, geo.h, geo.rw, geo.rh, geo.ox, geo.oy, geo.out_w, geo.out_h]))
                    wr.writerow(row)
                    n_done += 1
                    if n_done % 500 == 0 or (a.smoke and n_done <= 3):
                        fcsv.flush()
                        log.info("%s/%s: %.3f s, %.2f GB, scale %.4f (%d / %d)", r["group"], r["frame"],
                                 row["seconds"], row["peak_mem_gb"], row["scale"], n_done, len(frames))
            if guard.blocked or eval_imported():
                raise RuntimeError(f"guard: blocked={guard.blocked[:3]} eval_imported={eval_imported()}")
        status = "completed"
    except Exception:
        log.exception("alpha pre-check inference failed")
        raise
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        if manifest is not None:
            ev = ev or eval_imported()
            manifest["extra"].update({"frames_done": n_done, "wall_seconds": round(time.perf_counter() - t_start, 1),
                                      "gt_guard": {"blocked_open_attempts": list(guard.blocked),
                                                   "eval_package_imported": ev,
                                                   "n_forbidden_dirs": len(dirs), "n_forbidden_files": len(files)}})
            if status == "completed":
                manifest["extra"]["frames_csv_sha256"] = sha256_file(csv_path)
                manifest["extra"]["frame_ids_sha256"] = sha256_lines([f"{r['group']}/{r['frame']}" for r in frames])
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d frames; %s", name, status, n_done, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
