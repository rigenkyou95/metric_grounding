"""alpha'-0 method stage 1b: MapAnything (Apache) single view +K, token / depth / conf cache (GPU, GT guard).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Section 2.1. Same model, crop and settings as the alpha' pre-check
(D-A33.2); AV2 images are undistorted to a pinhole image with the same K before the crop. One run per rig.
Per group (drive / scene / log / scene_variant):
- ``tokens/<group>.npy``: (n, h_t, w_t, 1536) float16, last information-sharing block, view 0 (memory-mapped);
- ``maps/<group>.npz``: depth_z, conf (n, H_c, W_c) float16; nonamb (packed bits, n x H_c x W_c); scale (n);
  intr_in (n, 4) crop intrinsics; geo (8) crop geometry; frame (n) keys.
``frames.csv``: one row per frame (timing, peak GPU memory, scale, ranges).

Usage (mg-ff3d):
    python scripts/run_alpha0_cache.py --rig kitti|ddad [--smoke]
    python scripts/run_alpha0_cache.py --rig av2|vkitti2 --frames-run outputs/<run> [--smoke]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.alpha0 import rigs  # noqa: E402
from metric_grounding.alpha0.common import consume, eval_imported, setup_log, write_csv  # noqa: E402
from metric_grounding.data import av2_sensor as av  # noqa: E402
from metric_grounding.data.alpha0_guard import alpha0_guard_lists  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"
MARGIN = 20 * 2 ** 30


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", required=True, choices=list(rigs.RIGS))
    ap.add_argument("--frames-run", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--groups", nargs="*", default=None, help="smoke: explicit groups")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    M, size = C["model"], C["input"][a.rig]
    inputs, keep = {}, []
    fr_run = (REPO / a.frames_run).resolve() if a.frames_run else None
    if fr_run is not None:
        consume(fr_run, [], inputs)
        keep.append(fr_run)
    frames = rigs.frames_for(a.rig, C, paths, REPO, inputs, fr_run)
    if a.rig == "kitti":
        keep += [(REPO / p).resolve() for p in C["rigs"]["kitti"]["seq_inputs"].values()]
    if a.rig == "ddad":
        keep += [(REPO / C["rigs"]["ddad"][k]).resolve() for k in ("frames_run", "road_masks")]
    if a.smoke or a.groups:
        n = int(C["smoke"].get({"kitti": "kitti_drives", "ddad": "ddad_scenes", "av2": "av2_logs",
                                "vkitti2": "vkitti2_scene_variants"}[a.rig]))
        frames = rigs.smoke_subset(frames, n, a.groups)
    groups = list(dict.fromkeys(r["group"] for r in frames))
    name = f"alpha0_cache_{a.rig}" + ("_smoke" if a.smoke else "")
    out_root = REPO / paths["outputs_root"]
    pt = int(M["patch_px"])
    tok_bytes = (int(size["width"]) // pt) * (int(size["height"]) // pt) * int(M["token_dim"]) * 2
    need = len(frames) * (tok_bytes + int(size["width"]) * int(size["height"]) * 5) + MARGIN
    free = shutil.disk_usage(out_root).free
    if free < need:
        raise SystemExit(f"not enough disk: {free / 2 ** 30:.1f} GiB free, {need / 2 ** 30:.1f} needed")
    run_dir = make_run_dir(out_root, name)
    log = setup_log(run_dir, name)
    cfg = {"stage": "alpha0_cache", "rig": a.rig, "smoke": a.smoke, "frames": len(frames), "groups": groups,
           "frames_run": str(fr_run) if fr_run else "", "config_file": CONFIG,
           "config_sha256": sha256_file(REPO / CONFIG), "model": M, "input": size, "seed": C["seed"]}
    dump_yaml(cfg, run_dir / "config.yaml")
    log.info("== %s: %d frames, %d groups, %.1f GiB free, %.1f GiB needed", name, len(frames), len(groups),
             free / 2 ** 30, need / 2 ** 30)
    import torch
    torch.manual_seed(int(C["seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from metric_grounding.models.fm_mapanything_tokens import MapAnythingTokens

    dirs, files = alpha0_guard_lists(paths, out_root, [run_dir, *keep])
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    weights_dir, hub_dir = REPO / M["weights_dir"], REPO / M["torch_hub_dir"]
    manifest, status, rows, t_start = None, "failed", [], time.perf_counter()
    try:
        with guard:
            wfile = weights_dir / "model.safetensors"
            if sha256_file(wfile) != M["weights_sha256"]:
                raise RuntimeError("MapAnything weights SHA256 mismatch")
            manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO,
                                      checkpoints={"model.safetensors": wfile, "config.json": weights_dir / "config.json"},
                                      seed=int(C["seed"]), frame_list=[f"{r['group']}/{r['frame']}" for r in frames])
            manifest.setdefault("extra", {})
            model = MapAnythingTokens(weights_dir, hub_dir, intermediate_layers=list(M["intermediate_layers"]),
                                      amp_dtype=M["amp_dtype"], memory_efficient=bool(M["memory_efficient_inference"]),
                                      minibatch_size=M["minibatch_size"])
            manifest["extra"]["dinov2_hub_commit"] = model.dinov2_commit
            (run_dir / "tokens").mkdir()
            (run_dir / "maps").mkdir()
            for g in groups:
                gfr = sorted((r for r in frames if r["group"] == g), key=lambda r: r["index"])
                maps, tok, acc = None, None, {k: [] for k in ("depth_z", "conf", "nonamb", "scale", "intr_in")}
                geo0 = None
                for j, r in enumerate(gfr):
                    t0 = time.perf_counter()
                    inputs[str(r["image"])] = sha256_file(r["image"])
                    bgr = cv2.imread(str(r["image"]), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"cannot read {r['image']}")
                    if r["undistort"] is not None:
                        if maps is None:
                            maps = av.undistort_maps(rigs.undistort_calib(r))
                        bgr = av.undistort(bgr, maps)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    geo = zc.crop_geometry(rgb.shape[1], rgb.shape[0], int(size["width"]), int(size["height"]))
                    if geo0 is None:
                        geo0 = geo
                    elif geo != geo0:
                        raise RuntimeError(f"{g}: image size changes within the group")
                    k = zc.crop_intrinsics(r["K"], geo)
                    t_load = time.perf_counter() - t0
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    out = model.run_tokens(zc.crop_image(rgb, geo), k)
                    torch.cuda.synchronize()
                    t_gpu = time.perf_counter() - t1
                    if tok is None:
                        tok = np.lib.format.open_memmap(run_dir / "tokens" / f"{g}.npy", mode="w+", dtype=np.float16,
                                                        shape=(len(gfr), *out["tokens"].shape))
                    tok[j] = out["tokens"]
                    d = out["depth_z"][0]
                    acc["depth_z"].append(d.astype(np.float16))
                    acc["conf"].append(out["conf"][0].astype(np.float16))
                    acc["nonamb"].append(out["non_ambiguous_mask"][0])
                    acc["scale"].append(out["metric_scaling_factor"])
                    acc["intr_in"].append([k["fx"], k["fy"], k["cx"], k["cy"]])
                    fd = d[np.isfinite(d)]
                    rows.append({"rig": a.rig, "group": g, "frame": r["frame"], "split": r["split"],
                                 "seconds_load": round(t_load, 4), "seconds_gpu": round(t_gpu, 4),
                                 "seconds_total": round(time.perf_counter() - t0, 4),
                                 "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                                 "scale": out["metric_scaling_factor"],
                                 "depth_median": float(np.median(fd)) if fd.size else float("nan"),
                                 "nonfinite_depth": int((~np.isfinite(d)).sum()),
                                 "tok_h": out["tokens"].shape[0], "tok_w": out["tokens"].shape[1]})
                tok.flush()
                del tok
                np.savez(run_dir / "maps" / f"{g}.npz", depth_z=np.stack(acc["depth_z"]), conf=np.stack(acc["conf"]),
                         nonamb=np.packbits(np.stack(acc["nonamb"]).reshape(-1)),
                         nonamb_shape=np.array([len(gfr), *acc["nonamb"][0].shape]),
                         scale=np.array(acc["scale"]), intr_in=np.array(acc["intr_in"]),
                         geo=np.array([geo0.w, geo0.h, geo0.rw, geo0.rh, geo0.ox, geo0.oy, geo0.out_w, geo0.out_h]),
                         frame=np.array([r["frame"] for r in gfr]))
                log.info("%s: %d frames (%d / %d)", g, len(gfr), len(rows), len(frames))
            if guard.blocked or eval_imported():
                raise RuntimeError(f"guard: blocked={guard.blocked[:3]} eval={eval_imported()}")
        write_csv(run_dir / "frames.csv", rows)
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        if manifest is not None:
            manifest["extra"].update({"frames_done": len(rows), "wall_seconds": round(time.perf_counter() - t_start, 1),
                                      "gt_guard": {"blocked_open_attempts": list(guard.blocked),
                                                   "eval_package_imported": eval_imported()}})
            if status == "completed":
                manifest["extra"]["frames_csv_sha256"] = sha256_file(run_dir / "frames.csv")
                manifest["extra"]["frame_ids_sha256"] = sha256_lines([f"{r['group']}/{r['frame']}" for r in rows])
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d frames; %s", name, status, len(rows), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
