"""alpha'-0 method stage 1a: TwinLiteNet++ road masks for AV2 and vKITTI2 frames (GPU, GT guard).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Section 5.3 and smoke check 6.3 (a). Same network, weights and post-processing
as the KITTI protocol (``iet_kitti_v1`` segmentation block: 640 x 360 input). AV2 images are undistorted first
(``data/av2_sensor.undistort``, same K) and segmented in one of two modes:
- ``full``: the whole portrait 1550 x 2048 image is resized to 640 x 360 (aspect squeezed);
- ``bottom``: the bottom 16:9 band (1550 x 872, rows 1176-2047) is segmented and pasted back; rows above are not road.
Output ``masks/<group>/<frame>.npz`` (road_bits, shape) on the (undistorted) original grid, ``per_frame.csv``,
overlays.

Usage (mg-ff3d):
    python scripts/run_alpha0_masks.py --rig av2 --frames-run outputs/<run> [--mode full|bottom] [--smoke]
    python scripts/run_alpha0_masks.py --rig vkitti2 --frames-run outputs/<run> [--smoke]
"""

from __future__ import annotations

import argparse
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
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"
SEED = 0


def bottom_band(h: int, w: int):
    """Rows of the bottom 16:9 band of a portrait image."""
    bh = int(round(w * 9 / 16))
    return max(0, h - bh), h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", required=True, choices=["av2", "vkitti2"])
    ap.add_argument("--frames-run", required=True)
    ap.add_argument("--mode", default=None, choices=["full", "bottom"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overlays", type=int, default=12)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    mode = a.mode or (C["method"]["av2_mask_mode"] if a.rig == "av2" else "full")
    fr_run = (REPO / a.frames_run).resolve()
    inputs = {}
    consume(fr_run, [f"frames_{a.rig}.csv"], inputs)
    frames = rigs.table_frames(a.rig, C, paths, fr_run, None, inputs)
    if a.smoke:
        n = int(C["smoke"]["av2_logs" if a.rig == "av2" else "vkitti2_scene_variants"])
        frames = rigs.smoke_subset(frames, n)
    seg = load_yaml(REPO / C["method"]["segmentation_protocol"])["segmentation"]
    name = f"alpha0_masks_{a.rig}_{mode}" + ("_smoke" if a.smoke else "")
    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, name)
    log = setup_log(run_dir, name)
    cfg = {"stage": "alpha0_masks", "rig": a.rig, "mode": mode, "smoke": a.smoke, "frames_run": str(fr_run),
           "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "segmentation": seg,
           "groups": list(dict.fromkeys(r["group"] for r in frames)), "frames": len(frames)}
    dump_yaml(cfg, run_dir / "config.yaml")
    dirs, files = alpha0_guard_lists(paths, out_root, [run_dir, fr_run])
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    w = {"road": paths["weights"]["twinlitenetpp_road"], "lane": paths["weights"]["twinlitenetpp_lane"]}
    manifest, status, rows, t0 = None, "failed", [], time.perf_counter()
    try:
        with guard:
            for role, p in w.items():
                if sha256_file(p) != seg["checkpoints_sha256"][role]:
                    raise RuntimeError(f"{role} checkpoint hash mismatch")
            from metric_grounding.models.segmentation import TwinLiteSegmenter, set_deterministic
            set_deterministic(SEED)
            segm = TwinLiteSegmenter(w["road"], w["lane"], seg, device="cuda")
            manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO,
                                      checkpoints={"twinlitenetpp_road": w["road"], "twinlitenetpp_lane": w["lane"]},
                                      seed=SEED, frame_list=[f"{r['group']}/{r['frame']}" for r in frames])
            rng = np.random.default_rng(SEED)
            show = set(rng.choice(len(frames), size=min(a.overlays, len(frames)), replace=False).tolist())
            (run_dir / "overlays").mkdir()
            maps = {}
            for i, r in enumerate(frames):
                t1 = time.perf_counter()
                inputs[str(r["image"])] = sha256_file(r["image"])
                bgr = cv2.imread(str(r["image"]), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"cannot read {r['image']}")
                if r["undistort"] is not None:
                    if r["group"] not in maps:
                        maps[r["group"]] = av.undistort_maps(rigs.undistort_calib(r))
                    bgr = av.undistort(bgr, maps[r["group"]])
                h, wd = bgr.shape[:2]
                if mode == "bottom":
                    y0, y1 = bottom_band(h, wd)
                    road = np.zeros((h, wd), np.uint8)
                    road[y0:y1], _, _ = segm(np.ascontiguousarray(bgr[y0:y1]))
                else:
                    road, _, _ = segm(bgr)
                (run_dir / "masks" / r["group"]).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(run_dir / "masks" / r["group"] / f"{r['frame']}.npz",
                                    road_bits=np.packbits(road.reshape(-1) > 0), shape=np.array(road.shape, np.int32))
                ys = np.nonzero(road.any(axis=1))[0]
                rows.append({"group": r["group"], "frame": r["frame"], "road_frac": float((road > 0).mean()),
                             "road_top_row": int(ys.min()) if ys.size else "", "seconds": round(time.perf_counter() - t1, 4)})
                if i in show:
                    ov = bgr.copy()
                    ov[road > 0] = (0.5 * ov[road > 0] + np.array([0, 127, 0])).astype(np.uint8)
                    s = 900 / max(h, wd)
                    cv2.imwrite(str(run_dir / "overlays" / f"{r['group']}_{r['frame']}.jpg"),
                                cv2.resize(ov, (int(wd * s), int(h * s))), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if (i + 1) % 1000 == 0:
                    log.info("%d / %d", i + 1, len(frames))
            if guard.blocked or eval_imported():
                raise RuntimeError(f"guard: blocked={guard.blocked[:3]}")
        write_csv(run_dir / "per_frame.csv", rows)
        status = "completed"
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED)
        import json
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"frames_done": len(rows), "wall_seconds": round(time.perf_counter() - t0, 1),
                             "gt_guard": {"blocked_open_attempts": list(guard.blocked)},
                             **({"per_frame_csv_sha256": sha256_file(run_dir / "per_frame.csv")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d frames; %s", name, status, len(rows), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
