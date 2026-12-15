"""P1c: frozen UniDepthV2 decoder features on all development frames (method side, no ground truth).

Plan ``docs/p1/p1bc_plan.md`` 3.1, config ``configs/experiments/p1c_probe.yaml``. One run per dataset (DDAD dev 6,350
frames for training, KITTI dev 3,193 frames for the verdict), both UniDepthV2 variants (RGB only, +K) with the default
resolution bounds, as the stored E3 (DDAD) and E1 (KITTI) depth runs. Per frame and variant:
- T0: the depth of the same forward pass must equal the stored depth byte for byte (DDAD: float16 cast against the E3
  npz ``depth``; KITTI: float32 against the E1 npy). Any mismatch stops the run (status failed) and logs the largest
  difference; no tolerance.
- ``depth_features`` (C, h, w) pooled over the cells whose centre lies in the unpadded image
  (``verify.probe_features.pool_valid``): [mean, std], 2C float32. No spatial map is stored.
Output per scene / drive and variant: ``<variant>/<scene>.npz`` (``features`` (n, 2C), ``frames``), written when the
scene is finished; ``per_frame.csv`` (geometry, feature grid, valid cells, timing). ``--resume`` continues after the
last finished scene.

Everything runs under the GroundTruthGuard of P1b-lite (DDAD E3 + P1 and KITTI R2 lists, R1 / P1 analysis runs) plus
every P1c analysis run.

Usage (mg-fm):
    python scripts/run_p1c_features.py --dataset ddad
    python scripts/run_p1c_features.py --dataset kitti
    ... --resume outputs/<run>

Output: outputs/<YYYYMMDD-HHMMSS>_p1c_features_<dataset>_dev/ manifest.json, config.yaml, run.log, per_frame.csv,
    input_sha256.json, segments.json, <variant>/<scene>.npz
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

import run_p1b_zoom_inference as p1b  # noqa: E402  (guard lists, byte comparison)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.probe_features import pool_valid, valid_cells  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "p1c_probe.yaml"
SEED = 0
MODEL = "unidepth_v2_vitl"
GUARD_EXTRA = ("*_p1c_analysis*",)
FIELDS = ["scene", "frame", "variant", "seconds", "depth_identical", "C", "grid_h", "grid_w", "valid_rows",
          "valid_cols", "n_cells", "H", "W", "padded_H", "padded_W", "pad_top", "pad_left"]


def build_guard(paths: dict) -> GroundTruthGuard:
    g = p1b.build_guard(paths, p1b._load("e3inf", "run_e3_ddad_inference.py"),
                        p1b._load("r2inf", "run_r2_kitti_inference.py"))
    out = REPO / paths["outputs_root"]
    extra = [p for pat in GUARD_EXTRA for p in out.glob(pat) if p.is_dir()]
    return GroundTruthGuard(forbidden_dirs=list(g.forbidden_dirs) + extra, forbidden_files=list(g.forbidden_files))


def frame_list(dataset: str, F: dict) -> list:
    """[{scene, frame, image, K}] in scene / time order."""
    if dataset == "ddad":
        fdir = REPO / F["frames_run"]
        fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
        if fman["status"] != "completed" or fman["extra"]["frames_csv_sha256"] != sha256_file(fdir / "frames.csv"):
            raise SystemExit("DDAD frame list run incomplete or changed")
        with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["role"] == "development"]
        rows.sort(key=lambda r: (r["scene"], int(r["time_rank"])))
        return [{"scene": r["scene"], "frame": r["sample_idx"], "image": r["image"],
                 "K": {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}} for r in rows]
    ids = [ln.strip() for ln in (REPO / F["frames_file"]).read_text().splitlines() if ln.strip()]
    ids.sort(key=lambda x: (x.split("/")[0], int(x.split("/")[1])))
    return [{"scene": x.split("/")[0], "frame": x.split("/")[1]} for x in ids]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--limit-scenes", type=int, default=0, help="first N scenes only (smoke test)")
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    F = C["features"][a.dataset]
    variants = list(C["features"]["variants"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    frames = frame_list(a.dataset, F)
    if len(frames) != F["frames"]:
        raise SystemExit(f"{len(frames)} frames != {F['frames']}")
    scenes = list(dict.fromkeys(r["scene"] for r in frames))
    if a.limit_scenes:
        scenes = scenes[:a.limit_scenes]
        frames = [r for r in frames if r["scene"] in set(scenes)]
    for v in variants:
        man = json.loads((REPO / F["depth_runs"][v] / "manifest.json").read_text(encoding="utf-8"))
        if man["status"] != "completed":
            raise SystemExit(f"{v}: stored depth run is not completed")

    name = f"p1c_features_{a.dataset}_dev"
    config = {"stage": "p1c_features", "dataset": a.dataset, "model": MODEL, "variants": variants,
              "resolution_level": None, "features": F, "frames": len(frames), "limit_scenes": a.limit_scenes,
              "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG), "seed": SEED,
              "feature_layer": "decoder depth_layer proj_latents_16 (out['depth_features'])",
              "pooling": "mean and std over cells with centre in the unpadded image, float32"}
    if a.resume:
        run_dir = Path(a.resume).resolve()
        if (run_dir / "manifest.json").exists():
            raise SystemExit("run already finished")
        old = load_yaml(run_dir / "config.yaml")
        if {k: old.get(k) for k in config} != config:
            raise SystemExit("config differs from the run being resumed")
    else:
        run_dir = make_run_dir(REPO / paths["outputs_root"], name)
        dump_yaml(config, run_dir / "config.yaml")
    log = logging.getLogger("p1c_features")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    csv_path, inp_path, seg_path = run_dir / "per_frame.csv", run_dir / "input_sha256.json", run_dir / "segments.json"
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            done = {r["scene"] for r in csv.DictReader(f)}
    inputs = json.loads(inp_path.read_text(encoding="utf-8")) if inp_path.exists() else {}
    segments = json.loads(seg_path.read_text()) if seg_path.exists() else []
    segments.append({"start": time.strftime("%Y-%m-%dT%H:%M:%S"), "scenes_done": len(done)})
    seg_path.write_text(json.dumps(segments, indent=1))
    log.info("== %s: %d frames in %d scenes, %d scenes done", name, len(frames), len(scenes), len(done))

    import torch
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from metric_grounding.models.fm_unidepth_feat import UniDepthV2Features
    e3 = p1b._load("e3inf", "run_e3_ddad_inference.py")
    protocol = load_yaml(REPO / e3.PROTOCOL)
    weights = REPO / paths["fm_weights"][MODEL]
    guard = build_guard(paths)
    ddad_root, kitti_root = Path(paths["e3_ddad"]["ddad_root"]), Path(paths["kitti_raw_root"])
    status, manifest, n_new, calib = "failed", None, 0, {}
    try:
        with guard:
            ckpts = e3.verify_weights(weights, protocol["models"]["list"][MODEL]["sha256"])
            model = UniDepthV2Features(weights)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO,
                                      checkpoints=ckpts, seed=SEED,
                                      frame_list=[f"{r['scene']}/{r['frame']}" for r in frames])
            new_file = not csv_path.exists()
            with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
                w = csv.DictWriter(fcsv, fieldnames=FIELDS, lineterminator="\n")
                if new_file:
                    w.writeheader()
                for sc in scenes:
                    if sc in done:
                        continue
                    feats = {v: [] for v in variants}
                    rows, ids = [], []
                    for r in (x for x in frames if x["scene"] == sc):
                        if a.dataset == "ddad":
                            img_path = ddad_root / r["image"]
                        else:
                            date = sc[:10]
                            img_path = kitti_root / date / sc / "image_02" / "data" / f"{r['frame']}.png"
                            if date not in calib:
                                from metric_grounding.data.kitti_calib import load_kitti_calib
                                calib[date] = load_kitti_calib(kitti_root / date).intrinsics()
                            r = {**r, "K": calib[date]}
                        inputs[str(img_path)] = sha256_file(img_path)
                        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise RuntimeError(f"cannot read {img_path}")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        ids.append(r["frame"])
                        for v in variants:
                            t0 = time.perf_counter()
                            pred, feat, geom = model.predict_features(rgb, r["K"] if v.endswith("_K") else None)
                            d = pred.depth
                            if a.dataset == "ddad":
                                sp = REPO / F["depth_runs"][v] / sc / f"{int(r['frame']):04d}.npz"
                                inputs[str(sp)] = sha256_file(sp)
                                with np.load(sp) as z:
                                    ref = z["depth"]
                                mine = d.astype(np.float16)
                            else:
                                sp = REPO / F["depth_runs"][v] / sc / f"{r['frame']}.npy"
                                inputs[str(sp)] = sha256_file(sp)
                                ref, mine = np.load(sp), d
                            if not p1b.same_bytes(mine, ref):
                                diff = float(np.nanmax(np.abs(mine.astype(np.float64) - ref.astype(np.float64))))
                                raise RuntimeError(f"{sc}/{r['frame']} {v}: depth differs from the stored run "
                                                   f"(max abs diff {diff:.3g} m) (T0)")
                            vec, ncell = pool_valid(feat, geom)
                            rv, cv = valid_cells(feat.shape[1], feat.shape[2], geom)
                            feats[v].append(vec)
                            rows.append({"scene": sc, "frame": r["frame"], "variant": v,
                                         "seconds": round(time.perf_counter() - t0, 3), "depth_identical": 1,
                                         "C": feat.shape[0], "grid_h": feat.shape[1], "grid_w": feat.shape[2],
                                         "valid_rows": int(rv.sum()), "valid_cols": int(cv.sum()), "n_cells": ncell,
                                         **{k: geom[k] for k in ("H", "W", "padded_H", "padded_W", "pad_top",
                                                                 "pad_left")}})
                    for v in variants:
                        (run_dir / v).mkdir(exist_ok=True)
                        np.savez(run_dir / v / f"{sc}.npz", features=np.stack(feats[v]), frames=np.array(ids))
                    w.writerows(rows)
                    fcsv.flush()
                    inp_path.write_text(json.dumps(inputs, indent=1), encoding="utf-8")
                    n_new += len(ids)
                    log.info("%s: %d frames (%d new this segment)", sc, len(ids), n_new)
        status = "completed"
    except Exception:
        log.exception("P1c feature extraction failed")
        raise
    finally:
        inp_path.write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        if status == "completed":
            manifest["extra"] = {"frames_new_this_segment": n_new, "segments": segments,
                                 "per_frame_csv_sha256": sha256_file(csv_path),
                                 "feature_files_sha256": {f"{v}/{sc}.npz": sha256_file(run_dir / v / f"{sc}.npz")
                                                          for v in variants for sc in scenes},
                                 "t0": "all frames: depth byte-identical",
                                 "gt_guard": {"blocked_open_attempts": guard.blocked}}
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d new frames; %s", name, status, n_new, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
