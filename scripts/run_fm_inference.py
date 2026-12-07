"""Inference of one metric foundation model on KITTI frames (no ground truth).

Runs in the ``mg-fm`` environment. Frames: every image_02 frame of the given sequences
(``--sequences``), or the entries of a split file (``--split eigen_test``). The model gets
the RGB image and, with ``--intrinsics kitti``, the P_rect_02 intrinsics; nothing else.
With ``--crop-aspect A`` the model sees only the full-height centre crop with W'/H = A
(data/image_crop.py; ``cx`` shifted accordingly), and the depth is written back into a
full-size map that is NaN outside the crop (E1-4b, docs/e1_crop_ablation.md).
With ``--pad-rows-like-full`` (UniDepthV2 only, E1-4c) the model input additionally gets the
mean-colour rows that UniDepth itself would pad the *full* image with.
The whole run is under ``GroundTruthGuard`` (LiDAR, cached GT, monodepth2 GT, legacy
results and legacy predictions are unreadable).

Usage (from the repository root):
    python scripts/run_fm_inference.py --model unidepth_v2_vitl --intrinsics none
    python scripts/run_fm_inference.py --model depth_pro --intrinsics kitti --split eigen_test

Output: outputs/<YYYYMMDD-HHMMSS>_fm_<model>_<intrinsics>/
    manifest.json, config.yaml, run.log, input_sha256.json,
    <drive>/<frame>.npy (float32 depth, camera Z, metres), per_frame.csv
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from metric_grounding.data.image_crop import center_crop_columns, crop_intrinsics  # noqa: E402
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import drive_dirs  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

SEED = 0
PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"
MODELS = ("unidepth_v2_vitl", "moge2_vitl", "depth_pro",
          "dav2_metric_vkitti_vits", "dav2_metric_vkitti_vitb", "dav2_metric_vkitti_vitl")


def expected_hashes(protocol, model):
    m = protocol["models"]
    entry = m["list"].get(model) or m["candidates_not_used"].get(model)
    return entry["sha256"], entry.get("intrinsics_modes", ["none"])


def verify_weights(path: Path, hashes) -> dict:
    files = {}
    if path.is_dir():
        for name, digest in hashes.items():
            files[str(path / name)] = digest
    else:
        if len(hashes) != 1:
            raise ValueError("one expected hash for a single-file checkpoint")
        files[str(path)] = next(iter(hashes.values()))
    out = {}
    for f, digest in files.items():
        actual = sha256_file(f)
        if actual != digest:
            raise RuntimeError(f"{f}: SHA256 {actual} does not match the protocol")
        out[Path(f).name] = f  # build_manifest records path, SHA256 and size
    return out


def build_model(name: str, path: Path):
    if name == "unidepth_v2_vitl":
        from metric_grounding.models.fm_unidepth import UniDepthV2Model
        return UniDepthV2Model(path)
    if name == "moge2_vitl":
        from metric_grounding.models.fm_moge import MoGe2Model
        return MoGe2Model(path)
    if name == "depth_pro":
        from metric_grounding.models.fm_depth_pro import DepthProModel
        return DepthProModel(path)
    from metric_grounding.models.fm_dav2_metric import DAV2MetricModel
    return DAV2MetricModel(path, encoder=name.rsplit("_", 1)[1])


def frame_list(paths, args):
    """[(date, drive, frame)] in a fixed order."""
    if args.split:
        if args.split != "eigen_test":
            raise ValueError("only --split eigen_test is supported")
        f = Path(paths["monodepth2"]["eigen_test_files"])
        out = [(e.date, e.drive, e.frame) for e in read_split_file(f)]
        if args.available_only:
            root = Path(paths["kitti_raw_root"])
            out = [x for x in out
                   if (root / x[0] / x[1] / "image_02" / "data" / f"{x[2]}.png").is_file()]
        return out
    out = []
    for seq in args.sequences:
        _, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
        out += [(seq[:10], seq, p.stem)
                for p in sorted((drive_dir / "image_02" / "data").glob("*.png"))]
    return out


def build_guard(paths) -> GroundTruthGuard:
    legacy = paths["legacy"]
    root = Path(paths["kitti_raw_root"])
    dirs = [legacy["cached_gt_depth"], legacy["reference_primary"],
            *legacy["reference_secondary"].values(), *legacy["cached_dav2_metric"].values(),
            legacy["cached_relative_depth"], *paths["legacy_fm_predictions"].values()]
    dirs += [d / "velodyne_points" for date in root.iterdir() if date.is_dir()
             for d in date.iterdir() if d.is_dir()]
    return GroundTruthGuard(forbidden_dirs=dirs,
                            forbidden_files=[paths["monodepth2"]["eigen_gt_depths"]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--intrinsics", required=True, choices=["kitti", "none"])
    ap.add_argument("--sequences", nargs="*",
                    default=["2011_09_26_drive_0005_sync", "2011_09_26_drive_0009_sync"])
    ap.add_argument("--split", default=None)
    ap.add_argument("--available-only", action="store_true",
                    help="with --split: skip frames whose image is not on this machine")
    ap.add_argument("--crop-aspect", type=float, default=None,
                    help="feed only the full-height centre crop with this W/H ratio")
    ap.add_argument("--pad-rows-like-full", action="store_true",
                    help="UniDepthV2 only: pad the input like UniDepth pads the full image")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"fm_{args.model}_{args.intrinsics}" + (
        f"_crop{args.crop_aspect:g}" if args.crop_aspect else "") + (
        "_padfull" if args.pad_rows_like_full else "")
    if args.pad_rows_like_full and args.model != "unidepth_v2_vitl":
        raise ValueError("--pad-rows-like-full is only defined for unidepth_v2_vitl")

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / PROTOCOL)
    hashes, modes = expected_hashes(protocol, args.model)
    if args.intrinsics not in modes:
        raise ValueError(f"{args.model} does not support intrinsics mode {args.intrinsics}")
    weights = REPO / paths["fm_weights"][args.model]
    frames = frame_list(paths, args)
    config = {"stage": "fm_inference", "model": args.model, "intrinsics": args.intrinsics,
              "frames_source": args.split or "sequences",
              "sequences": None if args.split else args.sequences,
              "available_only": args.available_only, "crop_aspect": args.crop_aspect,
              "pad_rows_like_full": args.pad_rows_like_full,
              "seed": SEED, "protocol_file": PROTOCOL,
              "protocol_sha256": sha256_file(REPO / PROTOCOL), "paths": paths}

    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    log = logging.getLogger("run_fm_inference")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    guard = build_guard(paths)
    manifest, status, inputs, rows = None, "failed", {}, []
    try:
        with guard:
            checkpoints = verify_weights(weights, hashes)
            model = build_model(args.model, weights)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints=checkpoints, seed=SEED)
            calib_cache = {}
            for date, drive, frame in frames:
                if date not in calib_cache:
                    calib_cache[date] = load_kitti_calib(Path(paths["kitti_raw_root"]) / date)
                img_path = (Path(paths["kitti_raw_root"]) / date / drive / "image_02" / "data"
                            / f"{frame}.png")
                inputs[str(img_path)] = sha256_file(img_path)
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"cannot read {img_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                intr = calib_cache[date].intrinsics() if args.intrinsics == "kitti" else None
                full_hw, x0 = rgb.shape[:2], 0
                if args.crop_aspect:
                    x0, x1 = center_crop_columns(full_hw[0], full_hw[1], args.crop_aspect)
                    rgb = np.ascontiguousarray(rgb[:, x0:x1])
                    if intr is not None:
                        intr = crop_intrinsics(intr, x0)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if args.pad_rows_like_full:
                    pad = model.full_image_padding(*full_hw)
                    pred = model(rgb, intr, pad_rows=pad)
                else:
                    pred = model(rgb, intr)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                out_dir = run_dir / drive
                out_dir.mkdir(exist_ok=True)
                d = pred.depth
                if args.crop_aspect:
                    full = np.full(full_hw, np.nan, dtype=np.float32)
                    full[:, x0:x0 + d.shape[1]] = d
                else:
                    full = d
                np.save(out_dir / f"{frame}.npy", full, allow_pickle=False)
                ok = np.isfinite(d) & (d > 0)
                rows.append({"drive": drive, "frame": frame, "crop_x0": x0,
                             "crop_width": d.shape[1], "seconds": round(dt, 4),
                             "valid_frac": float(ok.mean()),
                             "median_depth": float(np.median(d[ok])) if ok.any() else "",
                             "inputs_used": json.dumps(pred.inputs_used),
                             "extra": json.dumps(pred.extra)})
            log.info("%s (%s): %d frames", args.model, args.intrinsics, len(rows))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("inference failed")
        raise
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={}, seed=SEED)
        ids = [f"{d}/{fr}" for _, d, fr in frames]
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        manifest["extra"] = {"frames_done": len(rows),
                             "gt_guard": {"blocked_open_attempts": guard.blocked,
                                          "eval_package_imported": any(
                                              m.startswith("metric_grounding.eval")
                                              for m in sys.modules)}}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
