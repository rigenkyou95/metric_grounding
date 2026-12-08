"""Candidate stage: per-frame geometry scale candidates (no ground truth).

Levels (CLAUDE.md Section 7):
- L1: segmentation masks stored by the reference run
  (reproducibility_verified/<seq>/masks/*.npz) + cached DA V2 relative-depth npy.
- L2: segmentation re-run here with TwinLiteNet++ (masks saved in the run directory)
  + cached DA V2 relative-depth npy. The reference masks are unreadable in L2.
- L3: segmentation and DA V2 (vits) both re-run here; masks and relative depth are saved in
  the run directory. The reference masks and the cached relative depth are unreadable.

The whole stage runs under ``GroundTruthGuard``: LiDAR, cached GT, metric-model predictions
and every reference result file are unreadable, and evaluation code cannot be imported.

``--split eigen_test`` (L3 only, E1-5): the frames of the Eigen test split instead of whole
sequences, grouped by drive; intrinsics from each drive's date.

Every level also writes ``<sequence>/anchors.csv`` (one row per geometry anchor, see
``geometry.candidate.ANCHOR_FIELDS``).

Usage (from the repository root, in the mg-repro environment):
    python scripts/run_candidates.py                 # L1
    python scripts/run_candidates.py --level L2      # needs a CUDA GPU
    python scripts/run_candidates.py --level L3      # needs a CUDA GPU

Output: outputs/<YYYYMMDD-HHMMSS>_candidates_<level>/
    manifest.json, config.yaml, run.log, input_sha256.json,
    <sequence>/candidate_per_frame.csv, <sequence>/anchors.csv, (L2, L3) <sequence>/masks/<frame>.npz,
    (L3) <sequence>/depth_rel/<frame>.npy
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import drive_dirs  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.geometry.candidate import (ANCHOR_FIELDS, CANDIDATE_FIELDS,  # noqa: E402
                                                 compute_frame_candidate_with_anchors)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

SEED = 0


def short_id(sequence: str) -> str:
    return sequence.split("_")[4]  # 2011_09_26_drive_0005_sync -> 0005


def build_guard(paths, sequences, level) -> GroundTruthGuard:
    """Forbid LiDAR, cached GT, metric-model predictions and every legacy result file.

    L1: within the primary reference only the stored masks stay readable.
    L2: the whole primary reference is forbidden, masks included.
    L3: additionally the cached relative depth is forbidden.
    """
    legacy = paths["legacy"]
    ref = Path(legacy["reference_primary"])
    dirs = [legacy["cached_gt_depth"], *legacy["cached_dav2_metric"].values(),
            *legacy["reference_secondary"].values()]
    for seq in sequences:
        _, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
        dirs.append(drive_dir / "velodyne_points")
        dirs.append(ref.parent / f"{short_id(seq)}_M1_geometry_fixed")
    if level in ("L2", "L3"):
        dirs.append(ref)
        files = []
        if level == "L3":
            dirs.append(legacy["cached_relative_depth"])
    else:
        files = [p for p in ref.rglob("*") if p.is_file() and p.parent.name != "masks"]
    files = list(files) + [paths["monodepth2"]["eigen_gt_depths"]]
    return GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)


def write_rows(path: Path, rows, fields=CANDIDATE_FIELDS) -> None:
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)  # None is written as an empty field


def run_sequence(seq, level, segmenter, depth_model, paths, protocol, out_dir, inputs, log,
                 frames=None):
    import cv2  # local: only needed for L2 image reading

    _, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
    intr = load_kitti_calib(drive_dir.parent).intrinsics()
    image_dir = drive_dir / "image_02" / "data"
    raw_dir = Path(paths["legacy"]["cached_relative_depth"]) / seq / "npy"
    ref_mask_dir = Path(paths["legacy"]["reference_primary"]) / short_id(seq) / "masks"
    seq_dir = out_dir / seq
    seq_dir.mkdir()

    if frames is not None:
        if level != "L3":
            raise ValueError("a frame list (split mode) requires level L3")
        stems = list(frames)
        (seq_dir / "depth_rel").mkdir()
    elif level == "L3":
        # All images (the legacy DA V2 batch script processed every image_02 frame).
        stems = sorted(p.stem for p in image_dir.glob("*.png"))
        (seq_dir / "depth_rel").mkdir()
    else:
        # Frame set as in the reference: images that have a relative-depth map.
        stems = sorted({p.stem for p in image_dir.glob("*.png")}
                       & {p.stem for p in raw_dir.glob("*.npy")})
    if level == "L1":
        if stems != sorted(p.stem for p in ref_mask_dir.glob("*.npz")):
            raise RuntimeError(f"{seq}: mask frames differ from image/depth frames")
    else:
        (seq_dir / "masks").mkdir()
    log.info("%s: %d frames, intrinsics %s", seq, len(stems), intr)

    rows, anchor_rows = [], []
    for stem in stems:
        image = None
        if level != "L1":
            img_path = image_dir / f"{stem}.png"
            inputs[str(img_path)] = sha256_file(img_path)
            image = cv2.imread(str(img_path))
            if image is None:
                raise RuntimeError(f"cannot read {img_path}")
        if level == "L3":
            raw = depth_model(image)
            np.save(seq_dir / "depth_rel" / f"{stem}.npy", raw)
        else:
            raw_path = raw_dir / f"{stem}.npy"
            inputs[str(raw_path)] = sha256_file(raw_path)
            raw = np.load(raw_path, allow_pickle=False).astype(np.float32)
        if level == "L1":
            mask_path = ref_mask_dir / f"{stem}.npz"
            inputs[str(mask_path)] = sha256_file(mask_path)
            with np.load(mask_path, allow_pickle=False) as z:
                road, lane = z["road"], z["lane"]
        else:
            road, lane, _ = segmenter(image)
            np.savez_compressed(seq_dir / "masks" / f"{stem}.npz", lane=lane, road=road)
        row, anchors = compute_frame_candidate_with_anchors(stem, road, lane, raw, intr, protocol)
        rows.append(row)
        anchor_rows += anchors

    write_rows(seq_dir / "candidate_per_frame.csv", rows)
    write_rows(seq_dir / "anchors.csv", anchor_rows, ANCHOR_FIELDS)
    n_valid = sum(r["candidate_valid"] for r in rows)
    log.info("%s: %d / %d frames have a valid candidate", seq, n_valid, len(rows))
    return stems, n_valid, intr


def build_segmenter(paths, protocol, log):
    """TwinLiteNet++ on CUDA with the reference's determinism settings; hashes verified."""
    from metric_grounding.models.segmentation import TwinLiteSegmenter, set_deterministic

    seg = protocol["segmentation"]
    weights = {"road": paths["weights"]["twinlitenetpp_road"],
               "lane": paths["weights"]["twinlitenetpp_lane"]}
    for role, path in weights.items():
        digest = sha256_file(path)
        if digest != seg["checkpoints_sha256"][role]:
            raise RuntimeError(f"{role} checkpoint hash {digest} does not match the protocol")
    set_deterministic(SEED)
    segmenter = TwinLiteSegmenter(weights["road"], weights["lane"], seg, device="cuda")
    log.info("segmentation: TwinLiteNet++ road=%s lane=%s", weights["road"], weights["lane"])
    return segmenter, {"twinlitenetpp_road": weights["road"],
                       "twinlitenetpp_lane": weights["lane"]}


def build_depth_model(paths, protocol, log):
    """DA V2 relative (vits) on CUDA; checkpoint hash verified against the protocol."""
    from metric_grounding.models.depth_anything_v2 import DepthAnythingV2Relative

    dm = protocol["depth_model"]
    if dm["name"] != "depth_anything_v2" or dm["encoder"] != "vits" \
            or dm["inference"] != "official_infer_image":
        raise ValueError("unsupported depth_model settings")
    path = paths["weights"]["dav2_relative_vits"]
    digest = sha256_file(path)
    if digest != dm["checkpoint_sha256"]:
        raise RuntimeError(f"DA V2 checkpoint hash {digest} does not match the protocol")
    model = DepthAnythingV2Relative(path, input_size=dm["input_size"], device="cuda")
    log.info("depth: Depth Anything V2 vits %s", path)
    return model, {"dav2_relative_vits": path}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level", choices=["L1", "L2", "L3"], default="L1")
    ap.add_argument("--protocol", default="configs/protocols/iet_kitti_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--split", choices=["eigen_test"], default=None,
                    help="L3 only: run the frames of this split instead of whole sequences")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"candidates_{args.level.lower()}"

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    split_frames = None
    if args.split:
        if args.level != "L3" or args.sequences:
            raise ValueError("--split needs --level L3 and no --sequences")
        split_frames = {}
        for e in read_split_file(paths["monodepth2"]["eigen_test_files"]):
            split_frames.setdefault(e.drive, []).append(e.frame)
        sequences = list(split_frames)
    else:
        sequences = args.sequences or list(protocol["sequences"])
    config = {"stage": "candidates", "level": args.level,
              "mask_source": ("reference_primary_masks" if args.level == "L1"
                              else "twinlitenetpp_rerun"),
              "depth_source": ("dav2_rerun" if args.level == "L3"
                               else "cached_relative_depth"),
              "sequences": sequences, "split": args.split,
              "seed": SEED if args.level != "L1" else None,
              "protocol": protocol, "paths": paths}

    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    log = logging.getLogger("run_candidates")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")

    guard = build_guard(paths, sequences, args.level)
    manifest = None
    status = "failed"
    inputs, summary, all_stems, checkpoints = {}, {}, [], {}
    try:
        with guard:
            segmenter, depth_model = None, None
            if args.level in ("L2", "L3"):
                segmenter, checkpoints = build_segmenter(paths, protocol, log)
            if args.level == "L3":
                depth_model, ck = build_depth_model(paths, protocol, log)
                checkpoints.update(ck)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints=checkpoints,
                                      seed=config["seed"])
            for seq in sequences:
                stems, n_valid, intr = run_sequence(
                    seq, args.level, segmenter, depth_model, paths, protocol, run_dir, inputs,
                    log, frames=split_frames[seq] if split_frames else None)
                all_stems += [f"{seq}/{s}" for s in stems]
                summary[seq] = {"frames": len(stems), "valid_candidates": n_valid,
                                "intrinsics": intr}
            (run_dir / "input_sha256.json").write_text(
                json.dumps(inputs, indent=2), encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("candidate stage failed")
        raise
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={}, seed=config["seed"])
        manifest["frame_list"] = {"count": len(all_stems), "sha256": sha256_lines(all_stems)}
        manifest["extra"] = {
            "summary": summary,
            "gt_guard": {"forbidden_dirs": guard.forbidden_dirs,
                         "forbidden_files": sorted(guard.forbidden_files),
                         "blocked_open_attempts": guard.blocked,
                         "eval_package_imported": any(
                             m.startswith("metric_grounding.eval") for m in sys.modules)},
            "input_files": len(inputs),
            "models_run": {"L1": [], "L2": ["twinlitenetpp"],
                           "L3": ["twinlitenetpp", "depth_anything_v2_vits"]}[args.level],
        }
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
