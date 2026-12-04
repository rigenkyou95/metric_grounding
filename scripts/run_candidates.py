"""Candidate stage: per-frame geometry scale candidates (no ground truth).

Phase 0 level L1 uses the segmentation masks stored by the reference run
(reproducibility_verified/<seq>/masks/*.npz) and the cached DA V2 relative-depth npy.
The whole stage runs under ``GroundTruthGuard``: LiDAR, cached GT, metric-model predictions
and every reference result file are unreadable, and evaluation code cannot be imported.

Usage (from the repository root, in the mg-repro environment):
    python scripts/run_candidates.py
    python scripts/run_candidates.py --sequences 2011_09_26_drive_0005_sync

Output: outputs/<YYYYMMDD-HHMMSS>_candidates_l1/
    manifest.json, config.yaml, run.log, input_sha256.json,
    <sequence>/candidate_per_frame.csv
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
from metric_grounding.geometry.candidate import (CANDIDATE_FIELDS,  # noqa: E402
                                                 compute_frame_candidate)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)




def short_id(sequence: str) -> str:
    return sequence.split("_")[4]  # 2011_09_26_drive_0005_sync -> 0005


def build_guard(paths, sequences) -> GroundTruthGuard:
    """Forbid LiDAR, cached GT, metric-model predictions and every legacy result file.

    Within the primary reference only the stored masks stay readable; every other file there
    (per-frame CSVs, summaries, reports) is forbidden by explicit path.
    """
    legacy = paths["legacy"]
    ref = Path(legacy["reference_primary"])
    dirs = [legacy["cached_gt_depth"], *legacy["cached_dav2_metric"].values(),
            *legacy["reference_secondary"].values()]
    for seq in sequences:
        _, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
        dirs.append(drive_dir / "velodyne_points")
        dirs.append(ref.parent / f"{short_id(seq)}_M1_geometry_fixed")
    files = [p for p in ref.rglob("*") if p.is_file() and p.parent.name != "masks"]
    return GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)


def write_rows(path: Path, rows) -> None:
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CANDIDATE_FIELDS))
        writer.writeheader()
        writer.writerows(rows)  # None is written as an empty field


def run_sequence(seq, paths, protocol, out_dir, inputs, log):
    _, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
    date_dir = drive_dir.parent
    intr = load_kitti_calib(date_dir).intrinsics()
    image_dir = drive_dir / "image_02" / "data"
    raw_dir = Path(paths["legacy"]["cached_relative_depth"]) / seq / "npy"
    mask_dir = Path(paths["legacy"]["reference_primary"]) / short_id(seq) / "masks"

    # Frame set as in the reference: images that have a relative-depth map.
    stems = sorted({p.stem for p in image_dir.glob("*.png")} & {p.stem for p in raw_dir.glob("*.npy")})
    mask_stems = sorted(p.stem for p in mask_dir.glob("*.npz"))
    if stems != mask_stems:
        raise RuntimeError(f"{seq}: mask frames differ from image/depth frames")
    log.info("%s: %d frames, intrinsics %s", seq, len(stems), intr)

    rows = []
    for stem in stems:
        mask_path = mask_dir / f"{stem}.npz"
        raw_path = raw_dir / f"{stem}.npy"
        inputs[str(mask_path)] = sha256_file(mask_path)
        inputs[str(raw_path)] = sha256_file(raw_path)
        with np.load(mask_path, allow_pickle=False) as z:
            road, lane = z["road"], z["lane"]
        raw = np.load(raw_path, allow_pickle=False).astype(np.float32)
        rows.append(compute_frame_candidate(stem, road, lane, raw, intr, protocol))

    seq_dir = out_dir / seq
    seq_dir.mkdir()
    write_rows(seq_dir / "candidate_per_frame.csv", rows)
    n_valid = sum(r["candidate_valid"] for r in rows)
    log.info("%s: %d / %d frames have a valid candidate", seq, n_valid, len(rows))
    return stems, n_valid, intr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", default="configs/protocols/iet_kitti_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--name", default="candidates_l1")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    sequences = args.sequences or list(protocol["sequences"])
    config = {"stage": "candidates", "level": "L1", "mask_source": "reference_primary_masks",
              "depth_source": "cached_relative_depth", "sequences": sequences,
              "protocol": protocol, "paths": paths}

    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_candidates")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")

    guard = build_guard(paths, sequences)
    manifest = None
    status = "failed"
    inputs, summary, all_stems = {}, {}, []
    try:
        with guard:
            manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={}, seed=None)
            for seq in sequences:
                stems, n_valid, intr = run_sequence(seq, paths, protocol, run_dir, inputs, log)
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
            manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={}, seed=None)
        manifest["frame_list"] = {"count": len(all_stems), "sha256": sha256_lines(all_stems)}
        manifest["extra"] = {
            "summary": summary,
            "gt_guard": {"forbidden_dirs": guard.forbidden_dirs,
                         "forbidden_files": sorted(guard.forbidden_files),
                         "blocked_open_attempts": guard.blocked,
                         "eval_package_imported": any(
                             m.startswith("metric_grounding.eval") for m in sys.modules)},
            "input_files": len(inputs),
            "models_run": False,
        }
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
