"""Cache the LiDAR depth GT of whole drives in sparse form (Blueprint A, T3). Evaluation side.

For every frame with a Velodyne scan in the selected drives of the sequence protocol, the
scan is projected with

- ``monodepth2`` (data/gt_monodepth2.py; image size from ``S_rect_02``), the primary GT;
- ``legacy_v1`` (legacy_v1/lidar_projection.py; rectified cam0 Z; image size from the PNG),
  used by anchor and plane analyses;

and stored with data/gt_cache.py (one npz per drive and projection). Checks, which fail the
run on any mismatch:

- monodepth2 maps of the Eigen-697 frames are bitwise equal to monodepth2's gt_depths.npz;
- legacy_v1 maps of 0005 / 0009 are bitwise equal to the legacy cache (Phase 0 target).

The SHA256 of every scan read is recorded per frame (``<drive>/frames.csv``).

Usage:
    python scripts/run_gt_cache.py [--splits test dev] [--drives D1 D2 ...]

Output: outputs/<YYYYMMDD-HHMMSS>_gt_cache/
    manifest.json, config.yaml, run.log, drives.csv, summary.json,
    <drive>/monodepth2.npz, <drive>/legacy_v1.npz, <drive>/frames.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps, save_sparse_maps  # noqa: E402
from metric_grounding.data.gt_monodepth2 import (project_velodyne_monodepth2,  # noqa: E402
                                                 rect_image_size)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import png_size  # noqa: E402
from metric_grounding.data.sequences import (check_disjoint_splits, drive_dir,  # noqa: E402
                                             list_drive_frames, protocol_drives)
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
E1_PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"
LEGACY_CHECK_DRIVES = ("2011_09_26_drive_0005_sync", "2011_09_26_drive_0009_sync")
MIN_FREE_BYTES = 20 * 1024 ** 3


def read_scan(path: Path):
    data = path.read_bytes()
    pts = np.frombuffer(data, dtype=np.float32)
    if pts.size % 4:
        raise ValueError(f"invalid Velodyne file size: {path}")
    return pts.reshape(-1, 4).copy(), hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--splits", nargs="+", default=["test", "dev"])
    ap.add_argument("--drives", nargs="*", default=None, help="subset of the split drives")
    ap.add_argument("--name", default="gt_cache")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    e1 = load_yaml(REPO / E1_PROTOCOL)
    check_disjoint_splits(protocol)
    root = Path(paths["kitti_raw_root"])
    split_of = {d: s for s in args.splits for d in protocol_drives(protocol, s)}
    drives = list(split_of)
    if args.drives:
        unknown = set(args.drives) - set(drives)
        if unknown:
            raise ValueError(f"drives not in the selected splits: {sorted(unknown)}")
        drives = [d for d in drives if d in set(args.drives)]
    missing = [d for d in drives if not (drive_dir(root, d) / "velodyne_points").is_dir()]
    if missing:
        raise FileNotFoundError(f"drives not on disk: {missing}")

    gt_npz = Path(paths["monodepth2"]["eigen_gt_depths"])
    split_file = Path(paths["monodepth2"]["eigen_test_files"])
    if sha256_file(split_file) != e1["split"]["file_sha256"]:
        raise RuntimeError("Eigen split file hash mismatch")
    if sha256_file(gt_npz) != e1["ground_truth"]["reference_sha256"]:
        raise RuntimeError("gt_depths.npz hash mismatch")
    eigen = {(e.drive, e.frame): e.index for e in read_split_file(split_file)}
    legacy_cache = Path(paths["legacy"]["cached_gt_depth"])

    outputs_root = REPO / paths["outputs_root"]
    free = __import__("shutil").disk_usage(outputs_root).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"only {free / 1e9:.1f} GB free under {outputs_root}")

    config = {"stage": "gt_cache", "protocol": args.protocol,
              "protocol_sha256": sha256_file(REPO / args.protocol),
              "splits": args.splits, "drives": drives,
              "projections": ["monodepth2", "legacy_v1"],
              "checks": {"monodepth2_vs": str(gt_npz), "legacy_v1_vs": str(legacy_cache),
                         "legacy_check_drives": list(LEGACY_CHECK_DRIVES)},
              "paths": paths}
    run_dir = make_run_dir(outputs_root, args.name)
    log = logging.getLogger("run_gt_cache")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status = "failed"
    try:
        ref_gt = np.load(gt_npz, allow_pickle=True)["data"]
        drive_rows, all_ids = [], []
        n_md2_checked = n_legacy_checked = 0
        for drive in drives:
            t0 = time.time()
            date = drive[:10]
            calib = load_kitti_calib(root / date)
            md2_shape = rect_image_size(root / date)
            df = list_drive_frames(root, drive, with_velodyne=True)
            d = drive_dir(root, drive)
            frames = df.velodyne_frames()
            out_dir = run_dir / drive
            out_dir.mkdir()
            md2_maps, leg_maps, frame_rows = [], [], []
            for frame in frames:
                pts, scan_sha = read_scan(d / "velodyne_points" / "data" / f"{frame}.bin")
                h, w = png_size(d / "image_02" / "data" / f"{frame}.png")
                md2 = project_velodyne_monodepth2(pts, calib, md2_shape)
                leg = project_velodyne_legacy_v1(pts, calib, h, w)
                row = {"frame": frame, "scan_sha256": scan_sha, "n_points": pts.shape[0],
                       "md2_valid": int((md2 > 0).sum()), "legacy_v1_valid": int((leg > 0).sum())}
                if (drive, frame) in eigen:
                    ref = ref_gt[eigen[(drive, frame)]]
                    if ref.shape != md2.shape or ref.tobytes() != md2.tobytes():
                        raise RuntimeError(f"{drive}/{frame}: monodepth2 GT != gt_depths.npz")
                    row["eigen_index"] = eigen[(drive, frame)]
                    n_md2_checked += 1
                if drive in LEGACY_CHECK_DRIVES:
                    old = np.load(legacy_cache / drive / "npy" / f"{frame}.npy")
                    if old.dtype != leg.dtype or old.shape != leg.shape or \
                            old.tobytes() != leg.tobytes():
                        raise RuntimeError(f"{drive}/{frame}: legacy_v1 GT != legacy cache")
                    n_legacy_checked += 1
                md2_maps.append(md2)
                leg_maps.append(leg)
                frame_rows.append(row)
            save_sparse_maps(out_dir / "monodepth2.npz", frames, md2_maps)
            save_sparse_maps(out_dir / "legacy_v1.npz", frames, leg_maps)
            # read back and verify bitwise
            for name, maps in (("monodepth2", md2_maps), ("legacy_v1", leg_maps)):
                c = load_sparse_maps(out_dir / f"{name}.npz")
                for f, m in zip(frames, maps):
                    if c.dense(f).tobytes() != m.tobytes():
                        raise RuntimeError(f"{drive}/{f}: sparse round trip differs ({name})")
            fields = list(dict.fromkeys(k for r in frame_rows for k in r))
            with open(out_dir / "frames.csv", "x", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields)
                wr.writeheader()
                wr.writerows(frame_rows)
            ids = [f"{drive}/{f}" for f in frames]
            all_ids += ids
            drive_rows.append({"drive": drive, "split": split_of[drive], "frames": len(df),
                               "velodyne_frames": len(frames),
                               "velodyne_frames_sha256": sha256_lines(ids),
                               "monodepth2_npz_sha256": sha256_file(out_dir / "monodepth2.npz"),
                               "legacy_v1_npz_sha256": sha256_file(out_dir / "legacy_v1.npz"),
                               "seconds": round(time.time() - t0, 1)})
            log.info("%s %s: %d/%d frames cached (%.0f s)", split_of[drive], drive, len(frames),
                     len(df), time.time() - t0)
        with open(run_dir / "drives.csv", "x", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(drive_rows[0]))
            wr.writeheader()
            wr.writerows(drive_rows)
        expected_md2 = sum(1 for (d, _) in eigen if d in set(drives))
        if n_md2_checked != expected_md2:
            raise RuntimeError(f"checked {n_md2_checked} Eigen frames, expected {expected_md2}")
        summary = {"drives": len(drives), "frames_cached": len(all_ids),
                   "eigen_frames_checked_bitwise": n_md2_checked,
                   "legacy_v1_frames_checked_bitwise": n_legacy_checked}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.info("summary %s", summary)
        manifest["frame_list"] = {"count": len(all_ids), "sha256": sha256_lines(all_ids)}
        status = "completed"
    except Exception:
        log.exception("GT cache failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
