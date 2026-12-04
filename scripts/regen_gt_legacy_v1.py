"""Regenerate the legacy_v1 LiDAR ground truth and compare it bitwise with the cached npy.

Evaluation-side tool (it reads LiDAR); never part of an estimation method.
For every frame with both an image_02 PNG and a Velodyne scan, the depth map is projected
with ``project_velodyne_legacy_v1`` (image size from the PNG header) and saved; then it is
compared with the legacy cache (frame set, dtype, shape, bytes). On a mismatch the CSV
reports valid-pixel counts, position differences and depth differences.

Usage (from the repository root, in the mg-repro environment):
    python scripts/regen_gt_legacy_v1.py

Output: outputs/<YYYYMMDD-HHMMSS>_gt_legacy_v1/
    manifest.json, config.yaml, run.log, input_sha256.json, report.json,
    <sequence>/npy/<frame>.npy, <sequence>/gt_compare.csv
Exit code 0 only if every sequence is bitwise identical to the cache.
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
from metric_grounding.data.kitti_raw import (drive_dirs, load_velodyne_bin,  # noqa: E402
                                             matched_frames, png_size)
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

FIELDS = ("frame", "identical", "dtype", "shape", "valid_new", "valid_cached",
          "only_new", "only_cached", "depth_differs", "max_abs_diff_m")


def compare(new: np.ndarray, old: np.ndarray) -> dict:
    row = {"identical": bool(new.dtype == old.dtype and new.shape == old.shape
                             and new.tobytes() == old.tobytes()),
           "dtype": f"{new.dtype}/{old.dtype}", "shape": f"{new.shape}/{old.shape}",
           "valid_new": int((new > 0).sum()), "valid_cached": int((old > 0).sum()),
           "only_new": "", "only_cached": "", "depth_differs": "", "max_abs_diff_m": ""}
    if new.shape == old.shape:
        nv, ov = new > 0, old > 0
        both = nv & ov
        d = np.abs(new[both].astype(np.float64) - old[both].astype(np.float64))
        row.update(only_new=int((nv & ~ov).sum()), only_cached=int((ov & ~nv).sum()),
                   depth_differs=int((d > 0).sum()),
                   max_abs_diff_m=float(d.max()) if d.size else 0.0)
    return row


def run_sequence(seq, paths, run_dir, inputs, log):
    date_dir, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
    calib = load_kitti_calib(date_dir)
    for name in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
        inputs[str(date_dir / name)] = sha256_file(date_dir / name)
    stems = matched_frames(drive_dir)
    cache_dir = Path(paths["legacy"]["cached_gt_depth"]) / seq / "npy"
    cached = sorted(p.stem for p in cache_dir.glob("*.npy"))
    out_dir = run_dir / seq / "npy"
    out_dir.mkdir(parents=True)
    rows = []
    for stem in stems:
        png = drive_dir / "image_02" / "data" / f"{stem}.png"
        velo = drive_dir / "velodyne_points" / "data" / f"{stem}.bin"
        inputs[str(velo)] = sha256_file(velo)
        h, w = png_size(png)
        new = project_velodyne_legacy_v1(load_velodyne_bin(velo), calib, h, w)
        np.save(out_dir / f"{stem}.npy", new)
        cached_path = cache_dir / f"{stem}.npy"
        if cached_path.is_file():
            rows.append({"frame": stem,
                         **compare(new, np.load(cached_path, allow_pickle=False))})
        else:
            rows.append({"frame": stem, "identical": False, "dtype": "", "shape": "missing",
                         "valid_new": int((new > 0).sum()), "valid_cached": "",
                         "only_new": "", "only_cached": "", "depth_differs": "",
                         "max_abs_diff_m": ""})
    with open(run_dir / seq / "gt_compare.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows(rows)
    n_same = sum(r["identical"] for r in rows)
    result = {"regenerated_frames": len(stems), "cached_frames": len(cached),
              "same_frame_set": stems == cached, "bitwise_identical_frames": n_same,
              "passed": stems == cached and n_same == len(stems)}
    log.info("%s: %d regenerated, %d cached, %d bitwise identical -> %s", seq, len(stems),
             len(cached), n_same, "PASS" if result["passed"] else "FAIL")
    return stems, result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", default="configs/protocols/iet_kitti_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--name", default="gt_legacy_v1")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    sequences = args.sequences or list(protocol["sequences"])
    config = {"stage": "gt_regeneration", "gt_projection": "legacy_v1",
              "sequences": sequences, "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("regen_gt_legacy_v1")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status, inputs, report, frames = "failed", {}, {}, []
    try:
        for seq in sequences:
            stems, report[seq] = run_sequence(seq, paths, run_dir, inputs, log)
            frames += [f"{seq}/{s}" for s in stems]
        report["passed"] = all(report[s]["passed"] for s in sequences)
        (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("GT regeneration failed")
        raise
    finally:
        manifest["frame_list"] = {"count": len(frames), "sha256": sha256_lines(frames)}
        manifest["extra"] = {"report": report, "input_files": len(inputs)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
