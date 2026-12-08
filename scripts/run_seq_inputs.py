"""Sequence inputs (Blueprint A, T6): masks, DA V2 relative depth and M0 for whole drives.

Runs the L3 candidate chain of Phase 0 / E1 (``scripts/run_candidates.py``, functions
``build_segmenter``, ``build_depth_model`` and ``run_sequence`` reused unchanged) on the drives
of protocol ``kitti_seq_v1``:
- TwinLiteNet++ road / lane masks (``masks/<frame>.npz``);
- DA V2 vits raw relative output, float32 (``depth_rel/<frame>.npy``, D-A7);
- the legacy geometry candidate M0 and its anchors (``candidate_per_frame.csv``,
  ``anchors.csv``) with the candidate protocol that ``kitti_seq_v1`` inherits
  (``iet_kitti_v1``).

Frame modes:
- ``all`` (default): every image_02 frame of every drive of the split, also frames without a
  Velodyne scan. The frame list of each drive is checked against the frozen TSV of the
  protocol (count and SHA256).
- ``eigen697`` (test split only): the drive's frames of the Eigen test split. Used for the
  acceptance check against the E1-5 candidate run (``scripts/compare_seq_inputs.py``).

Before the GPU stage starts, free disk space is checked against an estimate (D-A7).

The run happens inside ``GroundTruthGuard``: Velodyne and OXTS of every protocol drive, every
legacy result and cache, monodepth2's ``gt_depths.npz`` and every earlier entry of
``outputs/`` are unreadable, and evaluation code cannot be imported.

Usage (repository root, mg-repro environment, CUDA GPU):
    python scripts/run_seq_inputs.py --split test
    python scripts/run_seq_inputs.py --split dev
    python scripts/run_seq_inputs.py --split test --frames eigen697 --name seq_inputs_eigen697
    python scripts/run_seq_inputs.py --split dev --drives 2011_09_28_drive_0001_sync --name ...

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, frames.txt,
    <drive>/candidate_per_frame.csv, <drive>/anchors.csv, <drive>/masks/<frame>.npz,
    <drive>/depth_rel/<frame>.npy
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import run_candidates  # noqa: E402  (the L3 candidate chain of Phase 0 / E1, reused unchanged)

from metric_grounding.data.seq_inputs import (FRAME_MODES, check_drive_frames,  # noqa: E402
                                              check_free_space, frames_for_drive,
                                              method_guard_paths, read_frame_list_tsv,
                                              required_bytes, select_drives,
                                              verify_frame_list_file)
from metric_grounding.data.sequences import check_disjoint_splits, list_drive_frames  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["test", "dev"], required=True)
    ap.add_argument("--drives", nargs="*", default=None, help="subset of the split's drives")
    ap.add_argument("--frames", choices=FRAME_MODES, default="all")
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--margin-gb", type=float, default=10.0,
                    help="free space to keep on top of the estimated output size")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"seq_inputs_{args.split}"
    if args.frames == "eigen697" and args.split != "test":
        raise ValueError("--frames eigen697 needs --split test")

    paths = load_yaml(REPO / args.paths)
    protocol_path = (REPO / args.protocol).resolve()
    protocol = load_yaml(protocol_path)
    if protocol.get("status") != "frozen":
        raise RuntimeError(f"{protocol_path} is not frozen")
    check_disjoint_splits(protocol)
    tsv_path = (REPO / protocol["frame_lists"]["file"]).resolve()
    verify_frame_list_file(tsv_path, protocol["frame_lists"]["file_sha256"])
    tsv = {r["drive"]: r for r in read_frame_list_tsv(tsv_path)}
    cand_path = (REPO / protocol["inherits"]["candidate_protocol"]).resolve()
    cand_protocol = load_yaml(cand_path)
    if cand_protocol.get("status") != "frozen":
        raise RuntimeError(f"{cand_path} is not frozen")

    drives = select_drives(protocol, args.split, args.drives)
    root = Path(paths["kitti_raw_root"])
    eigen = {}
    if args.frames == "eigen697":
        for e in read_split_file(paths["monodepth2"]["eigen_test_files"]):
            if e.side != "l":
                raise ValueError("only left-camera (image_02) Eigen entries are supported")
            eigen.setdefault(e.drive, []).append(e.frame)
    plan, drive_info = {}, {}
    for d in drives:
        df = list_drive_frames(root, d, camera=protocol["camera"])  # no Velodyne lookup
        check_drive_frames(d, df.frames, df.frames_sha256(), tsv[d])
        plan[d] = frames_for_drive(df.frames, args.frames, eigen.get(d))
        drive_info[d] = {"date": df.date, "frames_on_disk": len(df),
                         "frames_on_disk_sha256": df.frames_sha256(),
                         "frames_run": len(plan[d]),
                         "frames_run_sha256": sha256_lines(f"{d}/{f}" for f in plan[d])}
    n_total = sum(len(v) for v in plan.values())

    out_root = REPO / paths["outputs_root"]
    needed = required_bytes(n_total, int(args.margin_gb * 1e9))
    free_before = check_free_space(out_root, needed)

    config = {"stage": "seq_inputs", "work_item": "T6", "split": args.split,
              "frame_mode": args.frames, "drives": drives,
              "level": "L3", "mask_source": "twinlitenetpp_rerun", "depth_source": "dav2_rerun",
              "seed": run_candidates.SEED,
              "protocol_file": str(protocol_path),
              "protocol_sha256": sha256_file(protocol_path),
              "protocol": protocol,
              "frame_list_file": str(tsv_path), "frame_list_sha256": sha256_file(tsv_path),
              "candidate_protocol_file": str(cand_path),
              "candidate_protocol_sha256": sha256_file(cand_path),
              "candidate_protocol": cand_protocol,
              "reused_code": {"scripts/run_candidates.py":
                              sha256_file(REPO / "scripts" / "run_candidates.py")},
              "paths": paths}
    run_dir = make_run_dir(out_root, name)
    log = logging.getLogger("run_seq_inputs")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    log.info("split %s, mode %s, %d drives, %d frames", args.split, args.frames, len(drives),
             n_total)
    log.info("disk: %.1f GB free, %.1f GB needed (estimate + margin)", free_before / 1e9,
             needed / 1e9)

    dirs, files = method_guard_paths(paths, protocol, out_root, keep=[run_dir])
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    manifest = None
    status = "failed"
    inputs, summary, all_ids, checkpoints = {}, {}, [], {}
    gpu = {}
    t_start = time.perf_counter()
    try:
        with guard:
            segmenter, checkpoints = run_candidates.build_segmenter(paths, cand_protocol, log)
            depth_model, ck = run_candidates.build_depth_model(paths, cand_protocol, log)
            checkpoints.update(ck)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints=checkpoints,
                                      seed=run_candidates.SEED)
            import torch
            torch.cuda.reset_peak_memory_stats()
            done = 0
            for d in drives:
                remaining = n_total - done
                check_free_space(out_root, required_bytes(remaining, int(args.margin_gb * 1e9)))
                t0 = time.perf_counter()
                stems, n_valid, intr = run_candidates.run_sequence(
                    d, "L3", segmenter, depth_model, paths, cand_protocol, run_dir, inputs,
                    log, frames=plan[d])
                if list(stems) != plan[d]:
                    raise RuntimeError(f"{d}: processed frames differ from the plan")
                dt = time.perf_counter() - t0
                done += len(stems)
                all_ids += [f"{d}/{s}" for s in stems]
                summary[d] = dict(drive_info[d], valid_candidates=n_valid, intrinsics=intr,
                                  seconds=round(dt, 3),
                                  ms_per_frame=round(1000 * dt / max(1, len(stems)), 2))
                log.info("%s: %.1f s (%.0f ms/frame); %d / %d frames done", d, dt,
                         summary[d]["ms_per_frame"], done, n_total)
            gpu = {"peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                   "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved())}
            (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1),
                                                       encoding="utf-8")
        (run_dir / "frames.txt").write_text("".join(f"{i}\n" for i in all_ids),
                                            encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("sequence-input stage failed")
        raise
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={}, seed=run_candidates.SEED)
        manifest["frame_list"] = {"count": len(all_ids), "sha256": sha256_lines(all_ids)}
        written = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())
        manifest["extra"] = {
            "summary": summary,
            "frames_planned": n_total,
            "disk": {"free_bytes_before": free_before, "needed_bytes_estimate": needed,
                     "bytes_written": written},
            "gpu": gpu,
            "wall_seconds": round(time.perf_counter() - t_start, 1),
            "gt_guard": {"forbidden_dirs": guard.forbidden_dirs,
                         "forbidden_files": sorted(guard.forbidden_files),
                         "blocked_open_attempts": guard.blocked,
                         "eval_package_imported": any(
                             m.startswith("metric_grounding.eval") for m in sys.modules)},
            "input_files": len(inputs),
            "models_run": ["twinlitenetpp", "depth_anything_v2_vits"],
        }
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
