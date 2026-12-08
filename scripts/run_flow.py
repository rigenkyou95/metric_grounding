"""Optical flow for whole drives (Blueprint A, T7): SEA-RAFT, sparse grid correspondences.

For every drive of the chosen split of protocol ``kitti_seq_v1`` and every frame pair
``(s, t) = (t - gap, t)`` with ``gap`` in the method config (``configs/methods/
flow_sea_raft_v1.yaml``), the stage computes ``flow_ts = SEA-RAFT(I_t, I_s)`` and
``flow_st = SEA-RAFT(I_s, I_t)`` and writes:

- ``<drive>/sparse_g<gap>/<frame_t>.npz``: the stride-4 grid of frame t with the flow, the
  cycle residual and the raw uncertainty head (``flow/correspondences.py``), every split;
- ``<drive>/dense_g<gap>/<frame_t>.npz``: both full-resolution flows, only for the splits and
  gaps listed under ``dense`` in the config (development drives, D-A13);
- ``<drive>/pairs.csv``: one row per pair (time gap, flow statistics, timings, file SHA256).

No threshold is applied; road / non-road selection and gates are downstream (T8).

Checks before the GPU stage: protocol and method config frozen; frame-list TSV hash; every
drive's frames equal the TSV row; free disk space >= estimate + margin (again before each
drive, D-A7); weights SHA256 equal to the config.

The run happens inside ``GroundTruthGuard``: Velodyne and OXTS of every protocol drive, legacy
results and caches, monodepth2 ``gt_depths.npz`` and every earlier entry of ``outputs/`` are
unreadable, and evaluation code cannot be imported. Only image_02 PNGs and timestamps are read.

Usage (repository root, mg-fm environment, CUDA GPU):
    python scripts/run_flow.py --split dev
    python scripts/run_flow.py --split test
    python scripts/run_flow.py --split dev --drives 2011_09_28_drive_0001_sync --name ...
    python scripts/run_flow.py --split test --max-frames 12 --name flow_determinism_test
    python scripts/run_flow.py --split test --secondary --gaps 1 --no-dense --name ...

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, pairs.txt,
    <drive>/pairs.csv, <drive>/sparse_g<gap>/<frame>.npz, [<drive>/dense_g<gap>/<frame>.npz]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.seq_inputs import (check_drive_frames, check_free_space,  # noqa: E402
                                              method_guard_paths, read_frame_list_tsv,
                                              select_drives, verify_frame_list_file)
from metric_grounding.data.sequences import (causal_pairs, check_disjoint_splits,  # noqa: E402
                                             list_drive_frames, pair_time_deltas)
from metric_grounding.flow.correspondences import (DENSE_FIELDS, SPARSE_FIELDS,  # noqa: E402
                                                   check_fields, npz_bytes, pair_summary,
                                                   sparse_correspondences)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

# Size estimates for the disk check (measured on the first dev smoke run, rounded up):
# a sparse file of a 375 x 1242 frame is 94 x 310 grid points x 20 B + npz overhead.
SPARSE_BYTES = 600_000
DENSE_BYTES = 7_500_000            # 2 x (375 x 1242 x 2) float32 + overhead
CSV_FIELDS = ["drive", "frame_t", "frame_s", "gap", "dt_s", "height", "width", "n_grid",
              "n_cycle_finite", "flow_median_px", "cycle_median_px", "frac_cycle_lt_1px",
              "ms_flow_ts", "ms_flow_st", "sparse_sha256", "dense_sha256"]


def plan_pairs(n_frames, gaps, max_frames=None):
    """[(s, t, gap)] ordered by t then gap; ``max_frames`` keeps frames t < max_frames."""
    out = []
    for g in gaps:
        out += [(s, t, g) for s, t in causal_pairs(n_frames, g)
                if max_frames is None or t < max_frames]
    return sorted(out, key=lambda p: (p[1], p[2]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["test", "dev"], required=True)
    ap.add_argument("--drives", nargs="*", default=None, help="subset of the split's drives")
    ap.add_argument("--config", default="configs/methods/flow_sea_raft_v1.yaml")
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--gaps", nargs="*", type=int, default=None,
                    help="subset of the config's gaps")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="only pairs whose later frame index is < this (smoke / determinism)")
    ap.add_argument("--no-dense", action="store_true", help="skip dense files even on dev")
    ap.add_argument("--secondary", action="store_true",
                    help="use the secondary (KITTI-fine-tuned) checkpoint of the config")
    ap.add_argument("--margin-gb", type=float, default=10.0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"flow_{args.split}"

    paths = load_yaml(REPO / args.paths)
    protocol_path = (REPO / args.protocol).resolve()
    protocol = load_yaml(protocol_path)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    for p, d in ((protocol_path, protocol), (cfg_path, cfg)):
        if d.get("status") != "frozen":
            raise RuntimeError(f"{p} is not frozen")
    check_disjoint_splits(protocol)
    tsv_path = (REPO / protocol["frame_lists"]["file"]).resolve()
    verify_frame_list_file(tsv_path, protocol["frame_lists"]["file_sha256"])
    tsv = {r["drive"]: r for r in read_frame_list_tsv(tsv_path)}

    gaps = sorted(cfg["pairs"]["gaps"])
    if args.gaps:
        bad = sorted(set(args.gaps) - set(gaps))
        if bad:
            raise ValueError(f"gaps {bad} not in the config ({gaps})")
        gaps = sorted(set(args.gaps))
    dense_gaps = set()
    if args.split in cfg["dense"]["splits"] and not args.no_dense:
        dense_gaps = set(cfg["dense"]["gaps"]) & set(gaps)
    sp_cfg = cfg["sparse"]
    stride, offset = int(sp_cfg["stride_px"]), int(sp_cfg["offset_px"])
    model_cfg = cfg["secondary_model"] if args.secondary else cfg["model"]
    weights = REPO / paths["flow_weights"][model_cfg["weights_key"]]
    eval_cfg = REPO / cfg["model"]["eval_cfg"]
    if sha256_file(eval_cfg) != cfg["model"]["eval_cfg_sha256"]:
        raise RuntimeError(f"{eval_cfg}: SHA256 differs from the config")
    if int(cfg["model"]["batch_size"]) != 1:
        raise ValueError("only batch_size 1 is implemented")

    drives = select_drives(protocol, args.split, args.drives)
    root = Path(paths["kitti_raw_root"])
    plan, drive_info, frames_of = {}, {}, {}
    for d in drives:
        df = list_drive_frames(root, d, camera=protocol["camera"])  # no Velodyne lookup
        check_drive_frames(d, df.frames, df.frames_sha256(), tsv[d])
        plan[d] = plan_pairs(len(df), gaps, args.max_frames)
        frames_of[d] = df
        drive_info[d] = {"date": df.date, "frames_on_disk": len(df),
                         "frames_on_disk_sha256": df.frames_sha256(), "pairs": len(plan[d])}
    n_pairs = sum(len(v) for v in plan.values())
    n_dense = sum(1 for v in plan.values() for p in v if p[2] in dense_gaps)

    def needed_bytes(n_sp, n_de):
        return n_sp * SPARSE_BYTES + n_de * DENSE_BYTES + int(args.margin_gb * 1e9)

    out_root = REPO / paths["outputs_root"]
    needed = needed_bytes(n_pairs, n_dense)
    free_before = check_free_space(out_root, needed)

    config = {"stage": "flow", "work_item": "T7", "split": args.split, "drives": drives,
              "gaps": gaps, "dense_gaps": sorted(dense_gaps), "max_frames": args.max_frames,
              "secondary": args.secondary, "model_used": model_cfg,
              "method_config_file": str(cfg_path), "method_config_sha256": sha256_file(cfg_path),
              "method_config": cfg,
              "protocol_file": str(protocol_path), "protocol_sha256": sha256_file(protocol_path),
              "frame_list_file": str(tsv_path), "frame_list_sha256": sha256_file(tsv_path),
              "vendored_code": {p.relative_to(REPO).as_posix(): sha256_file(p) for p in sorted(
                  (REPO / "third_party" / "SEA-RAFT").rglob("*"))
                  if p.is_file() and "__pycache__" not in p.parts},
              "paths": paths}
    run_dir = make_run_dir(out_root, name)
    log = logging.getLogger("run_flow")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    log.info("split %s, %d drives, gaps %s (dense %s), %d pairs (%d dense)", args.split,
             len(drives), gaps, sorted(dense_gaps), n_pairs, n_dense)
    log.info("disk: %.1f GB free, %.1f GB needed (estimate + margin)", free_before / 1e9,
             needed / 1e9)

    dirs, files = method_guard_paths(paths, protocol, out_root, keep=[run_dir])
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    manifest = None
    status = "failed"
    inputs, summary, all_ids = {}, {}, []
    gpu, det = {}, {}
    t_start = time.perf_counter()
    try:
        with guard:
            import cv2
            import torch
            from metric_grounding.flow.sea_raft import SeaRaft, set_deterministic
            det = set_deterministic(torch)
            model = SeaRaft(weights, eval_cfg, expected_sha256=model_cfg["weights_sha256"])
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={"sea_raft": weights})
            log.info("model: %s", model.describe())
            torch.cuda.reset_peak_memory_stats()

            def read_rgb(path: Path) -> np.ndarray:
                data = path.read_bytes()
                inputs[str(path)] = sha256_bytes(data)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"cannot decode {path}")
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            def timed(a, b):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                f, i = model([a], [b])
                return f[0], i[0], 1000.0 * (time.perf_counter() - t0)

            done = 0
            for d in drives:
                n_sp = n_pairs - done
                n_de = sum(1 for dd in drives[drives.index(d):] for p in plan[dd]
                           if p[2] in dense_gaps)
                check_free_space(out_root, needed_bytes(n_sp, n_de))
                df = frames_of[d]
                img_dir = root / d[:10] / d / protocol["camera"] / "data"
                ddir = run_dir / d
                for g in gaps:
                    (ddir / f"sparse_g{g}").mkdir(parents=True, exist_ok=False)
                    if g in dense_gaps:
                        (ddir / f"dense_g{g}").mkdir(parents=True, exist_ok=False)
                pairs = plan[d]
                dts = pair_time_deltas(df, [(s, t) for s, t, _ in pairs]) if pairs else []
                cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

                def image(i):
                    if i not in cache:
                        cache[i] = read_rgb(img_dir / f"{df.frames[i]}.png")
                        while len(cache) > max(gaps) + 1:
                            cache.popitem(last=False)
                    return cache[i]

                t0 = time.perf_counter()
                ms_flow = []
                with open(ddir / "pairs.csv", "w", newline="", encoding="utf-8") as fcsv:
                    w = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS)
                    w.writeheader()
                    for (s, t, g), dt in zip(pairs, dts):
                        it, is_ = image(t), image(s)
                        f_ts, i_ts, ms1 = timed(it, is_)
                        f_st, _, ms2 = timed(is_, it)
                        ms_flow += [ms1, ms2]
                        sp = sparse_correspondences(f_ts, f_st, i_ts, stride, offset)
                        check_fields(sp, SPARSE_FIELDS)
                        b = npz_bytes(sp)
                        (ddir / f"sparse_g{g}" / f"{df.frames[t]}.npz").write_bytes(b)
                        dense_sha = ""
                        if g in dense_gaps:
                            de = {"flow_ts": f_ts, "flow_st": f_st}
                            check_fields(de, DENSE_FIELDS)
                            bd = npz_bytes(de)
                            (ddir / f"dense_g{g}" / f"{df.frames[t]}.npz").write_bytes(bd)
                            dense_sha = sha256_bytes(bd)
                        row = {"drive": d, "frame_t": df.frames[t], "frame_s": df.frames[s],
                               "gap": g, "dt_s": f"{dt:.6f}", "height": it.shape[0],
                               "width": it.shape[1], "ms_flow_ts": f"{ms1:.2f}",
                               "ms_flow_st": f"{ms2:.2f}", "sparse_sha256": sha256_bytes(b),
                               "dense_sha256": dense_sha}
                        for k, v in pair_summary(sp).items():
                            row[k] = v if isinstance(v, int) else f"{v:.6g}"
                        w.writerow(row)
                        all_ids.append(f"{d}/{df.frames[t]}/g{g}")
                        done += 1
                        if done % 500 == 0:
                            log.info("%d / %d pairs", done, n_pairs)
                dt_drive = time.perf_counter() - t0
                summary[d] = dict(drive_info[d], seconds=round(dt_drive, 3),
                                  ms_per_pair=round(1000 * dt_drive / max(1, len(pairs)), 2),
                                  ms_per_flow_median=round(float(np.median(ms_flow)), 2)
                                  if ms_flow else None)
                log.info("%s: %d pairs, %.1f s (%.0f ms/pair, flow median %.1f ms)", d,
                         len(pairs), dt_drive, summary[d]["ms_per_pair"],
                         summary[d]["ms_per_flow_median"] or float("nan"))
            gpu = {"peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                   "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                   "name": torch.cuda.get_device_name(0)}
            (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1),
                                                       encoding="utf-8")
        (run_dir / "pairs.txt").write_text("".join(f"{i}\n" for i in all_ids),
                                           encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("flow stage failed")
        raise
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={})
        manifest["frame_list"] = {"count": len(all_ids), "sha256": sha256_lines(all_ids),
                                  "unit": "pair <drive>/<frame_t>/g<gap>"}
        written = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())
        manifest["extra"] = {
            "summary": summary,
            "pairs_planned": n_pairs, "dense_planned": n_dense,
            "disk": {"free_bytes_before": free_before, "needed_bytes_estimate": needed,
                     "bytes_written": written},
            "gpu": gpu, "determinism_settings": det,
            "wall_seconds": round(time.perf_counter() - t_start, 1),
            "gt_guard": {"forbidden_dirs": guard.forbidden_dirs,
                         "forbidden_files": sorted(guard.forbidden_files),
                         "blocked_open_attempts": guard.blocked,
                         "eval_package_imported": any(
                             m.startswith("metric_grounding.eval") for m in sys.modules)},
            "input_files": len(inputs),
        }
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
