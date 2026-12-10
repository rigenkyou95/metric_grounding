"""Road-plane scale F1 / F2 for one metric foundation model run (method stage, GT guard).

Check ``configs/experiments/fm_road_scale_check.yaml`` (decision D-A16b). Inputs: a completed
``run_fm_inference.py`` run on the development drives (``<drive>/<frame>.npy``, metric
camera-Z depth) and the development sequence inputs (TwinLiteNet++ road masks). Intrinsics:
``P_rect_02`` of the drive's date. H = 1.65 m. No ground truth: every worker runs inside
``GroundTruthGuard`` (Velodyne, OXTS, GT caches and every other run directory are refused).

Usage:
    python scripts/run_fm_road_scale.py --fm-run outputs/<run> --workers 8 --name <name>

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json,
    per_frame.csv (drive, frame, F1 fit columns, s_f1 / s_f2 = causal scales applied)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.geometry.fm_road_scale import (causal_scales,  # noqa: E402
                                                     estimate_fm_plane_scale)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

H_M = 1.65
MIN_ROAD_PIXELS = 2000
LMEDS_SAMPLES = 1000
LMEDS_SEED = 0
STRIDE = 1
CHUNK = 40


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


_GUARD = None


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def work(job):
    d, frames, fm_dir, seq_dir, intr = job
    rows, inputs = [], {}
    for fr in frames:
        dp = Path(fm_dir) / d / f"{fr}.npy"
        mp = Path(seq_dir) / d / "masks" / f"{fr}.npz"
        inputs[str(dp)] = sha256_file(dp)
        inputs[str(mp)] = sha256_file(mp)
        depth = np.load(dp)
        road = np.load(mp)["road"]
        r = estimate_fm_plane_scale(depth, road, intr, H_M, MIN_ROAD_PIXELS, LMEDS_SAMPLES,
                                    LMEDS_SEED, f"{d}/{fr}", stride=STRIDE)
        row = {"drive": d, "frame": fr}
        row.update({f"f1_{k}": (v.item() if isinstance(v, np.generic) else v)
                    for k, v in r.items()})
        rows.append(row)
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return d, frames, rows, inputs, blocked, ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/experiments/fm_road_scale_check.yaml")
    ap.add_argument("--fm-run", required=True)
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    if cfg.get("status") != "fixed":
        raise RuntimeError(f"{cfg_path} is not fixed")
    fm_dir = (REPO / args.fm_run).resolve()
    seq_dir = (REPO / cfg["drives"]["frame_lists_from"]).resolve()
    for d in (fm_dir, seq_dir):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            raise RuntimeError(f"{d} is not a completed run")
    fm_cfg = load_yaml(fm_dir / "config.yaml")
    spec = {"model": fm_cfg["model"], "intrinsics": fm_cfg["intrinsics"]}
    if spec not in [dict(x) for x in cfg["models"]["list"]]:
        raise RuntimeError(f"{spec} is not a model of the check")
    if fm_cfg.get("crop_aspect") or fm_cfg.get("pad_rows_like_full"):
        raise RuntimeError("cropped / padded inference runs are not part of the check")
    seq_frames = [ln.strip() for ln in (seq_dir / "frames.txt").read_text().splitlines()
                  if ln.strip()]
    fm_frames = [f"{r['drive']}/{r['frame']}" for r in read_csv(fm_dir / "per_frame.csv")]
    if sorted(fm_frames) != sorted(seq_frames) or len(seq_frames) != int(cfg["drives"]["frames"]):
        raise RuntimeError("FM run frames differ from the development frame list")
    drives = list(dict.fromkeys(f.split("/")[0] for f in seq_frames))
    by_drive = {d: [f.split("/")[1] for f in seq_frames if f.startswith(d + "/")] for d in drives}

    config = {"stage": "fm_road_scale", "check_config": str(cfg_path),
              "check_config_sha256": sha256_file(cfg_path), "model": spec,
              "fm_run": str(fm_dir), "fm_manifest_sha256": sha256_file(fm_dir / "manifest.json"),
              "seq_inputs_run": str(seq_dir),
              "seq_inputs_manifest_sha256": sha256_file(seq_dir / "manifest.json"),
              "H_m": H_M, "min_road_pixels": MIN_ROAD_PIXELS, "lmeds_samples": LMEDS_SAMPLES,
              "lmeds_seed": LMEDS_SEED, "stride": STRIDE, "drives": drives,
              "workers": args.workers, "paths": paths}
    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, args.name)
    log = logging.getLogger("fm_road_scale")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    dirs, files = method_guard_paths(paths, protocol, out_root, keep=[run_dir, fm_dir, seq_dir])
    dirs, files = [str(d) for d in dirs], [str(f) for f in files]
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=LMEDS_SEED)
    status, rows, inputs, blocked, ev_imported = "failed", [], {}, [], False
    t0 = time.perf_counter()
    main_guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    try:
        with main_guard:
            root = Path(paths["kitti_raw_root"])
            jobs = []
            for d in drives:
                intr = load_kitti_calib(root / d[:10]).intrinsics()
                fr = by_drive[d]
                jobs += [(d, fr[s:s + CHUNK], str(fm_dir), str(seq_dir), intr)
                         for s in range(0, len(fr), CHUNK)]
            parts = {d: {} for d in drives}
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                     initargs=(dirs, files)) as ex:
                for i, (d, frs, r, inp, blk, ev) in enumerate(ex.map(work, jobs)):
                    for x in r:
                        parts[d][x["frame"]] = x
                    inputs.update(inp)
                    blocked += blk
                    ev_imported |= ev
                    if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                        log.info("%d / %d units (%.0f s)", i + 1, len(jobs), time.perf_counter() - t0)
            for d in drives:
                drows = [parts[d][f] for f in by_drive[d]]          # frame order
                s = [x.get("f1_s") if x.get("f1_valid") == 1 else None for x in drows]
                f1, f2 = causal_scales(s)
                for x, a, b in zip(drows, f1, f2):
                    x["s_f1"], x["s_f2"] = a, b
                rows += drows
                log.info("%s: %d frames, F1 valid %d", d, len(drows),
                         sum(v is not None for v in s))
        blocked += main_guard.blocked
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        ids = [f"{r['drive']}/{r['frame']}" for r in rows]
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        if blocked or ev_imported:
            raise RuntimeError(f"GT guard: blocked {blocked[:5]}, eval imported {ev_imported}")
        status = "completed"
    except Exception:
        log.exception("fm road scale failed")
        raise
    finally:
        manifest["extra"] = {
            "gt_guard": {"forbidden_dirs": len(dirs), "forbidden_files": len(files),
                         "blocked_open_attempts": blocked, "eval_package_imported": ev_imported,
                         "note": "guard installed in every worker process"},
            "rows": len(rows), "input_files": len(inputs),
            "f1_valid": int(sum(1 for r in rows if r.get("f1_valid") == 1)),
            "wall_s": round(time.perf_counter() - t0, 1)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
