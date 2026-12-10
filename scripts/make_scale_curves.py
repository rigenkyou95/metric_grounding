"""Per-frame depth-metric curves over a global scale (T9; evaluation stage, development only).

For a scale-only method the prediction of frame t is ``gamma_t * D_rel_t`` with
``D_rel = 1 / clip(raw, 1e-6)`` (``geometry/alignment.rel_from_raw``). Its metrics on frame t
depend on gamma_t alone, so they can be tabulated once per frame over a grid of log gamma and
read back for any number of filter configurations. This stage does that for the development
drives, so that the M5 development tuning (T9) does not re-read every depth map for every
configuration. The official evaluation (T10) scores predictions exactly, not from these
curves; ``scripts/run_selfcal_eval.py`` checks curve values against exact scores on a sample.

Per evaluated frame (Velodyne scan present, monodepth2 GT, ``standard_eigen``: Garg crop,
1 < gt < 80, clip [1, 80]):
- pixel sets ``all`` (GT mask, raw finite and > 0) and ``road`` (``all`` AND road mask of t);
- grid ``log gamma = log(center) + u``, ``u`` from ``-half_width`` to ``+half_width`` in steps
  of ``step``, with ``center`` = the frame's all-pixel oracle scale (median gt / D_rel);
- AbsRel, RMSE and delta1 at every grid point, float64 computation, stored as float32;
- oracle scales (evaluation side, named ``oracle_*``): ``oracle_all_median`` (D5 definition
  over the ``all`` set), ``oracle_road_median`` and ``oracle_road_huber`` (E1 O3 definition:
  Huber fit of ``raw = a / gt`` on GT road pixels, scale-only).

Refuses ``--split test``: test drives are scored only by the frozen evaluation.

Usage (repository root, mg-repro):
    python scripts/make_scale_curves.py --split dev --workers 6 --name scale_curves_dev

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, per_frame.csv,
    <drive>.npz (frames, center, u grid, curves [frame, set, metric, grid] float32)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.seq_inputs import select_drives  # noqa: E402
from metric_grounding.eval.protocols import STANDARD_EIGEN, standard_eigen_mask  # noqa: E402
from metric_grounding.geometry.alignment import rel_from_raw  # noqa: E402
from metric_grounding.geometry.robust_fit import huber_fit  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

SETS = ("all", "road")
METRICS = ("AbsRel", "RMSE", "delta1")
RAW_CLIP_MIN = 1e-6
O3_MIN_POINTS = 8
SCALE_CHUNK = 64


def scale_curves(gt: np.ndarray, d_rel: np.ndarray, scales: np.ndarray,
                 clip_min: float = 1.0, clip_max: float = 80.0) -> np.ndarray:
    """Metrics of ``s * d_rel`` against ``gt`` for every ``s`` in ``scales``; (3, len(scales)).

    Same definitions as ``eval.metrics.compute_metrics`` (float64, both clipped to
    [clip_min, clip_max], strict delta threshold). ``gt`` and ``d_rel`` are 1-D, already masked.
    """
    g = np.clip(np.asarray(gt, dtype=np.float64), clip_min, clip_max)
    d = np.asarray(d_rel, dtype=np.float64)
    if g.size == 0 or g.shape != d.shape:
        raise ValueError("need equal, non-empty 1-D arrays")
    out = np.empty((3, len(scales)), dtype=np.float64)
    for s0 in range(0, len(scales), SCALE_CHUNK):
        s = np.asarray(scales[s0:s0 + SCALE_CHUNK], dtype=np.float64)[:, None]
        p = np.clip(s * d[None, :], clip_min, clip_max)
        diff = p - g[None, :]
        out[0, s0:s0 + len(s)] = np.mean(np.abs(diff) / g[None, :], axis=1)
        out[1, s0:s0 + len(s)] = np.sqrt(np.mean(diff ** 2, axis=1))
        thr = np.maximum(g[None, :] / p, p / g[None, :])
        out[2, s0:s0 + len(s)] = np.mean(thr < 1.25, axis=1)
    return out


def work_drive(job):
    drive, frames, seq_dir, gt_path, u = job
    seq_dir = Path(seq_dir)
    gtm = load_sparse_maps(gt_path)
    rows, centers, curves, kept, inputs = [], [], [], [], {}
    for ft in frames:
        if ft not in gtm:
            continue
        gt = gtm.dense(ft)
        raw_p = seq_dir / drive / "depth_rel" / f"{ft}.npy"
        mask_p = seq_dir / drive / "masks" / f"{ft}.npz"
        inputs[str(raw_p)] = sha256_file(raw_p)
        inputs[str(mask_p)] = sha256_file(mask_p)
        raw = np.load(raw_p)
        road = np.load(mask_p)["road"] > 0
        d_rel = rel_from_raw(raw, RAW_CLIP_MIN).astype(np.float64)
        base = standard_eigen_mask(gt, STANDARD_EIGEN) & np.isfinite(raw) & (raw > 0)
        sets = {"all": base, "road": base & road}
        row = {"drive": drive, "date": drive[:10], "frame": ft,
               "pixels_all": int(sets["all"].sum()), "pixels_road": int(sets["road"].sum())}
        if row["pixels_all"] < STANDARD_EIGEN.min_valid_pixels:
            row["status"] = "too_few_pixels"
            rows.append(row)
            continue
        g_all, d_all = gt[base].astype(np.float64), d_rel[base]
        center = float(np.median(g_all / d_all))
        row["oracle_all_median"] = center
        if row["pixels_road"] >= O3_MIN_POINTS:
            g_r, d_r = gt[sets["road"]].astype(np.float64), d_rel[sets["road"]]
            row["oracle_road_median"] = float(np.median(g_r / d_r))
            f = huber_fit(1.0 / g_r, raw[sets["road"]].astype(np.float64), affine=False,
                          min_points=O3_MIN_POINTS)
            if f is not None and f.a > 0:
                row["oracle_road_huber"] = float(f.a)
        cur = np.full((len(SETS), len(METRICS), len(u)), np.nan, dtype=np.float32)
        scales = center * np.exp(u)
        for i, s in enumerate(SETS):
            if sets[s].sum() >= STANDARD_EIGEN.min_valid_pixels:
                cur[i] = scale_curves(gt[sets[s]], d_rel[sets[s]], scales).astype(np.float32)
        row["status"] = "ok"
        rows.append(row)
        centers.append(center)
        curves.append(cur)
        kept.append(ft)
    return drive, rows, kept, np.array(centers), np.stack(curves) if curves else None, inputs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--config", default="configs/experiments/t9_selfcal_dev.yaml")
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--drives", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", default="scale_curves_dev")
    args = ap.parse_args()
    if args.split != "dev":
        raise SystemExit("scale curves are for development drives only")

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    cc = cfg["scale_curves"]
    half, step = float(cc["half_width"]), float(cc["step"])
    n = int(round(2 * half / step)) + 1
    u = np.linspace(-half, half, n)
    seq_dir = (REPO / cfg["inputs"]["dev"]["seq_inputs_run"]).resolve()
    gt_dir = (REPO / cfg["inputs"]["gt_cache_run"]).resolve()
    drives = select_drives(protocol, args.split, args.drives)
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("scale_curves")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    config = {"stage": "scale_curves", "work_item": "T9", "split": args.split, "drives": drives,
              "experiment_config": str(cfg_path), "experiment_config_sha256": sha256_file(cfg_path),
              "seq_inputs_run": str(seq_dir),
              "seq_inputs_manifest_sha256": sha256_file(seq_dir / "manifest.json"),
              "gt_cache_run": str(gt_dir),
              "gt_cache_manifest_sha256": sha256_file(gt_dir / "manifest.json"),
              "gt": "monodepth2", "protocol": "standard_eigen", "sets": list(SETS),
              "metrics": list(METRICS), "u_half_width": half, "u_step": step, "u_points": n,
              "paths": paths}
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={})
    status, inputs, rows = "failed", {}, []
    t0 = time.perf_counter()
    try:
        jobs = []
        for d in drives:
            frames = [r["frame"] for r in csv.DictReader(
                open(seq_dir / d / "candidate_per_frame.csv", newline="", encoding="utf-8"))]
            gt_path = gt_dir / d / "monodepth2.npz"
            inputs[str(gt_path)] = sha256_file(gt_path)
            jobs.append((d, frames, str(seq_dir), str(gt_path), u))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for drive, r, kept, centers, curves, inp in ex.map(work_drive, jobs):
                rows += r
                inputs.update(inp)
                with open(run_dir / f"{drive}.npz", "xb") as f:
                    np.savez(f, frames=np.array(kept), center=centers, u=u,
                             curves=curves if curves is not None else np.zeros((0,)),
                             sets=np.array(SETS), metrics=np.array(METRICS))
                log.info("%s: %d frames with curves (%.0f s)", drive, len(kept),
                         time.perf_counter() - t0)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        ids = sorted(f"{r['drive']}/{r['frame']}" for r in rows if r.get("status") == "ok")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    except Exception:
        log.exception("scale curves failed")
        raise
    finally:
        manifest["extra"] = {"wall_s": round(time.perf_counter() - t0, 1), "rows": len(rows),
                             "input_files": len(inputs)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
