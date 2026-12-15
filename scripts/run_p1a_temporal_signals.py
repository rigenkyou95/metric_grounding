"""P1a method stage: temporal-consistency signals T1, T2, T3 (+ descriptive rows) on a development split. No GT.

Plan ``docs/p1/p1a_temporal_plan.md`` (D-A26), config ``configs/experiments/p1a_temporal.yaml``, signal
definitions in ``verify/temporal.py``. Only existing depth maps and existing road masks are read; no optical
flow or other model runs. Frames of one scene / drive are processed in time order and the output at frame t
depends on frames <= t only (``verify.temporal.SegmentTracker``).

- DDAD dev: depth and road mask on the ``[::4, ::4]`` grid; regions over the whole image. Time order = the
  inference ``per_frame.csv`` order; the run stops if ``sample_idx`` != ``time_rank`` anywhere.
- KITTI dev: full resolution; base region = Garg crop of each frame's actual (H, W); road mask from the
  stage-A sequence inputs (``masks/*.npz``, key ``road``, > 0).

Every worker runs inside ``GroundTruthGuard``: DDAD with ``data/p1_guard.p1_ddad_guard_lists`` (E3 lists plus
every R1 run), KITTI with ``data/seq_inputs.method_guard_paths`` (every earlier run except the inputs).

Usage (mg-repro):
    python scripts/run_p1a_temporal_signals.py --dataset ddad --workers 6
    python scripts/run_p1a_temporal_signals.py --dataset kitti --workers 4

Output: outputs/<YYYYMMDD-HHMMSS>_p1a_temporal_signals_<dataset>/ manifest.json, config.yaml, run.log,
    input_sha256.json, signals_per_frame.csv (one row per variant and frame)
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
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.p1_guard import p1_ddad_guard_lists  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import temporal as tm  # noqa: E402

CONFIG = "configs/experiments/p1a_temporal.yaml"
PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
FIELDS = ["variant", "scene", "frame", "t", "n_road", "delta_road", "T1", "T2", "T3", "T1_scaled",
          "n_full", "delta_full", "T1_full", "n_roi", "delta_roi", "T1_roi"]
_GUARD = None


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_ddad_time_order(rows) -> None:
    """Abort unless every inference row has ``sample_idx == time_rank`` (sample order = time order)."""
    bad = [(r["scene"], r["sample_idx"]) for r in rows if int(r["sample_idx"]) != int(r["time_rank"])]
    if bad:
        raise SystemExit(f"DDAD sample order differs from time order at {len(bad)} frames, e.g. {bad[:3]}")


def unpack_ddad_mask(z) -> np.ndarray:
    h, w = (int(x) for x in z["shape"])
    return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def process_sequence(frame_numbers, frame_names, load_depth, load_road, variants, base_fn):
    """Signals of one scene / drive. ``load_depth(variant, name)`` and ``load_road(name)`` return arrays at the
    working resolution; ``base_fn(h, w)`` the base region (None = whole image). Gaps restart the segment."""
    rows = []
    for seg in tm.segments(frame_numbers):
        trackers = {v: None for v in variants}
        for i in seg:
            name = frame_names[i]
            road = load_road(name)
            for v in variants:
                d = load_depth(v, name)
                if trackers[v] is None:
                    trackers[v] = tm.SegmentTracker(base_region=base_fn(*d.shape))
                elif trackers[v].prev_depth is not None and trackers[v].prev_depth.shape != d.shape:
                    raise ValueError(f"{v} {name}: depth size changed within a segment")
                rows.append({"variant": v, "frame": name, **trackers[v].update(d, road)})
    return rows


def work_ddad(job):
    scene, sids, runs, mask_dir = job
    hashes = {}

    def load_depth(v, sid):
        p = Path(runs[v]) / scene / f"{sid}.npz"
        hashes[str(p)] = sha256_file(p)
        with np.load(p) as z:
            return tm.downsample(z["depth"]).astype(np.float32)

    def load_road(sid):
        p = Path(mask_dir) / scene / f"{sid}.npz"
        hashes[str(p)] = sha256_file(p)
        with np.load(p) as z:
            return tm.downsample(unpack_ddad_mask(z))

    nums = [int(s) for s in sids]
    rows = process_sequence(nums, sids, load_depth, load_road, list(runs), lambda h, w: None)
    for r in rows:
        r["scene"] = scene
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return rows, hashes, blocked, ev


def work_kitti(job):
    drive, frames, runs, seq_dir = job
    hashes = {}

    def load_depth(v, fr):
        p = Path(runs[v]) / drive / f"{fr}.npy"
        hashes[str(p)] = sha256_file(p)
        return np.load(p).astype(np.float32)

    def load_road(fr):
        p = Path(seq_dir) / drive / "masks" / f"{fr}.npz"
        hashes[str(p)] = sha256_file(p)
        with np.load(p) as z:
            return np.asarray(z["road"]) > 0

    nums = [int(f) for f in frames]
    rows = process_sequence(nums, frames, load_depth, load_road, list(runs), tm.garg_mask)
    for r in rows:
        r["scene"] = drive
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return rows, hashes, blocked, ev


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    D = C[a.dataset]
    variants = list(C["variants"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    out_root = REPO / paths["outputs_root"]
    inputs, jobs = {}, []
    if a.dataset == "ddad":
        runs = {v: str((REPO / D["inference_runs"][v]).resolve()) for v in variants}
        mask_dir = (REPO / D["road_masks_run"]).resolve()
        completed(mask_dir)
        order = None
        for v, rd in runs.items():
            m = completed(Path(rd))
            pf = Path(rd) / "per_frame.csv"
            if m["extra"]["per_frame_csv_sha256"] != sha256_file(pf):
                raise SystemExit(f"{rd}: per_frame.csv changed")
            rows = read_csv(pf)
            check_ddad_time_order(rows)
            keys = [(r["scene"], f"{int(r['sample_idx']):04d}") for r in rows]
            if order is None:
                order = keys
            elif keys != order:
                raise SystemExit(f"{v}: frame order differs from {variants[0]}")
            inputs[str(Path(rd) / "manifest.json")] = sha256_file(Path(rd) / "manifest.json")
            inputs[str(pf)] = sha256_file(pf)
        inputs[str(mask_dir / "manifest.json")] = sha256_file(mask_dir / "manifest.json")
        by = {}
        for sc, sid in order:
            by.setdefault(sc, []).append(sid)
        if len(order) != int(D["frames"]) or len(by) != int(D["scenes"]):
            raise SystemExit("unexpected number of DDAD frames or scenes")
        jobs = [(sc, sids, runs, str(mask_dir)) for sc, sids in by.items()]
        ids = [f"{sc}/{sid}" for sc, sid in order]
        worker = work_ddad
        cfg_extra = {"inference_runs": runs, "road_masks_run": str(mask_dir)}
    else:
        runs = {v: str((REPO / D["depth_runs"][v]).resolve()) for v in variants}
        seq_dir = (REPO / D["seq_inputs"]).resolve()
        ids = [x.strip() for x in (seq_dir / "frames.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(ids) != int(D["frames"]):
            raise SystemExit("unexpected number of KITTI frames")
        for v, rd in runs.items():
            completed(Path(rd))
            got = sorted(f"{r['drive']}/{r['frame']}" for r in read_csv(Path(rd) / "per_frame.csv"))
            if got != sorted(ids):
                raise SystemExit(f"{v}: frame list differs from frames.txt")
            inputs[str(Path(rd) / "manifest.json")] = sha256_file(Path(rd) / "manifest.json")
        inputs[str(seq_dir / "frames.txt")] = sha256_file(seq_dir / "frames.txt")
        by = {}
        for fid in ids:
            dr, fr = fid.split("/")
            by.setdefault(dr, []).append(fr)
        for dr in by:
            by[dr].sort(key=int)
        jobs = [(dr, frs, runs, str(seq_dir)) for dr, frs in by.items()]
        worker = work_kitti
        cfg_extra = {"depth_runs": runs, "seq_inputs": str(seq_dir)}

    name = a.name or f"p1a_temporal_signals_{a.dataset}"
    run_dir = make_run_dir(out_root, name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("p1a_signals")
    cfg = {"stage": "p1a_temporal_signals", "dataset": a.dataset, "config_file": CONFIG,
           "config_sha256": sha256_file(REPO / CONFIG), "variants": variants,
           "constants": {"min_pixels": tm.MIN_PIXELS, "window": tm.WINDOW, "min_window_values": tm.MIN_WINDOW_VALUES,
                         "t3_ddof": 0, "roi_fractions": list(tm.ROI_FRACTIONS),
                         "ddad_stride": tm.DDAD_STRIDE if a.dataset == "ddad" else None},
           "region": "whole image" if a.dataset == "ddad" else "Garg crop of the actual (H, W)", **cfg_extra}
    dump_yaml(cfg, run_dir / "config.yaml")
    if a.dataset == "ddad":
        dirs, files = p1_ddad_guard_lists(paths, out_root)
    else:
        keep = [run_dir, seq_dir, *[Path(r) for r in runs.values()]]
        dirs, files = method_guard_paths(paths, load_yaml(REPO / PROTOCOL), out_root, keep=keep)
    dirs, files = [str(x) for x in dirs], [str(x) for x in files]
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO)
    status, rows, blocked, ev_any = "failed", [], [], False
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for i, (rws, hs, bl, ev) in enumerate(ex.map(worker, jobs)):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%d / %d sequences (%s)", i + 1, len(jobs), jobs[i][0])
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        if len(rows) != len(ids) * len(variants):
            raise RuntimeError("row count differs from frames x variants")
        with open(run_dir / "signals_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows({k: r[k] for k in FIELDS} for r in rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows),
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             **({"signals_csv_sha256": sha256_file(run_dir / "signals_per_frame.csv")}
                                if (run_dir / "signals_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
