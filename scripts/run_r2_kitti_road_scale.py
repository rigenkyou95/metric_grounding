"""R2: single-frame F1 road-plane scale (signal S1) for one KITTI inference run (method side, CPU).

Plan ``docs/r2/r2_kitti_plan.md`` (steps 2 and 5). The F1 estimator of D-A16b, unchanged
(``geometry.fm_road_scale.estimate_fm_plane_scale``, H = 1.65 m, the same constants as
``scripts/run_fm_road_scale.py``); intrinsics ``P_rect_02`` of the drive's date; road masks of the
TwinLiteNet++ sequence-inputs run of the role. S1 = |log f1_s| uses only the single-frame scale, so the
frame list may be sparse (Eigen test). Every worker runs inside ``GroundTruthGuard`` with
``method_guard_paths``: every earlier run except the inference run and the sequence-inputs run is unreadable.

Usage (mg-repro):
    python scripts/run_r2_kitti_road_scale.py --fm-run outputs/<run> --frames dev --workers 8
    python scripts/run_r2_kitti_road_scale.py --fm-run outputs/<run> --frames test --preregistration docs/r2/r2_kitti_preregistration.md

Output: outputs/<YYYYMMDD-HHMMSS>_r2_kitti_f1_<variant>_<frames>/ manifest.json, config.yaml, run.log,
    input_sha256.json, per_frame.csv (drive, frame, f1_* columns)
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
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

import run_fm_road_scale as d16b  # noqa: E402  (constants of D-A16b)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.geometry.fm_road_scale import estimate_fm_plane_scale  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/r2_kitti_v1.yaml"
PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
CHUNK = 40
_GUARD = None


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def variant_of(fm_cfg: dict) -> str:
    cam = "K" if fm_cfg["intrinsics"] == "kitti" else "none"
    return f"{fm_cfg['model']}_{cam}"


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
        r = estimate_fm_plane_scale(np.load(dp), np.load(mp)["road"], intr, d16b.H_M, d16b.MIN_ROAD_PIXELS,
                                    d16b.LMEDS_SAMPLES, d16b.LMEDS_SEED, f"{d}/{fr}", stride=d16b.STRIDE)
        row = {"drive": d, "frame": fr}
        row.update({f"f1_{k}": (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()})
        rows.append(row)
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return d, frames, rows, inputs, blocked, ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fm-run", required=True)
    ap.add_argument("--frames", required=True, choices=["dev", "test"])
    ap.add_argument("--preregistration", default=None, help="required with --frames test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    prereg = None
    if a.frames == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not a.preregistration:
            raise SystemExit("test frames need --preregistration")
        prereg = {"document": a.preregistration, "config": CONFIG,
                  "config_sha256": check_preregistration(REPO, REPO / a.preregistration, REPO / CONFIG)}
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    C = load_yaml(REPO / CONFIG)
    fm_dir = (REPO / a.fm_run).resolve()
    seq_dir = (REPO / C["frames"][a.frames]["seq_inputs"]).resolve()
    for d in (fm_dir, seq_dir):
        if json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("status") != "completed":
            raise SystemExit(f"{d} is not a completed run")
    fm_cfg = load_yaml(fm_dir / "config.yaml")
    if fm_cfg.get("crop_aspect") or fm_cfg.get("pad_rows_like_full"):
        raise SystemExit("cropped / padded inference runs are not allowed")
    variant = variant_of(fm_cfg)
    if variant not in C["variants"]:
        raise SystemExit(f"unknown variant {variant}")
    ids = [f"{r['drive']}/{r['frame']}" for r in read_csv(fm_dir / "per_frame.csv")]
    if len(ids) != int(C["frames"][a.frames]["count"]) or len(set(ids)) != len(ids):
        raise SystemExit(f"inference run has {len(ids)} frames, expected {C['frames'][a.frames]['count']}")
    drives = list(dict.fromkeys(i.split("/")[0] for i in ids))
    by_drive = {d: [i.split("/")[1] for i in ids if i.startswith(d + "/")] for d in drives}

    name = a.name or f"r2_kitti_f1_{variant}_{a.frames}"
    config = {"stage": "r2_kitti_road_scale", "config_file": CONFIG, "variant": variant, "frames": a.frames,
              "fm_run": str(fm_dir), "fm_manifest_sha256": sha256_file(fm_dir / "manifest.json"),
              "seq_inputs_run": str(seq_dir), "seq_inputs_manifest_sha256": sha256_file(seq_dir / "manifest.json"),
              "H_m": d16b.H_M, "min_road_pixels": d16b.MIN_ROAD_PIXELS, "lmeds_samples": d16b.LMEDS_SAMPLES,
              "lmeds_seed": d16b.LMEDS_SEED, "stride": d16b.STRIDE, "workers": a.workers,
              **({"preregistration": prereg} if prereg else {})}
    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, name)
    log = logging.getLogger("r2_f1")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    dirs, files = method_guard_paths(paths, load_yaml(REPO / PROTOCOL), out_root, keep=[run_dir, fm_dir, seq_dir])
    dirs, files = [str(d) for d in dirs], [str(f) for f in files]
    manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO, checkpoints={},
                              seed=d16b.LMEDS_SEED)
    status, rows, inputs, blocked, ev_any = "failed", [], {}, [], False
    t0 = time.perf_counter()
    main_guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    try:
        with main_guard:
            root = Path(paths["kitti_raw_root"])
            jobs = []
            for d in drives:
                intr = load_kitti_calib(root / d[:10]).intrinsics()
                fr = by_drive[d]
                jobs += [(d, fr[s:s + CHUNK], str(fm_dir), str(seq_dir), intr) for s in range(0, len(fr), CHUNK)]
            parts = {}
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
                for i, (d, frs, r, inp, blk, ev) in enumerate(ex.map(work, jobs)):
                    for x in r:
                        parts[f"{d}/{x['frame']}"] = x
                    inputs.update(inp)
                    blocked += blk
                    ev_any |= ev
                    if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                        log.info("%d / %d units (%.0f s)", i + 1, len(jobs), time.perf_counter() - t0)
            rows = [parts[i] for i in ids]
        blocked += main_guard.blocked
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        if blocked or ev_any:
            raise RuntimeError(f"GT guard: blocked {blocked[:5]}, eval imported {ev_any}")
        status = "completed"
    except Exception:
        log.exception("F1 failed")
        raise
    finally:
        manifest["extra"] = {"gt_guard": {"forbidden_dirs": len(dirs), "forbidden_files": len(files),
                                          "blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             "rows": len(rows), "f1_valid": int(sum(1 for r in rows if r.get("f1_valid") == 1)),
                             "wall_s": round(time.perf_counter() - t0, 1),
                             **({"per_frame_csv_sha256": sha256_file(run_dir / "per_frame.csv")}
                                if (run_dir / "per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
