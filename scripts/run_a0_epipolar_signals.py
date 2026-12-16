"""A0-2 method stage: epipolar structure signals on the KITTI development drives (GT guard, CPU).

Plan ``docs/a0/a0_precheck_plan.md`` Section 4.1 (D-A28), config ``configs/experiments/a0_precheck.yaml``
(``epipolar``), signal definitions in ``verify/epipolar.py``.

Inputs: the clean T7 flow run (``<drive>/sparse_g<gap>/<frame_t>.npz``; SHA256 checked against its
``pairs.csv``; read with the Blueprint A function ``geometry/flow_plane.grid_flow_from_arrays``), the seven
stored KITTI depth runs (``<drive>/<frame>.npy``), the frame list of the T6 sequence-input run, and the
KITTI calibration of the drive's date (``P_rect_02``). For frame t and gap g only the pair (t - g, t) and
the depth maps of frame t are read (causal).

Every worker runs inside ``GroundTruthGuard``: Velodyne and OXTS of every protocol drive, legacy results,
monodepth2 GT, the KITTI annotated depth zip, and every entry of ``outputs/`` except the inputs and this run
(``data/seq_inputs.method_guard_paths``). Evaluation code cannot be imported.

Usage (mg-repro):
    python scripts/run_a0_epipolar_signals.py --workers 4

Output: outputs/<YYYYMMDD-HHMMSS>_a0_epipolar_signals_dev/ manifest.json, config.yaml, run.log,
    input_sha256.json, signals_per_frame.csv (one row per frame, gap and variant),
    geometry/<drive>/g<gap>/<frame>.npz (consistent grid points: inlier, well-conditioned, z_tri, parallax)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.geometry.flow_plane import grid_flow_from_arrays  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import epipolar as ep  # noqa: E402

CONFIG = "configs/experiments/a0_precheck.yaml"
PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
FIELDS = ["drive", "frame", "gap", "variant", "frame_s", "abstain", "abstain_reason", "flow_median_px",
          "flow_median_pairs_csv", "n_grid", "n_consistent", "n_inlier", "n_well_conditioned", "wc_fraction",
          "epipole_u", "epipole_v", "A2", "A2_p75", "n_scored"]
_GUARD = None


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def guard_lists(paths: dict, cfg: dict, run_dir: Path):
    """Forbidden (dirs, files) of the method stage: ``method_guard_paths`` keeping only the inputs and this
    run, plus the KITTI annotated depth zip."""
    E = cfg["epipolar"]
    keep = [run_dir, REPO / E["flow_run"], REPO / E["seq_inputs"], *[REPO / p for p in E["depth_runs"].values()]]
    dirs, files = method_guard_paths(paths, load_yaml(REPO / PROTOCOL), REPO / paths["outputs_root"], keep=keep)
    files = list(files) + [Path(paths["e2_0"]["kitti_depth_annotated_zip"])]
    return [str(x) for x in dirs], [str(x) for x in files]


def _init_worker(dirs, files):
    global _GUARD
    cv2.setNumThreads(1)
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def work(job):
    drive, frames, pairs, flow_dir, depth_runs, intr, cfg_d, gaps, geom_gaps, run_dir = job
    cfg = ep.EpipolarConfig(**cfg_d)
    K = ep.camera_matrix(intr)
    hashes = {}
    flow_dir, run_dir = Path(flow_dir), Path(run_dir)

    def load_flow(g, fr):
        p = flow_dir / drive / f"sparse_g{g}" / f"{fr}.npz"
        data = p.read_bytes()
        h = sha256_bytes(data)
        if h != pairs[g][fr]["sha256"]:
            raise RuntimeError(f"{p}: SHA256 differs from pairs.csv")
        hashes[str(p)] = h
        with np.load(io.BytesIO(data)) as z:
            return grid_flow_from_arrays({k: z[k] for k in ("rows", "cols", "flow", "cycle", "info")})

    def load_depths(fr):
        out = {}
        for v, rd in depth_runs.items():
            p = Path(rd) / drive / f"{fr}.npy"
            hashes[str(p)] = sha256_file(p)
            out[v] = np.load(p)
        return out

    def on_geometry(g, fr, geom):
        if g in geom_gaps and geom["abstain_reason"] != "no_pair":
            d = run_dir / "geometry" / drive / f"g{g}"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"{fr}.npz", "xb") as f:
                np.savez_compressed(f, **ep.geometry_arrays(geom))

    rows = ep.process_drive(frames, pairs, load_flow, load_depths, K, cfg, gaps, on_geometry)
    for r in rows:
        r["drive"] = drive
        p = pairs.get(int(r["gap"]), {}).get(r["frame"])
        r["flow_median_pairs_csv"] = p["flow_median_px"] if p else ""
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return drive, rows, hashes, blocked, ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="a0_epipolar_signals_dev")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    E = C["epipolar"]
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    out_root = REPO / paths["outputs_root"]
    variants = list(C["variants"]["all"])
    if sorted(variants) != sorted(E["depth_runs"]):
        raise SystemExit("variants.all differs from epipolar.depth_runs")
    flow_dir = (REPO / E["flow_run"]).resolve()
    seq_dir = (REPO / E["seq_inputs"]).resolve()
    depth_runs = {v: str((REPO / E["depth_runs"][v]).resolve()) for v in variants}
    inputs = {}
    for d in [flow_dir, *[Path(r) for r in depth_runs.values()]]:
        completed(d)
        inputs[str(d / "manifest.json")] = sha256_file(d / "manifest.json")
    ids = [x.strip() for x in (seq_dir / "frames.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(ids) != int(E["frames"]):
        raise SystemExit("unexpected number of KITTI frames")
    inputs[str(seq_dir / "frames.txt")] = sha256_file(seq_dir / "frames.txt")
    by = {}
    for fid in ids:
        dr, fr = fid.split("/")
        by.setdefault(dr, []).append(fr)
    gaps = [int(g) for g in E["gaps"]]
    geom_gaps = [int(g) for g in E["geometry_gaps"]]
    cfg = ep.EpipolarConfig.from_config(E["method"], int(C["seed"]))
    root = Path(paths["kitti_raw_root"])

    name = a.name
    run_dir = make_run_dir(out_root, name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("a0_signals")
    jobs = []
    for dr in sorted(by):
        frs = sorted(by[dr], key=int)
        pcsv = flow_dir / dr / "pairs.csv"
        inputs[str(pcsv)] = sha256_file(pcsv)
        pairs = {g: {} for g in gaps}
        for r in read_csv(pcsv):
            g = int(r["gap"])
            if g in pairs:
                pairs[g][r["frame_t"]] = {"frame_s": r["frame_s"], "height": int(r["height"]),
                                          "width": int(r["width"]), "sha256": r["sparse_sha256"],
                                          "flow_median_px": float(r["flow_median_px"])}
        cal = root / dr[:10]
        for f in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
            inputs[str(cal / f)] = sha256_file(cal / f)
        intr = load_kitti_calib(cal).intrinsics()
        jobs.append((dr, frs, pairs, str(flow_dir), depth_runs, intr, cfg.__dict__, gaps, geom_gaps, str(run_dir)))
    rc = {"stage": "a0_epipolar_signals", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "variants": variants, "flow_run": str(flow_dir), "seq_inputs": str(seq_dir), "depth_runs": depth_runs,
          "gaps": gaps, "geometry_gaps": geom_gaps, "method": cfg.__dict__, "opencv": cv2.__version__,
          "abstain_reasons": list(ep.ABSTAIN_REASONS)}
    dump_yaml(rc, run_dir / "config.yaml")
    dirs, files = guard_lists(paths, C, run_dir)
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, rows, blocked, ev_any = "failed", [], [], False
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for dr, rws, hs, bl, ev in ex.map(work, jobs):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%s done (%d rows)", dr, len(rws))
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        if len(rows) != len(ids) * len(gaps) * len(variants):
            raise RuntimeError("row count differs from frames x gaps x variants")
        bad = [r for r in rows if r["flow_median_pairs_csv"] != ""
               and abs(r["flow_median_px"] - r["flow_median_pairs_csv"]) > 1e-3 * max(1.0, r["flow_median_pairs_csv"])]
        if bad:
            raise RuntimeError(f"flow median differs from pairs.csv at {len(bad)} rows, e.g. {bad[0]['frame']}")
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
