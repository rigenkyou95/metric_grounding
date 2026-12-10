"""Per-frame measurements of the M5 filter (T9; method stage, GT guard).

For every frame t of every drive of a split (config ``configs/experiments/t9_selfcal_dev.yaml``,
section ``measurements``):
- **road** (P3): Huber raw-plane fit ``c`` with covariance on every road-mask pixel of t
  (``geometry/depth_plane_fit.fit_raw_plane``; identical to M2 of E-A1 / T8);
- **flow plane** (P4): M4 with the frozen gates of ``configs/methods/flow_plane_v1.yaml`` for
  each gap of ``measurements.flow_plane.gaps`` (gap 1 = the frozen M4);
- **temporal coupling** (P8): from the gap-1 grid correspondences and the gap-1 M4 motion, the
  median and MAD of the per-point estimates of ``l_t - l_{t-1}`` tabulated over ``l_{t-1}``
  (``selfcal/measurements.delta_table``).

Inputs: the T6 sequence-input run (masks, DA V2 raw) and the T7 flow run named in the config;
intrinsics from the KITTI calibration (``P_rect_02``), frame times from image_02 timestamps.
Every worker runs inside ``GroundTruthGuard`` (Velodyne, OXTS, GT caches, every other run in
``outputs/``); evaluation code cannot be imported. BLAS threads fixed to 1.

Usage (repository root, mg-repro):
    python scripts/run_selfcal_measurements.py --split dev --workers 8 --name selfcal_meas_dev

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, per_frame.csv,
    <drive>/measurements.npz
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths, select_drives  # noqa: E402
from metric_grounding.data.sequences import list_drive_frames  # noqa: E402
from metric_grounding.geometry import flow_plane as fp  # noqa: E402
from metric_grounding.geometry.depth_plane_fit import (decompose_b0, fit_raw_plane,  # noqa: E402
                                                       road_samples)
from metric_grounding.geometry.homography import so3_log  # noqa: E402
from metric_grounding.selfcal.measurements import delta_table  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

CHUNK = 40
ROAD_MIN_PIXELS = 2000                    # config measurements.road.min_pixels
P8_CYCLE_MAX_PX = 0.5                     # config measurements.temporal_coupling
P8_EPIPOLAR_MAX_PX = 1.0
P8_MIN_POINTS = 200
P8_LOG_GAMMA = np.linspace(math.log(10.0), math.log(200.0), 33)


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample of ``img`` at (column u, row v); NaN outside [0, W-1] x [0, H-1]."""
    h, w = img.shape
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    out = np.full(u.shape, np.nan)
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    uu, vv = u[ok], v[ok]
    u0 = np.minimum(np.floor(uu).astype(np.int64), w - 2)
    v0 = np.minimum(np.floor(vv).astype(np.int64), h - 2)
    a, b = uu - u0, vv - v0
    im = np.asarray(img, dtype=np.float64)
    out[ok] = ((1 - a) * (1 - b) * im[v0, u0] + a * (1 - b) * im[v0, u0 + 1]
               + (1 - a) * b * im[v0 + 1, u0] + a * b * im[v0 + 1, u0 + 1])
    return out


def p8_inputs(gf, raw_t, raw_s, intr, motion, height):
    """Per-point (raw_t, raw_s, m) of the P8 points and H t_z (see config)."""
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(gf.cycle) & (gf.cycle <= P8_CYCLE_MAX_PX) \
            & np.isfinite(gf.u1) & np.isfinite(gf.v1)
    idx = np.nonzero(keep)[0]
    x0 = fp.normalize(gf.u0[idx], gf.v0[idx], intr)
    x1 = fp.normalize(gf.u1[idx], gf.v1[idx], intr)
    f = 0.5 * (intr["fx"] + intr["fy"])
    epi = fp.epipolar_distance_px(x0, x1, motion.R, motion.t, f)
    ok = np.isfinite(epi) & (epi <= P8_EPIPOLAR_MAX_PX)
    idx, x0 = idx[ok], x0[ok]
    rt = raw_t[gf.v0[idx].astype(np.int64), gf.u0[idx].astype(np.int64)].astype(np.float64)
    rs = bilinear(raw_s, gf.u1[idx], gf.v1[idx])
    r0 = np.concatenate([x0, np.ones((len(idx), 1))], axis=1)
    m = r0 @ np.asarray(motion.R, dtype=np.float64)[2]
    good = np.isfinite(rt) & (rt > 0) & np.isfinite(rs) & (rs > 0)
    return rt[good], rs[good], m[good], float(height) * float(motion.t[2])


def work(job):
    (drive, frames, dts, idx, flow_dir, seq_dir, intr, m4cfg, gaps, pair_sha, H) = job
    flow_dir, seq_dir = Path(flow_dir), Path(seq_dir)
    inputs, masks, raws = {}, {}, {}

    def load_mask(fr):
        if fr not in masks:
            p = seq_dir / drive / "masks" / f"{fr}.npz"
            data = p.read_bytes()
            inputs[str(p)] = sha256_bytes(data)
            with np.load(io.BytesIO(data)) as z:
                masks[fr] = z["road"]
        return masks[fr]

    def load_raw(fr):
        if fr not in raws:
            p = seq_dir / drive / "depth_rel" / f"{fr}.npy"
            data = p.read_bytes()
            inputs[str(p)] = sha256_bytes(data)
            raws[fr] = np.load(io.BytesIO(data))
        return raws[fr]

    G = len(P8_LOG_GAMMA)
    n = len(idx)
    arr = {"road_valid": np.zeros(n, np.int8), "c": np.full((n, 3), np.nan),
           "cov_c": np.full((n, 3, 3), np.nan), "road_n": np.zeros(n, np.int64),
           "road_sigma": np.full(n, np.nan), "p8_valid": np.zeros(n, np.int8),
           "p8_n": np.zeros(n, np.int64), "p8_median": np.full((n, G), np.nan),
           "p8_mad": np.full((n, G), np.nan)}
    for g in gaps:
        arr.update({f"m4_g{g}_valid": np.zeros(n, np.int8),
                    f"m4_g{g}_pitch_rad": np.full(n, np.nan),
                    f"m4_g{g}_roll_rad": np.full(n, np.nan),
                    f"m4_g{g}_std_pitch_rad": np.full(n, np.nan),
                    f"m4_g{g}_std_roll_rad": np.full(n, np.nan),
                    f"m4_g{g}_t": np.full((n, 3), np.nan),
                    f"m4_g{g}_rotvec": np.full((n, 3), np.nan)})
    rows = []
    for k, t in enumerate(idx):
        ft = frames[t]
        row = {"drive": drive, "date": drive[:10], "frame": ft, "dt": dts[t]}
        t0 = time.perf_counter()
        raw = load_raw(ft)
        road_t = load_mask(ft)
        rays, vals, _ = road_samples(raw, road_t, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
        row["road_pixels"] = int(len(vals))
        fit = fit_raw_plane(rays, vals) if len(vals) >= ROAD_MIN_PIXELS else None
        if fit is not None:
            dec = decompose_b0(fit.c, H)
            arr["c"][k], arr["cov_c"][k] = fit.c, fit.cov
            arr["road_n"][k], arr["road_sigma"][k] = fit.n, fit.sigma
            arr["road_valid"][k] = int(bool(dec["valid"]))
            row.update({"road_valid": int(bool(dec["valid"])), "m2_a": dec["a"],
                        "m2_pitch_deg": math.degrees(dec["pitch_rad"]),
                        "m2_roll_deg": math.degrees(dec["roll_rad"])})
        else:
            row["road_valid"] = 0
        row["road_ms"] = round(1000 * (time.perf_counter() - t0), 2)
        motion1, gf1 = None, None
        for g in gaps:
            pre = f"m4_g{g}"
            if t - g < 0:
                row[f"{pre}_reason"] = "no_pair"
                continue
            fs = frames[t - g]
            p = flow_dir / drive / f"sparse_g{g}" / f"{ft}.npz"
            data = p.read_bytes()
            h = sha256_bytes(data)
            if h != pair_sha[(g, ft)]:
                raise RuntimeError(f"{p}: SHA256 {h} != pairs.csv")
            inputs[str(p)] = h
            with np.load(io.BytesIO(data)) as z:
                gf = fp.grid_flow_from_arrays({q: z[q] for q in ("rows", "cols", "flow", "cycle",
                                                                 "info")})
            sel = (fp.road_selection(gf, road_t, load_mask(fs), m4cfg.road_select,
                                     m4cfg.erosion_px)
                   & fp.flow_gates(gf, m4cfg.cycle_max_px, m4cfg.log_b_max))
            t1 = time.perf_counter()
            res = fp.estimate_m4(gf, sel, intr, m4cfg, fp.pair_seed(m4cfg.seed, f"{drive}/{ft}", g))
            row[f"{pre}_ms"] = round(1000 * (time.perf_counter() - t1), 2)
            row[f"{pre}_valid"] = int(res["valid"])
            row[f"{pre}_reason"] = res["reason"]
            if res.get("_motion") is not None and "pitch_deg" in res:
                row[f"{pre}_pitch_deg"] = res["pitch_deg"]
                row[f"{pre}_roll_deg"] = res["roll_deg"]
            if res["valid"]:
                pm = res["_motion"]
                arr[f"{pre}_valid"][k] = 1
                arr[f"{pre}_pitch_rad"][k] = pm.pitch_rad
                arr[f"{pre}_roll_rad"][k] = pm.roll_rad
                arr[f"{pre}_std_pitch_rad"][k] = math.radians(res["std_pitch_deg"])
                arr[f"{pre}_std_roll_rad"][k] = math.radians(res["std_roll_deg"])
                arr[f"{pre}_t"][k] = pm.t
                arr[f"{pre}_rotvec"][k] = so3_log(pm.R)
                if g == 1:
                    motion1, gf1 = pm, gf
        if motion1 is not None:
            t2 = time.perf_counter()
            rt, rs, m, h_tz = p8_inputs(gf1, raw, load_raw(frames[t - 1]), intr, motion1, H)
            tab = delta_table(rt, rs, m, h_tz, P8_LOG_GAMMA) if rt.size else None
            row["p8_points"] = int(rt.size)
            if tab is not None:
                arr["p8_n"][k] = tab.n_points
                arr["p8_median"][k], arr["p8_mad"][k] = tab.median, tab.mad
                if tab.n_points >= P8_MIN_POINTS:
                    arr["p8_valid"][k] = 1
                    j = int(np.argmin(np.abs(P8_LOG_GAMMA - math.log(45.0))))
                    row["p8_median_at45"] = float(tab.median[j])
            row["p8_valid"] = int(arr["p8_valid"][k])
            row["p8_ms"] = round(1000 * (time.perf_counter() - t2), 2)
        rows.append(row)
        # memory: keep only frames still needed (t-2 .. t)
        for cache in (masks, raws):
            for fr in [f for f in cache if f < frames[max(t - 2, 0)]]:
                del cache[fr]
    return drive, idx, arr, rows, inputs, list(_GUARD.blocked) if _GUARD else [], \
        any(m_.startswith("metric_grounding.eval") for m_ in sys.modules)


_GUARD = None


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--config", default="configs/experiments/t9_selfcal_dev.yaml")
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--drives", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    inp = cfg["inputs"][args.split]
    flow_dir = (REPO / inp["flow_run"]).resolve()
    seq_dir = (REPO / inp["seq_inputs_run"]).resolve()
    for d in (flow_dir, seq_dir):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            raise RuntimeError(f"{d} is not a completed run")
    mcfg_path = (REPO / cfg["measurements"]["flow_plane"]["method_config"]).resolve()
    mcfg = load_yaml(mcfg_path)
    if mcfg.get("status") != "frozen":
        raise RuntimeError(f"{mcfg_path} is not frozen")
    m4cfg = fp.M4Config.from_dict(mcfg["m4"])
    gaps = [int(g) for g in cfg["measurements"]["flow_plane"]["gaps"]]
    if int(mcfg["gap"]) != 1 or gaps[0] != 1:
        raise RuntimeError("gap 1 must be the frozen M4 gap")
    H = float(cfg["camera_prior"]["H_m"])
    drives = select_drives(protocol, args.split, args.drives)
    config = {"stage": "selfcal_measurements", "work_item": "T9", "split": args.split,
              "drives": drives, "experiment_config": str(cfg_path),
              "experiment_config_sha256": sha256_file(cfg_path),
              "flow_plane_config": str(mcfg_path), "flow_plane_config_sha256": sha256_file(mcfg_path),
              "gaps": gaps, "H": H, "road_min_pixels": ROAD_MIN_PIXELS,
              "p8": {"cycle_max_px": P8_CYCLE_MAX_PX, "epipolar_max_px": P8_EPIPOLAR_MAX_PX,
                     "min_points": P8_MIN_POINTS, "log_gamma_grid": P8_LOG_GAMMA.tolist()},
              "flow_run": str(flow_dir), "flow_manifest_sha256": sha256_file(flow_dir / "manifest.json"),
              "seq_inputs_run": str(seq_dir),
              "seq_inputs_manifest_sha256": sha256_file(seq_dir / "manifest.json"),
              "max_frames": args.max_frames, "workers": args.workers, "blas_threads": 1,
              "paths": paths}
    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, args.name)
    log = logging.getLogger("selfcal_meas")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    dirs, files = method_guard_paths(paths, protocol, out_root, keep=[run_dir, flow_dir, seq_dir])
    dirs, files = [str(d) for d in dirs], [str(f) for f in files]
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=int(m4cfg.seed))
    status, rows, inputs, blocked, eval_imported = "failed", [], {}, [], False
    t_start = time.perf_counter()
    main_guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    try:
        with main_guard:
            jobs, per_drive = [], {}
            root = Path(paths["kitti_raw_root"])
            for d in drives:
                intr = load_kitti_calib(root / d[:10]).intrinsics()
                frames = [r["frame"] for r in read_csv(seq_dir / d / "candidate_per_frame.csv")]
                inputs[str(seq_dir / d / "candidate_per_frame.csv")] = sha256_file(
                    seq_dir / d / "candidate_per_frame.csv")
                df = list_drive_frames(root, d)
                if list(df.frames) != frames:
                    raise RuntimeError(f"{d}: frame list differs from the image_02 frames")
                ts_p = root / d[:10] / d / "image_02" / "timestamps.txt"
                inputs[str(ts_p)] = sha256_file(ts_p)
                dts = [0.0] + [float(x) for x in np.diff(df.timestamps)]
                pc = read_csv(flow_dir / d / "pairs.csv")
                inputs[str(flow_dir / d / "pairs.csv")] = sha256_file(flow_dir / d / "pairs.csv")
                pair_sha = {(int(r["gap"]), r["frame_t"]): r["sparse_sha256"] for r in pc}
                n = len(frames) if args.max_frames is None else min(len(frames), args.max_frames)
                per_drive[d] = {"frames": frames[:n], "dt": dts[:n], "parts": []}
                for s in range(0, n, CHUNK):
                    idx = list(range(s, min(n, s + CHUNK)))
                    jobs.append((d, frames, dts, idx, str(flow_dir), str(seq_dir), intr, m4cfg,
                                 gaps, pair_sha, H))
            log.info("%d drives, %d work units, %d workers", len(drives), len(jobs), args.workers)
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                     initargs=(dirs, files)) as ex:
                futs = [ex.submit(work, job) for job in jobs]
                for i, fu in enumerate(futs):
                    d, idx, arr, r, inp_, blk, ev = fu.result()
                    per_drive[d]["parts"].append((idx, arr))
                    rows += r
                    inputs.update(inp_)
                    blocked += blk
                    eval_imported |= ev
                    if (i + 1) % 20 == 0 or i + 1 == len(futs):
                        log.info("%d / %d units done (%.0f s)", i + 1, len(futs),
                                 time.perf_counter() - t_start)
            for d, pdv in per_drive.items():
                parts = sorted(pdv["parts"], key=lambda p: p[0][0])
                out = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
                (run_dir / d).mkdir()
                with open(run_dir / d / "measurements.npz", "xb") as f:
                    np.savez(f, frames=np.array(pdv["frames"]), dt=np.array(pdv["dt"]),
                             p8_log_gamma=P8_LOG_GAMMA, H=np.array(H), gaps=np.array(gaps), **out)
        blocked += main_guard.blocked
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        ids = sorted(f"{r['drive']}/{r['frame']}" for r in rows)
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        if blocked or eval_imported:
            raise RuntimeError(f"GT guard: blocked {blocked[:5]}, eval imported {eval_imported}")
        status = "completed"
    except Exception:
        log.exception("measurement run failed")
        raise
    finally:
        manifest["extra"] = {
            "gt_guard": {"forbidden_dirs": len(dirs), "forbidden_files": len(files),
                         "blocked_open_attempts": blocked, "eval_package_imported": eval_imported,
                         "note": "guard installed in every worker process"},
            "rows": len(rows), "input_files": len(inputs),
            "wall_s": round(time.perf_counter() - t_start, 1)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
