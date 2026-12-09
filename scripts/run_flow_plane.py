"""Flow-plane estimator M4 and E-A3 depth fits for whole drives (T8; method stage, GT guard).

Two modes:

- ``--grid`` (development drives only): every candidate M4 configuration of the experiment
  config (``m4.grid``: gap x road_select x cycle_max_px x log_b_max) on every pair of the
  split. Output ``per_pair.csv`` (one row per pair and configuration). The development
  selection (``scripts/run_e_a2_e_a3_eval.py --select``) reads it.
- ``--method-config configs/methods/flow_plane_v1.yaml`` (frozen): the selected M4
  configuration on every frame t of the split, plus the E-A3 rows of the experiment config
  (road anchors with the M4 plane, static triangulated points, the four Huber fits, M2 and
  the P5 decomposition). Output ``per_frame.csv`` and ``<drive>/fit_pixels/<frame>.npz``
  (grid rows / columns of the road anchors and static points, static depths).

Inputs: a T7 flow run (``<drive>/sparse_g<gap>/<frame_t>.npz``, SHA256 checked against its
``pairs.csv``) and a T6 sequence-input run (``masks/<frame>.npz``, ``depth_rel/<frame>.npy``).
Intrinsics from the KITTI calibration of the drive's date (``P_rect_02``).

Every worker process runs inside ``GroundTruthGuard`` (``data/seq_inputs.method_guard_paths``:
Velodyne and OXTS of all protocol drives, legacy results, monodepth2 GT, and every entry of
``outputs/`` except the two input runs and this run). Evaluation code cannot be imported.
BLAS threads are fixed to 1 per process (determinism, timing).

Usage (repository root, mg-repro):
    python scripts/run_flow_plane.py --split dev --grid --workers 11 --name flow_plane_grid_dev
    python scripts/run_flow_plane.py --split test --method-config configs/methods/flow_plane_v1.yaml
        [--flow-run outputs/<secondary flow run>] [--no-e-a3] [--gap-override <g>]
        --name flow_plane_test
    (--gap-override: descriptive gap sweep with the frozen gates; labelled in config.yaml)

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, per_pair.csv | per_frame.csv,
    [<drive>/fit_pixels/<frame>.npz]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import itertools  # noqa: E402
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
from metric_grounding.geometry import flow_plane as fp  # noqa: E402
from metric_grounding.geometry.depth_plane_fit import (decompose_b0, fit_raw_plane,  # noqa: E402
                                                       road_samples, solve_ab_given_n)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

CHUNK = 40               # frames per work unit
INIT_MAX_POINTS = 2000   # E-A3 fit: Siegel start subsample cap (experiment config e_a3.fit)
FIT_ROWS = ("m4_scale", "m4_affine", "m4s_scale", "m4s_affine")


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def grid_configs(grid, fixed):
    """[(config_id, gap, M4Config)] in grid order (gap, road_select, cycle, log_b)."""
    out = []
    for gap, rs, cyc, lb in itertools.product(grid["gap"], grid["road_select"],
                                              grid["cycle_max_px"], grid["log_b_max"]):
        cfg = fp.M4Config(road_select=rs, erosion_px=int(fixed["erosion_px"]) if rs ==
                          "eroded_ts" else 0, cycle_max_px=cyc, log_b_max=lb,
                          ransac_threshold_px=float(fixed["ransac_threshold_px"]),
                          ransac_iters=int(fixed["ransac_iters"]), seed=int(fixed["seed"]),
                          min_correspondences=int(fixed["min_correspondences"]),
                          min_inliers=int(fixed["min_inliers"]),
                          min_translation=float(fixed["min_translation"]))
        cid = f"g{gap}_{rs}_c{'none' if cyc is None else cyc}_b{'none' if lb is None else lb}"
        out.append((cid, int(gap), cfg))
    return out


def clean(d):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            v = ""
        if v is None:
            v = ""
        out[k] = v
    return out


# --------------------------------------------------------------------------- worker
_GUARD = None


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def _load_masks(seq_dir, drive, frame, cache):
    if frame not in cache:
        p = seq_dir / drive / "masks" / f"{frame}.npz"
        data = p.read_bytes()
        with np.load(io.BytesIO(data)) as z:
            cache[frame] = (z["road"], sha256_bytes(data), str(p))
    return cache[frame]


def _load_flow(flow_dir, drive, gap, frame, expected):
    p = flow_dir / drive / f"sparse_g{gap}" / f"{frame}.npz"
    data = p.read_bytes()
    h = sha256_bytes(data)
    if expected is not None and h != expected:
        raise RuntimeError(f"{p}: SHA256 {h} != pairs.csv {expected}")
    with np.load(io.BytesIO(data)) as z:
        gf = fp.grid_flow_from_arrays({k: z[k] for k in ("rows", "cols", "flow", "cycle",
                                                          "info")})
    return gf, h, str(p)


def work_grid(job):
    """One chunk of frames of one drive, every grid configuration."""
    (drive, frames, idx, flow_dir, seq_dir, intr, configs, pair_sha) = job
    flow_dir, seq_dir = Path(flow_dir), Path(seq_dir)
    rows, inputs, masks, eroded = [], {}, {}, {}
    gaps = sorted({g for _, g, _ in configs})
    erosion = {c.erosion_px for _, _, c in configs if c.road_select == "eroded_ts"}
    for t in idx:
        ft = frames[t]
        for gap in gaps:
            if t - gap < 0:
                continue
            fs = frames[t - gap]
            gf, h, p = _load_flow(flow_dir, drive, gap, ft, pair_sha.get((gap, ft)))
            inputs[p] = h
            rt, ht, pt = _load_masks(seq_dir, drive, ft, masks)
            rs_, hs, ps = _load_masks(seq_dir, drive, fs, masks)
            inputs[pt], inputs[ps] = ht, hs
            road = {"mask_t": fp.road_selection(gf, rt, rs_, "mask_t"),
                    "mask_ts": fp.road_selection(gf, rt, rs_, "mask_ts")}
            for e in erosion:
                road[("eroded_ts", e)] = fp.road_selection(gf, rt, rs_, "eroded_ts", e)
            for cid, g, cfg in configs:
                if g != gap:
                    continue
                key = (cfg.road_select, cfg.erosion_px) if cfg.road_select == "eroded_ts" \
                    else cfg.road_select
                sel = road[key] & fp.flow_gates(gf, cfg.cycle_max_px, cfg.log_b_max)
                t0 = time.perf_counter()
                res = fp.estimate_m4(gf, sel, intr, cfg,
                                     fp.pair_seed(cfg.seed, f"{drive}/{ft}", gap))
                ms = 1000.0 * (time.perf_counter() - t0)
                row = {"drive": drive, "date": drive[:10], "frame_t": ft, "frame_s": fs,
                       "gap": gap, "config_id": cid, "n_road_grid": int(road[key].sum())}
                row.update(clean(res))
                row["ms"] = round(ms, 2)
                rows.append(row)
    return rows, inputs, list(_GUARD.blocked) if _GUARD else [], \
        any(m.startswith("metric_grounding.eval") for m in sys.modules)


def work_frozen(job):
    """One chunk of frames of one drive: frozen M4 + E-A3 rows."""
    (drive, frames, idx, flow_dir, seq_dir, intr, cfg, gap, pair_sha, e3, H, out_dir) = job
    flow_dir, seq_dir, out_dir = Path(flow_dir), Path(seq_dir), Path(out_dir)
    rows, inputs, masks = [], {}, {}
    static_cfg = fp.StaticConfig.from_dict(e3["static"]) if e3 else None
    z_lo, z_hi = (e3["anchor_range_m"] if e3 else (8.0, 40.0))
    for t in idx:
        ft = frames[t]
        row = {"drive": drive, "date": drive[:10], "frame": ft, "gap": gap}
        rt, ht, pt = _load_masks(seq_dir, drive, ft, masks)
        inputs[pt] = ht
        motion = None
        gf = None
        if t - gap < 0:
            row.update({"m4_valid": 0, "m4_reason": "no_pair"})
        else:
            fs = frames[t - gap]
            row["frame_s"] = fs
            gf, h, p = _load_flow(flow_dir, drive, gap, ft, pair_sha.get((gap, ft)))
            inputs[p] = h
            rs_, hs, ps = _load_masks(seq_dir, drive, fs, masks)
            inputs[ps] = hs
            sel = (fp.road_selection(gf, rt, rs_, cfg.road_select, cfg.erosion_px)
                   & fp.flow_gates(gf, cfg.cycle_max_px, cfg.log_b_max))
            t0 = time.perf_counter()
            res = fp.estimate_m4(gf, sel, intr, cfg, fp.pair_seed(cfg.seed, f"{drive}/{ft}", gap))
            row["m4_ms"] = round(1000.0 * (time.perf_counter() - t0), 2)
            motion = res.get("_motion") if res["valid"] else None
            row.update({f"m4_{k}": v for k, v in clean(res).items()})
        if e3 is not None:
            raw_p = seq_dir / drive / "depth_rel" / f"{ft}.npy"
            data = raw_p.read_bytes()
            inputs[str(raw_p)] = sha256_bytes(data)
            raw = np.load(io.BytesIO(data))
            t0 = time.perf_counter()
            row.update(e_a3_rows(raw, rt, gf, motion, intr, H, z_lo, z_hi, static_cfg,
                                 out_dir / drive / "fit_pixels" / f"{ft}.npz"))
            row["e3_ms"] = round(1000.0 * (time.perf_counter() - t0), 2)
        rows.append(row)
    return rows, inputs, list(_GUARD.blocked) if _GUARD else [], \
        any(m.startswith("metric_grounding.eval") for m in sys.modules)


def e_a3_rows(raw, road_t, gf, motion, intr, H, z_lo, z_hi, static_cfg, fit_path):
    """M2 fit + P5 (always) and, with a valid M4 motion, anchors / static points / fits."""
    out = {}
    rays, vals, _ = road_samples(raw, road_t, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    fit = fit_raw_plane(rays, vals) if len(vals) >= 2000 else None
    out["m2_n_pixels"] = int(len(vals))
    out["m2_valid"] = 0
    if fit is not None:
        dec = decompose_b0(fit.c, H)
        out.update({"m2_cx": float(fit.c[0]), "m2_cy": float(fit.c[1]), "m2_c0": float(fit.c[2]),
                    "m2_a": float(dec["a"]), "m2_pitch_deg": math.degrees(dec["pitch_rad"]),
                    "m2_roll_deg": math.degrees(dec["roll_rad"]),
                    "m2_valid": int(bool(dec["valid"]))})
    for r in FIT_ROWS + ("m4_p5",):
        out[f"{r}_valid"] = 0
    if motion is None or gf is None:
        return out
    if fit is not None:
        p5 = solve_ab_given_n(fit.c, motion.normal, H)
        out.update({"m4_p5_a": p5["a"], "m4_p5_b": p5["b"], "m4_p5_valid": int(p5["a"] > 0)})
    # road anchors on the grid with the M4 plane
    on_road = fp.mask_at(road_t, gf.u0, gf.v0)
    z_plane = fp.plane_depth(gf.u0, gf.v0, intr, motion.pitch_rad, motion.roll_rad, H)
    with np.errstate(invalid="ignore"):
        anc = on_road & np.isfinite(z_plane) & (z_plane >= z_lo) & (z_plane <= z_hi)
    ia = np.nonzero(anc)[0]
    ua, va = gf.u0[ia].astype(np.int64), gf.v0[ia].astype(np.int64)
    ya, xa = raw[va, ua].astype(np.float64), 1.0 / z_plane[ia]
    st = fp.static_points(gf, road_t, intr, motion.R, motion.t, H, static_cfg)
    i_s = st["index"]
    us, vs = gf.u0[i_s].astype(np.int64), gf.v0[i_s].astype(np.int64)
    ys, xs = raw[vs, us].astype(np.float64), 1.0 / st["z"]
    out.update({"n_anchors": int(ia.size), **{f"static_{k}": v for k, v in st.items()
                                              if k.startswith("n_")}})
    pts = {"m4": (xa, ya), "m4s": (np.concatenate([xa, xs]), np.concatenate([ya, ys]))}
    for base, (x, y) in pts.items():
        for kind, affine in (("scale", False), ("affine", True)):
            r = f"{base}_{kind}"
            f = fp.huber_fit_capped(x, y, affine=affine, init_max_points=INIT_MAX_POINTS)
            if f is None:
                out[f"{r}_reason"] = "fit_failed"
                continue
            out.update({f"{r}_a": f.a, f"{r}_b": f.b, f"{r}_n": f.n, f"{r}_sigma": f.sigma,
                        f"{r}_converged": int(f.converged), f"{r}_valid": int(f.a > 0)})
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, anchor_rows=va.astype(np.uint16), anchor_cols=ua.astype(np.uint16),
             static_rows=vs.astype(np.uint16), static_cols=us.astype(np.uint16),
             static_z=st["z"].astype(np.float32))
    with open(fit_path, "xb") as f:
        f.write(buf.getvalue())
    return out


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--config", default="configs/experiments/e_a2_e_a3_flow_plane.yaml")
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grid", action="store_true", help="all candidate configs (dev only)")
    mode.add_argument("--method-config", default=None, help="frozen M4 method config")
    ap.add_argument("--flow-run", default=None, help="override the config's flow run")
    ap.add_argument("--no-e-a3", action="store_true", help="frozen mode: M4 only")
    ap.add_argument("--gap-override", type=int, default=None,
                    help="frozen mode, descriptive gap sweep only: replace the frozen gap")
    ap.add_argument("--drives", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    if args.grid and args.split != "dev":
        raise SystemExit("--grid is for development drives only")

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    inp = cfg["inputs"][args.split]
    flow_dir = (REPO / (args.flow_run or inp["flow_run"])).resolve()
    seq_dir = (REPO / inp["seq_inputs_run"]).resolve()
    for d in (flow_dir, seq_dir):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            raise RuntimeError(f"{d} is not a completed run")
    drives = select_drives(protocol, args.split, args.drives)
    H = float(cfg["camera_prior"]["H_m"])
    fixed = cfg["m4"]["fixed"]

    config = {"stage": "flow_plane", "work_item": "T8", "split": args.split,
              "mode": "grid" if args.grid else "frozen", "drives": drives,
              "experiment_config": str(cfg_path),
              "experiment_config_sha256": sha256_file(cfg_path),
              "experiment_config_content": cfg,
              "flow_run": str(flow_dir), "flow_manifest_sha256": sha256_file(flow_dir / "manifest.json"),
              "flow_run_config": load_yaml(flow_dir / "config.yaml").get("model_used"),
              "seq_inputs_run": str(seq_dir),
              "seq_inputs_manifest_sha256": sha256_file(seq_dir / "manifest.json"),
              "max_frames": args.max_frames, "workers": args.workers,
              "blas_threads": 1, "paths": paths}
    if args.grid:
        configs = grid_configs(cfg["m4"]["grid"], fixed)
        config["grid_configs"] = [c for c, _, _ in configs]
    else:
        mpath = (REPO / args.method_config).resolve()
        mcfg = load_yaml(mpath)
        if mcfg.get("status") != "frozen":
            raise RuntimeError(f"{mpath} is not frozen")
        m4cfg = fp.M4Config.from_dict(mcfg["m4"])
        gap = int(mcfg["gap"])
        if args.gap_override is not None:
            if args.gap_override not in cfg["m4"]["grid"]["gap"]:
                raise SystemExit("--gap-override must be a gap of the grid")
            gap = int(args.gap_override)
            config["gap_override"] = gap
            config["note"] = "descriptive gap sweep: frozen gates with a non-frozen gap"
        config.update({"method_config": str(mpath), "method_config_sha256": sha256_file(mpath),
                       "method_config_content": mcfg})
        e3 = None
        if not args.no_e_a3:
            e3c = cfg["e_a3"]
            e3 = {"static": {k: e3c["static_points"][k] for k in
                             ("cycle_max_px", "epipolar_max_px", "parallax_min_deg",
                              "depth_range_m")},
                  "anchor_range_m": (8.0, 40.0)}
        config["e_a3"] = e3

    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, args.name)
    log = logging.getLogger("run_flow_plane")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    dirs, files = method_guard_paths(paths, protocol, out_root,
                                     keep=[run_dir, flow_dir, seq_dir])
    dirs, files = [str(d) for d in dirs], [str(f) for f in files]
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=int(fixed["seed"]))
    status, rows, inputs, blocked, eval_imported = "failed", [], {}, [], False
    t_start = time.perf_counter()
    main_guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    try:
        with main_guard:
            jobs = []
            root = Path(paths["kitti_raw_root"])
            for d in drives:
                intr = load_kitti_calib(root / d[:10]).intrinsics()
                frames = [r["frame"] for r in read_csv(seq_dir / d / "candidate_per_frame.csv")]
                inputs[str(seq_dir / d / "candidate_per_frame.csv")] = sha256_file(
                    seq_dir / d / "candidate_per_frame.csv")
                pc = read_csv(flow_dir / d / "pairs.csv")
                inputs[str(flow_dir / d / "pairs.csv")] = sha256_file(flow_dir / d / "pairs.csv")
                pair_sha = {(int(r["gap"]), r["frame_t"]): r["sparse_sha256"] for r in pc}
                n = len(frames) if args.max_frames is None else min(len(frames), args.max_frames)
                for s in range(0, n, CHUNK):
                    idx = list(range(s, min(n, s + CHUNK)))
                    if args.grid:
                        jobs.append((work_grid, (d, frames, idx, str(flow_dir), str(seq_dir), intr,
                                                 configs, pair_sha)))
                    else:
                        jobs.append((work_frozen, (d, frames, idx, str(flow_dir), str(seq_dir), intr,
                                                   m4cfg, gap, pair_sha, e3, H, str(run_dir))))
            log.info("%s mode, %d drives, %d work units, %d workers", config["mode"], len(drives),
                     len(jobs), args.workers)
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                     initargs=(dirs, files)) as ex:
                futs = [ex.submit(fn, job) for fn, job in jobs]
                for i, fu in enumerate(futs):
                    r, inp_, blk, ev = fu.result()
                    rows += r
                    inputs.update(inp_)
                    blocked += blk
                    eval_imported |= ev
                    if (i + 1) % 20 == 0 or i + 1 == len(futs):
                        log.info("%d / %d units done (%.0f s)", i + 1, len(futs),
                                 time.perf_counter() - t_start)
        blocked += main_guard.blocked
        name = "per_pair.csv" if args.grid else "per_frame.csv"
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / name, "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        ids = sorted({f"{r['drive']}/{r.get('frame_t', r.get('frame'))}" for r in rows})
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        if blocked or eval_imported:
            raise RuntimeError(f"GT guard: blocked {blocked[:5]}, eval imported {eval_imported}")
        status = "completed"
    except Exception:
        log.exception("flow-plane run failed")
        raise
    finally:
        valid = [int(r.get("valid", r.get("m4_valid", 0)) or 0) for r in rows]
        manifest["extra"] = {
            "gt_guard": {"forbidden_dirs": len(dirs), "forbidden_files": len(files),
                         "blocked_open_attempts": blocked,
                         "eval_package_imported": eval_imported,
                         "note": "guard installed in every worker process"},
            "rows": len(rows), "valid_rows": int(sum(valid)), "input_files": len(inputs),
            "wall_s": round(time.perf_counter() - t_start, 1)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
