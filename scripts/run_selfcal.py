"""M5 filter and M3 baseline over whole drives (T9; method stage, GT guard).

Reads a measurement run (``scripts/run_selfcal_measurements.py``) and runs, causally per drive:

- ``--grid`` (development drives only): every M5 candidate of the experiment config
  (``m5_grid``) and every M3 candidate (``m3_grid``), with the noise constants of a noise
  config (``--noise-config``, identified on development drives by
  ``scripts/run_selfcal_eval.py --identify``). Output: ``grid/<candidate>.npz`` per candidate.
- ``--method-config configs/methods/selfcal_v1.yaml`` (frozen): M5 with the frozen constants,
  plus M2 and the frozen M3 of ``m3_v1.yaml`` (named in the method config). Output
  ``per_frame.csv`` (one row per frame and method).

Every candidate is a pure function of the measurement run and its constants; the loop over a
drive is causal (``selfcal/runner.py``). The run happens inside ``GroundTruthGuard``.

Usage (repository root, mg-repro):
    python scripts/run_selfcal.py --split dev --grid --noise-config configs/experiments/t9_noise_v1.yaml
        --meas-run outputs/<selfcal_meas_dev> --workers 6 --name selfcal_grid_dev
    python scripts/run_selfcal.py --split dev --method-config configs/methods/selfcal_v1.yaml
        --meas-run outputs/<selfcal_meas_dev> --name selfcal_dev

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, grid/*.npz | per_frame.csv
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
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

from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.selfcal import baselines  # noqa: E402
from metric_grounding.selfcal.measurements import DeltaTable, state_from_road  # noqa: E402
from metric_grounding.selfcal.runner import (FlowInput, FrameInputs, M5Config,  # noqa: E402
                                             run_drive)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

OUT_FIELDS = ("initialized", "l", "pitch", "roll", "std_l", "std_l_total", "std_pitch",
              "std_roll")
BLOCKS = ("road", "flow_g1", "flow_g2", "temporal")


# --------------------------------------------------------------------------- inputs
def load_measurements(meas_dir: Path, drive: str):
    with np.load(meas_dir / drive / "measurements.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def frame_inputs(M, gaps, heights=None, flow_override=None):
    """:class:`FrameInputs` of one drive from its measurement arrays.

    ``heights``: optional per-frame H (oracle sanity only). ``flow_override``: optional dict
    gap -> arrays (valid, pitch_rad, roll_rad, std_pitch_rad, std_roll_rad) replacing M4.
    """
    out = []
    lg = M["p8_log_gamma"]
    for i, fr in enumerate(M["frames"]):
        flow = {}
        for g in gaps:
            src = flow_override[g] if flow_override is not None else {
                k: M[f"m4_g{g}_{k}"] for k in ("valid", "pitch_rad", "roll_rad", "std_pitch_rad",
                                               "std_roll_rad")}
            if int(src["valid"][i]):
                flow[int(g)] = FlowInput(True, float(src["pitch_rad"][i]), float(src["roll_rad"][i]),
                                         float(src["std_pitch_rad"][i]),
                                         float(src["std_roll_rad"][i]))
        tab = None
        if int(M["p8_valid"][i]):
            tab = DeltaTable(lg, M["p8_median"][i], M["p8_mad"][i], int(M["p8_n"][i]))
        rv = bool(int(M["road_valid"][i]))
        out.append(FrameInputs(frame=str(fr), dt=float(M["dt"][i]), road_valid=rv,
                               c=M["c"][i] if rv else None, cov_c=M["cov_c"][i] if rv else None,
                               flow=flow, temporal=tab,
                               height=None if heights is None else heights[i]))
    return out


def m2_states(M, H):
    return [state_from_road(M["c"][i], H) if int(M["road_valid"][i]) else None
            for i in range(len(M["frames"]))]


# --------------------------------------------------------------------------- candidates
def m5_candidates(grid, noise):
    out = []
    for gaps, tc, qm, rm, kf in itertools.product(grid["flow_gaps"], grid["temporal_coupling"],
                                                  grid["q_mult"], grid["r_mult"], grid["kappa_f"]):
        cid = f"m5_g{'+'.join(str(g) for g in gaps)}_p8{int(bool(tc))}_q{qm}_r{rm}_k{kf}"
        out.append((cid, m5_config(noise, gaps, tc, qm, rm, kf)))
    return out


def m5_config(noise, gaps, temporal, q_mult, r_mult, kappa_f):
    r = math.sqrt(float(r_mult))
    return M5Config(height=float(noise["H_m"]),
                    q=tuple(float(q_mult) * float(noise[k]) for k in ("q_l", "q_phi", "q_psi")),
                    road_noise=tuple(r * float(noise[k]) for k in ("s_l", "s_phi_r", "s_psi_r")),
                    flow_noise=tuple(r * float(noise[k]) for k in ("s_phi_f", "s_psi_f")),
                    kappa_f=float(kappa_f), flow_gaps=tuple(int(g) for g in gaps),
                    temporal=bool(temporal), s_delta=r * float(noise["s_delta"]),
                    s_logH=float(noise["s_logH"]))


def m3_candidates(grid):
    out = [(f"m3_ema_a{a}", "ema", float(a)) for a in grid["ema_alpha"]]
    out += [(f"m3_rmed_w{w}", "running_median", int(w)) for w in grid["running_median_w"]]
    return out


def run_m3(states, kind, param):
    return baselines.ema(states, param) if kind == "ema" else baselines.running_median(states, param)


# --------------------------------------------------------------------------- workers
def arrays_m5(outs, s_logH):
    n = len(outs)
    a = {k: np.full(n, np.nan) for k in OUT_FIELDS}
    a["initialized"] = np.zeros(n, np.int8)
    for b in BLOCKS:
        a[f"acc_{b}"] = np.zeros(n, np.int8)
        a[f"d2_{b}"] = np.full(n, np.nan)
    for i, o in enumerate(outs):
        if not o.initialized:
            continue
        a["initialized"][i] = 1
        a["l"][i], a["pitch"][i], a["roll"][i] = o.x
        a["std_l"][i] = math.sqrt(max(o.P[0, 0], 0.0))
        a["std_l_total"][i] = math.sqrt(max(o.P[0, 0], 0.0) + s_logH ** 2)
        a["std_pitch"][i] = math.sqrt(max(o.P[1, 1], 0.0))
        a["std_roll"][i] = math.sqrt(max(o.P[2, 2], 0.0))
        for b, info in o.blocks.items():
            a[f"acc_{b}"][i] = int(info["accepted"])
            a[f"d2_{b}"][i] = info["d2"]
    return a


def arrays_m3(states):
    n = len(states)
    a = {k: np.full(n, np.nan) for k in ("l", "pitch", "roll")}
    a["initialized"] = np.zeros(n, np.int8)
    for i, s in enumerate(states):
        if s is not None:
            a["initialized"][i] = 1
            a["l"][i], a["pitch"][i], a["roll"][i] = s
    return a


def work_candidate(job):
    kind, cid, spec, meas_dir, drives, H, out_path = job
    t0 = time.perf_counter()
    per = {}
    for d in drives:
        M = load_measurements(Path(meas_dir), d)
        if kind == "m5":
            outs = run_drive(frame_inputs(M, spec.flow_gaps), spec)
            per[d] = arrays_m5(outs, spec.s_logH)
        else:
            per[d] = arrays_m3(run_m3(m2_states(M, H), spec[0], spec[1]))
        per[d]["frames"] = M["frames"]
    flat = {}
    for d, a in per.items():
        for k, v in a.items():
            flat[f"{d}/{k}"] = v
    with open(out_path, "xb") as f:
        np.savez(f, **flat)
    return cid, round(time.perf_counter() - t0, 2), list(_GUARD.blocked) if _GUARD else [], \
        any(m.startswith("metric_grounding.eval") for m in sys.modules)


_GUARD = None


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


# --------------------------------------------------------------------------- frozen mode
def frozen_rows(M, drive, cfg5, m3spec, H):
    rows = []
    frames = [str(f) for f in M["frames"]]
    outs = run_drive(frame_inputs(M, cfg5.flow_gaps), cfg5)
    m2 = m2_states(M, H)
    m3 = run_m3(m2, m3spec[0], m3spec[1])
    for i, fr in enumerate(frames):
        base = {"drive": drive, "date": drive[:10], "frame": fr}
        r5 = {**base, "method": "m5", **outs[i].as_row(cfg5.s_logH)}
        r5.pop("frame", None)
        r5["frame"] = fr
        rows.append(r5)
        for name, s in (("m2", m2[i]), ("m3", m3[i])):
            r = {**base, "method": name, "initialized": int(s is not None)}
            if s is not None:
                r.update({"l": float(s[0]), "gamma": math.exp(float(s[0])),
                          "pitch_deg": math.degrees(float(s[1])),
                          "roll_deg": math.degrees(float(s[2]))})
            rows.append(r)
    return rows


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--config", default="configs/experiments/t9_selfcal_dev.yaml")
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--meas-run", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grid", action="store_true")
    mode.add_argument("--method-config", default=None)
    ap.add_argument("--noise-config", default=None, help="grid mode: identified noise constants")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    if args.grid and args.split != "dev":
        raise SystemExit("--grid is for development drives only")
    if args.grid and not args.noise_config:
        raise SystemExit("--grid needs --noise-config")

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    meas_dir = (REPO / args.meas_run).resolve()
    mm = json.loads((meas_dir / "manifest.json").read_text(encoding="utf-8"))
    if mm.get("status") != "completed":
        raise RuntimeError(f"{meas_dir} is not completed")
    meas_cfg = load_yaml(meas_dir / "config.yaml")
    if meas_cfg["split"] != args.split:
        raise RuntimeError("measurement run split differs")
    if meas_cfg["experiment_config_sha256"] != sha256_file(cfg_path):
        raise RuntimeError("experiment config changed since the measurement run")
    drives = list(meas_cfg["drives"])
    H = float(cfg["camera_prior"]["H_m"])
    config = {"stage": "selfcal", "work_item": "T9", "split": args.split, "drives": drives,
              "mode": "grid" if args.grid else "frozen",
              "experiment_config": str(cfg_path), "experiment_config_sha256": sha256_file(cfg_path),
              "meas_run": str(meas_dir), "meas_manifest_sha256": sha256_file(meas_dir / "manifest.json"),
              "workers": args.workers, "paths": paths}
    if args.grid:
        npath = (REPO / args.noise_config).resolve()
        noise = load_yaml(npath)["noise"]
        if float(noise["H_m"]) != H:
            raise RuntimeError("noise config H differs from the camera prior")
        cands = [("m5", c, s) for c, s in m5_candidates(cfg["m5_grid"], noise)]
        cands += [("m3", c, (k, p)) for c, k, p in m3_candidates(cfg["m3_grid"])]
        config.update({"noise_config": str(npath), "noise_config_sha256": sha256_file(npath),
                       "noise": noise, "candidates": [c for _, c, _ in cands]})
    else:
        mpath = (REPO / args.method_config).resolve()
        mcfg = load_yaml(mpath)
        if mcfg.get("status") != "frozen":
            raise RuntimeError(f"{mpath} is not frozen")
        m3path = (REPO / mcfg["m3_config"]).resolve()
        m3cfg = load_yaml(m3path)
        if m3cfg.get("status") != "frozen":
            raise RuntimeError(f"{m3path} is not frozen")
        cfg5 = M5Config.from_dict(mcfg["m5"])
        m3spec = (m3cfg["m3"]["variant"], m3cfg["m3"]["param"])
        config.update({"method_config": str(mpath), "method_config_sha256": sha256_file(mpath),
                       "method_config_content": mcfg, "m3_config": str(m3path),
                       "m3_config_sha256": sha256_file(m3path), "m3_config_content": m3cfg})

    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, args.name)
    log = logging.getLogger("run_selfcal")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    dirs, files = method_guard_paths(paths, protocol, out_root, keep=[run_dir, meas_dir])
    dirs, files = [str(d) for d in dirs], [str(f) for f in files]
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={})
    status, blocked, eval_imported, inputs = "failed", [], False, {}
    t0 = time.perf_counter()
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    try:
        with guard:
            for d in drives:
                p = meas_dir / d / "measurements.npz"
                inputs[str(p)] = sha256_file(p)
            if args.grid:
                (run_dir / "grid").mkdir()
                jobs = [(k, c, s, str(meas_dir), drives, H, str(run_dir / "grid" / f"{c}.npz"))
                        for k, c, s in cands]
                with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                         initargs=(dirs, files)) as ex:
                    for i, (cid, sec, blk, ev) in enumerate(ex.map(work_candidate, jobs)):
                        blocked += blk
                        eval_imported |= ev
                        if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                            log.info("%d / %d candidates (%s %.1f s)", i + 1, len(jobs), cid, sec)
            else:
                rows = []
                for d in drives:
                    rows += frozen_rows(load_measurements(meas_dir, d), d, cfg5, m3spec, H)
                    log.info("%s done (%.0f s)", d, time.perf_counter() - t0)
                fields = list(dict.fromkeys(k for r in rows for k in r))
                with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)
                ids = sorted({f"{r['drive']}/{r['frame']}" for r in rows})
                manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        blocked += guard.blocked
        eval_imported |= any(m.startswith("metric_grounding.eval") for m in sys.modules)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        if blocked or eval_imported:
            raise RuntimeError(f"GT guard: blocked {blocked[:5]}, eval imported {eval_imported}")
        status = "completed"
    except Exception:
        log.exception("selfcal run failed")
        raise
    finally:
        manifest["extra"] = {
            "gt_guard": {"forbidden_dirs": len(dirs), "forbidden_files": len(files),
                         "blocked_open_attempts": blocked, "eval_package_imported": eval_imported},
            "wall_s": round(time.perf_counter() - t0, 1)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
