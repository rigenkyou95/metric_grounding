"""V0 method stage: frame-level verification signals S1, S2, S3 (D-A20). No ground truth.

Runs under ``GroundTruthGuard`` (refuses LiDAR, GT caches, legacy results and the evaluation
package). Config: ``configs/experiments/v0_verifier_gate.yaml``.

Inputs (every consumed file is hashed into ``input_sha256.json``; the F1 runs' own records of
the FM depth hashes are checked for the depth files read here):
- ``--scale-runs``: completed ``fm_road_scale`` runs (D-A16b, and the level-9 sensitivity runs);
  S1 = |log f1_s| (NaN where f1_valid = 0).
- ``--unc-runs``: completed ``run_v0_unidepth.py`` runs; S2 = their per-frame sigma statistics.
- ``--s3-setting``: the setting whose four FM depth runs (taken from the scale runs) give S3.

Each row is (setting, model, drive, frame). ``setting`` is ``default`` for the D-A16b runs and
``res<k>`` for UniDepthV2 runs with ``resolution_level`` k.

Output: outputs/<YYYYMMDD-HHMMSS>_v0_signals_dev/
    manifest.json, config.yaml, run.log, input_sha256.json, signals_per_frame.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)
from metric_grounding.verify.signals import (s1_road_inconsistency, s3_per_model,  # noqa: E402
                                             sample_grid)

S2_COLS = ["sigma_full_mean", "sigma_full_p90", "sigma_road_mean", "sigma_road_p90"]
_GUARD = None


def guard_lists(paths, cfg):
    """Forbidden: LiDAR, legacy GT / results, monodepth2 GT, annotated GT, the GT cache run
    and every evaluation run named in the V0 config."""
    legacy = paths["legacy"]
    root = Path(paths["kitti_raw_root"])
    dirs = [legacy["cached_gt_depth"], legacy["reference_primary"],
            *legacy["reference_secondary"].values(), *legacy["cached_dav2_metric"].values(),
            legacy["cached_relative_depth"], *paths["legacy_fm_predictions"].values()]
    dirs += [str(d / "velodyne_points") for date in root.iterdir() if date.is_dir()
             for d in date.iterdir() if d.is_dir()]
    dirs.append(str(Path(paths["e2_0"]["kitti_depth_annotated_zip"]).parent))
    dirs.append(str(Path(paths["e2_0"]["moge_eval_data_root"])))
    dirs += [str(REPO / r) for r in cfg["guard"]["forbidden_runs"]]
    files = [paths["monodepth2"]["eigen_gt_depths"]]
    return [str(d) for d in dirs], [str(f) for f in files]


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed(rd: Path) -> dict:
    m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    if m.get("status") != "completed":
        raise RuntimeError(f"{rd} is not a completed run")
    return m


def setting_of(fm_cfg: dict) -> str:
    lvl = fm_cfg.get("resolution_level")
    return "default" if lvl is None else f"res{lvl}"


def s3_work(job):
    """S3 of one frame from the four depth files; checks each file's recorded SHA256."""
    fid, files = job
    samples, hashes = {}, {}
    for key, (path, expected) in files.items():
        h = sha256_file(path)
        if h != expected:
            raise RuntimeError(f"{path}: SHA256 differs from the F1 run's record")
        hashes[path] = h
        samples[key] = sample_grid(np.load(path))
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return fid, s3_per_model(samples), hashes, blocked, ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale-runs", nargs="+", required=True)
    ap.add_argument("--unc-runs", nargs="+", required=True)
    ap.add_argument("--s3-setting", default="default")
    ap.add_argument("--config", default="configs/experiments/v0_verifier_gate.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="v0_signals_dev")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    if cfg.get("status") != "fixed":
        raise RuntimeError(f"{cfg_path} is not fixed")
    inputs = {}
    scale, unc = {}, {}
    for r in args.scale_runs:
        rd = (REPO / r).resolve()
        completed(rd)
        rc = load_yaml(rd / "config.yaml")
        fm_dir = Path(rc["fm_run"])
        fm_cfg = load_yaml(fm_dir / "config.yaml")
        key = (setting_of(fm_cfg), f"{rc['model']['model']}/{rc['model']['intrinsics']}")
        if key in scale:
            raise RuntimeError(f"two scale runs for {key}")
        for f in ("per_frame.csv", "manifest.json", "input_sha256.json"):
            inputs[str(rd / f)] = sha256_file(rd / f)
        inputs[str(fm_dir / "manifest.json")] = sha256_file(fm_dir / "manifest.json")
        exp = json.loads((rd / "input_sha256.json").read_text(encoding="utf-8"))
        scale[key] = {"run": rd, "fm_run": fm_dir, "rows": read_csv(rd / "per_frame.csv"),
                      "depth_sha": {k: v for k, v in exp.items() if k.endswith(".npy")}}
    for r in args.unc_runs:
        rd = (REPO / r).resolve()
        completed(rd)
        uc = load_yaml(rd / "config.yaml")
        if uc.get("v0_stage") != "v0_unidepth_uncertainty":
            raise RuntimeError(f"{rd} is not a run_v0_unidepth.py run")
        key = (setting_of(uc), f"{uc['model']}/{uc['intrinsics']}")
        if key in unc:
            raise RuntimeError(f"two uncertainty runs for {key}")
        for f in ("per_frame.csv", "manifest.json"):
            inputs[str(rd / f)] = sha256_file(rd / f)
        rows = {f"{x['drive']}/{x['frame']}": x for x in read_csv(rd / "per_frame.csv")}
        # the uncertainty must belong to the depth the scale run used
        sk = scale.get(key)
        if sk is None:
            raise RuntimeError(f"no scale run for {key}")
        for fid, x in rows.items():
            d, fr = fid.split("/")
            p = str(sk["fm_run"] / d / f"{fr}.npy")
            if sk["depth_sha"].get(p) != x["depth_sha256"]:
                raise RuntimeError(f"{key} {fid}: uncertainty run and F1 run differ in depth")
        unc[key] = rows

    frames = [f"{x['drive']}/{x['frame']}" for x in scale[next(iter(scale))]["rows"]]
    if len(frames) != int(cfg["inputs"]["frames"]):
        raise RuntimeError("unexpected number of frames")
    config = {"stage": "v0_signals", "v0_config": str(cfg_path),
              "v0_config_sha256": sha256_file(cfg_path),
              "scale_runs": {f"{s}|{m}": str(v["run"]) for (s, m), v in scale.items()},
              "unc_runs": {f"{s}|{m}": str(REPO / r) for (s, m), r in zip(unc, args.unc_runs)},
              "s3_setting": args.s3_setting, "workers": args.workers, "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_v0_signals")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=0)
    dirs, files = guard_lists(paths, cfg)
    status, out_rows, blocked, ev_imported = "failed", [], [], False
    try:
        # S3 (parallel, guarded workers)
        s3 = {}
        s3_keys = sorted(m for (s, m) in scale if s == args.s3_setting)
        if len(s3_keys) >= 2:
            jobs = []
            for fid in frames:
                d, fr = fid.split("/")
                fl = {}
                for m in s3_keys:
                    p = str(scale[(args.s3_setting, m)]["fm_run"] / d / f"{fr}.npy")
                    fl[m] = (p, scale[(args.s3_setting, m)]["depth_sha"][p])
                jobs.append((fid, fl))
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                     initargs=(dirs, files)) as ex:
                for k, (fid, vals, hashes, bl, ev) in enumerate(ex.map(s3_work, jobs,
                                                                         chunksize=16)):
                    s3[fid] = vals
                    inputs.update(hashes)
                    blocked += bl
                    ev_imported |= ev
                    if (k + 1) % 500 == 0:
                        log.info("S3: %d / %d frames", k + 1, len(jobs))
        # S1, S2
        with GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files) as g:
            for (setting, model), sc in sorted(scale.items()):
                u = unc.get((setting, model))
                for x in sc["rows"]:
                    fid = f"{x['drive']}/{x['frame']}"
                    valid = int(x["f1_valid"]) == 1
                    row = {"setting": setting, "model": model, "drive": x["drive"],
                           "frame": x["frame"], "f1_valid": int(valid),
                           "s_f1": float(x["f1_s"]) if valid else "",
                           "S1": s1_road_inconsistency(float(x["f1_s"]) if valid else float("nan"),
                                                       valid)}
                    for c in S2_COLS:
                        row[f"S2_{c[6:]}"] = float(u[fid][c]) if u is not None else ""
                    row["S3"] = s3[fid][model] if setting == args.s3_setting and fid in s3 else ""
                    out_rows.append(row)
            blocked += list(g.blocked)
        with open(run_dir / "signals_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("signals failed")
        raise
    finally:
        manifest["frame_list"] = {"count": len(frames), "sha256": sha256_lines(frames)}
        manifest["extra"] = {"rows": len(out_rows), "gt_guard": {
            "blocked_open_attempts": blocked,
            "eval_package_imported": ev_imported or any(
                m.startswith("metric_grounding.eval") for m in sys.modules)}}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
