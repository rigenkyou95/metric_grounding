"""Single-frame road-plane estimates M2, M2-band and M2-McC (E-A1; method stage, GT guard).

Inputs: a completed candidate run (stored raw DA V2 output ``depth_rel/<frame>.npy`` and
TwinLiteNet++ masks ``masks/<frame>.npz`` per drive, ``candidate_per_frame.csv`` for the frame
list) and the experiment config (``configs/experiments/e_a1_depth_plane.yaml``). Intrinsics
come from the KITTI calibration of the drive's date (``P_rect_02``).

The whole run happens inside ``GroundTruthGuard``: Velodyne and OXTS of every drive, the GT
cache, the O2 / E1 evaluation runs named in the config, the legacy GT cache and monodepth2's
``gt_depths.npz`` cannot be opened, and no evaluation code may be imported.

Usage:
    python scripts/run_plane_estimates.py --config configs/experiments/e_a1_depth_plane.yaml
        [--candidates outputs/<run>] [--drives <drive> ...] [--name plane_estimates]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, per_frame.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.sequences import ground_truth_dirs  # noqa: E402
from metric_grounding.geometry.plane_estimates import (estimate_m2, estimate_m2_mcc,  # noqa: E402
                                                       flatten, nominal_band_rows)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_guard(paths, cfg, drives) -> GroundTruthGuard:
    dirs = []
    for d in drives:
        dirs += ground_truth_dirs(paths["kitti_raw_root"], d, include_oxts=True)
    inp = cfg["inputs"]
    for key in ("gt_cache_run", "o2_run", "e1_oracle_extrinsics_run", "e1_h2h3_run",
                "plane3d_extrinsics_run"):
        dirs.append(REPO / inp[key])
    # every other LiDAR-derived run directory (GT caches, O2, oracle extrinsics, E1 evaluations)
    out_root = REPO / paths["outputs_root"]
    for pat in ("*gt_cache*", "*oracle_plane*", "*oracle_extrinsics*", "*e1_h2h3*",
                "*gt_legacy_v1*", "*e_a1_eval*"):
        dirs += [p for p in sorted(out_root.glob(pat)) if p.is_dir()]
    dirs.append(Path(paths["legacy"]["cached_gt_depth"]))
    files = [paths["monodepth2"]["eigen_gt_depths"]]
    return GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/experiments/e_a1_depth_plane.yaml")
    ap.add_argument("--candidates", default=None,
                    help="candidate run (default: inputs.candidates_run of the config)")
    ap.add_argument("--drives", nargs="*", default=None, help="subset of drives (debugging)")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="plane_estimates")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    cand_dir = (REPO / (args.candidates or cfg["inputs"]["candidates_run"])).resolve()
    cand_cfg = load_yaml(cand_dir / "config.yaml")
    drives = list(cand_cfg["sequences"])
    if args.drives:
        missing = set(args.drives) - set(drives)
        if missing:
            raise ValueError(f"drives not in the candidate run: {sorted(missing)}")
        drives = [d for d in drives if d in args.drives]
    H = float(cfg["camera_prior"]["H_m"])
    clip = float(cfg["camera_prior"]["raw_clip_min"])
    m2c, bandc, mccc = cfg["methods"]["m2"], cfg["methods"]["m2_band"], cfg["methods"]["m2_mcc"]
    config = {"stage": "plane_estimates", "experiment": "E-A1",
              "experiment_config": str(cfg_path),
              "experiment_config_sha256": sha256_file(cfg_path),
              "experiment_config_content": cfg,
              "candidates_run": str(cand_dir),
              "candidates_manifest_sha256": sha256_file(cand_dir / "manifest.json"),
              "drives": drives, "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_plane_estimates")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")

    guard = build_guard(paths, cfg, drives)
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=int(mccc["lmeds_seed"]))
    status, rows, ids, inputs = "failed", [], [], {}
    timing = {"m2": [], "m2_band": [], "m2_mcc": []}
    try:
        with guard:
            root = Path(paths["kitti_raw_root"])
            for d in drives:
                date = d[:10]
                intr = load_kitti_calib(root / date).intrinsics()
                frames = [r["frame"] for r in read_csv(cand_dir / d / "candidate_per_frame.csv")]
                inputs[str(cand_dir / d / "candidate_per_frame.csv")] = sha256_file(
                    cand_dir / d / "candidate_per_frame.csv")
                band = None
                for fr in frames:
                    raw_p = cand_dir / d / "depth_rel" / f"{fr}.npy"
                    msk_p = cand_dir / d / "masks" / f"{fr}.npz"
                    inputs[str(raw_p)] = sha256_file(raw_p)
                    inputs[str(msk_p)] = sha256_file(msk_p)
                    raw = np.load(raw_p)
                    road = np.load(msk_p)["road"]
                    if band is None:
                        band = nominal_band_rows(intr["fy"], intr["cy"], H,
                                                 *map(float, bandc["band_m"]), raw.shape[0])
                    fid = f"{d}/{fr}"
                    row = {"drive": d, "date": date, "frame": fr}
                    t0 = time.perf_counter()
                    m2 = estimate_m2(raw, road, intr, H, int(m2c["min_road_pixels"]),
                                     stride=int(m2c["stride"]))
                    t1 = time.perf_counter()
                    mb = estimate_m2(raw, road, intr, H, int(bandc["min_road_pixels"]),
                                     stride=int(bandc["stride"]), row_select=band)
                    t2 = time.perf_counter()
                    mc = estimate_m2_mcc(raw, road, intr, H, int(mccc["min_road_pixels"]),
                                         clip, int(mccc["lmeds_samples"]),
                                         int(mccc["lmeds_seed"]), fid,
                                         stride=int(mccc["stride"]))
                    t3 = time.perf_counter()
                    timing["m2"].append(t1 - t0)
                    timing["m2_band"].append(t2 - t1)
                    timing["m2_mcc"].append(t3 - t2)
                    row.update(flatten("m2_", m2))
                    row.update(flatten("m2band_", mb))
                    row.update(flatten("mcc_", mc))
                    rows.append(row)
                    ids.append(fid)
                n = [r for r in rows if r["drive"] == d]
                log.info("%s: %d frames, M2 valid %d, band valid %d, McC valid %d", d, len(n),
                         sum(r["m2_valid"] for r in n), sum(r["m2band_valid"] for r in n),
                         sum(r["mcc_valid"] for r in n))
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1),
                                                   encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    except Exception:
        log.exception("plane estimates failed")
        raise
    finally:
        manifest["extra"] = {
            "gt_guard": {"forbidden_dirs": guard.forbidden_dirs,
                         "forbidden_files": sorted(guard.forbidden_files),
                         "blocked_open_attempts": guard.blocked,
                         "eval_package_imported": any(
                             m.startswith("metric_grounding.eval") for m in sys.modules)},
            "input_files": len(inputs),
            "valid": {k: int(sum(r.get(f"{k}_valid", 0) for r in rows))
                      for k in ("m2", "m2band", "mcc")},
            "frames": len(rows),
            "ms_per_frame_median": {k: (1000 * float(np.median(v)) if v else None)
                                    for k, v in timing.items()},
            "note": "CPU timing (numpy), descriptive",
        }
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
