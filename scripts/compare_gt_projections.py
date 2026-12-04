"""Measure the difference between the legacy_v1 and monodepth2 LiDAR GT (CLAUDE.md 6).

Evaluation-side diagnostic (reads LiDAR). For every frame of the given sequences with an
image and a Velodyne scan, both GT maps are generated here and compared:
- valid pixels (depth > 0) of each, overlap, pixels only in one of them;
- the same overlap after shifting legacy_v1 by (+1 row, +1 col), which isolates the
  ``round - 1`` convention of monodepth2 from the depth definition;
- on co-located points (shifted overlap): depth difference monodepth2 (Velodyne x) minus
  legacy_v1 (camera Z), absolute and relative;
- counts inside the Garg crop with 1 < gt < 80.
If ``--candidates`` is given (a completed L1/L2/L3 candidate run), the paired m1 / DA-V2
Metric evaluation (legacy_paired mask, cached relative depth) is repeated with each GT to
show how much the GT definition alone moves the sequence means.

Usage:
    python scripts/compare_gt_projections.py --candidates outputs/<run>_candidates_l1

Output: outputs/<YYYYMMDD-HHMMSS>_gt_projection_compare/
    manifest.json, config.yaml, run.log, summary.json, <sequence>/per_frame.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_monodepth2 import (project_velodyne_monodepth2,  # noqa: E402
                                                 rect_image_size)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import (drive_dirs, load_velodyne_bin,  # noqa: E402
                                             matched_frames, png_size)
from metric_grounding.eval.crops import crop_mask  # noqa: E402
from metric_grounding.eval.metrics import evaluate_paired_frame, mean_over_frames  # noqa: E402
from metric_grounding.eval.protocols import LEGACY_PAIRED, legacy_paired_mask  # noqa: E402
from metric_grounding.legacy_v1.candidate_depth import scaled_depth_from_raw  # noqa: E402
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

EVAL_KEYS = ("AbsRel", "RMSE", "delta1")


def compare_maps(leg: np.ndarray, md2: np.ndarray) -> dict:
    lv, mv = leg > 0, md2 > 0
    h, w = leg.shape
    # monodepth2 pixel (y, x) corresponds to legacy pixel (y + 1, x + 1).
    lv_s = np.zeros_like(lv)
    lv_s[:-1, :-1] = lv[1:, 1:]
    leg_s = np.zeros_like(leg)
    leg_s[:-1, :-1] = leg[1:, 1:]
    both_s = lv_s & mv
    d = md2[both_s].astype(np.float64) - leg_s[both_s].astype(np.float64)
    rel = d / leg_s[both_s].astype(np.float64)
    eval_region = crop_mask(h, w, "garg")
    return {
        "shape_equal": True,
        "valid_legacy": int(lv.sum()), "valid_md2": int(mv.sum()),
        "overlap_same_pixel": int((lv & mv).sum()),
        "overlap_shifted": int(both_s.sum()),
        "only_md2_shifted": int((mv & ~lv_s).sum()),
        "only_legacy_shifted": int((lv_s & ~mv).sum()),
        "depth_diff_mean_m": float(d.mean()) if d.size else float("nan"),
        "depth_diff_median_m": float(np.median(d)) if d.size else float("nan"),
        "depth_diff_maxabs_m": float(np.abs(d).max()) if d.size else float("nan"),
        "rel_diff_mean": float(rel.mean()) if rel.size else float("nan"),
        "rel_diff_maxabs": float(np.abs(rel).max()) if rel.size else float("nan"),
        "eval_px_legacy": int((eval_region & (leg > 1) & (leg < 80)).sum()),
        "eval_px_md2": int((eval_region & (md2 > 1) & (md2 < 80)).sum()),
    }


def read_candidates(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["frame"]: r for r in csv.DictReader(f)}


def paired_eval(gt, raw, metric, s_geo):
    preds = {"m1": scaled_depth_from_raw(raw, s_geo), "metric": metric}
    mask = legacy_paired_mask(gt, raw, preds)
    return evaluate_paired_frame(gt, preds, mask, clip_min=LEGACY_PAIRED.clip_min_m,
                                 clip_max=LEGACY_PAIRED.clip_max_m,
                                 min_valid_pixels=LEGACY_PAIRED.min_valid_pixels)


def run_sequence(seq, paths, cands, run_dir, inputs, log):
    date_dir, drive_dir = drive_dirs(paths["kitti_raw_root"], seq)
    calib = load_kitti_calib(date_dir)
    md2_shape = rect_image_size(date_dir)
    stems = matched_frames(drive_dir)
    legacy = paths["legacy"]
    raw_dir = Path(legacy["cached_relative_depth"]) / seq / "npy"
    met_dir = Path(legacy["cached_dav2_metric"][seq])
    rows, eval_rows = [], {"legacy_v1": [], "monodepth2": []}
    for stem in stems:
        velo_path = drive_dir / "velodyne_points" / "data" / f"{stem}.bin"
        inputs[str(velo_path)] = sha256_file(velo_path)
        pts = load_velodyne_bin(velo_path)
        h, w = png_size(drive_dir / "image_02" / "data" / f"{stem}.png")
        leg = project_velodyne_legacy_v1(pts, calib, h, w)
        md2 = project_velodyne_monodepth2(pts, calib, md2_shape)
        if leg.shape != md2.shape:
            rows.append({"frame": stem, "shape_equal": False})
            continue
        row = {"frame": stem, **compare_maps(leg, md2)}
        c = cands.get(stem) if cands is not None else None
        met_path = met_dir / f"{stem}_raw_depth_meter.npy"
        if c is not None and c["candidate_valid"] == "1" and met_path.is_file():
            raw = np.load(raw_dir / f"{stem}.npy", allow_pickle=False).astype(np.float64)
            metric = np.load(met_path, allow_pickle=False).astype(np.float64)
            for name, gt in (("legacy_v1", leg), ("monodepth2", md2)):
                out = paired_eval(gt.astype(np.float64), raw, metric, float(c["s_geo"]))
                eval_rows[name].append(out)
                row[f"{name}_common_pixels"] = out["common_pixels"]
                for m in ("m1", "metric"):
                    for k in EVAL_KEYS:
                        row[f"{name}_{m}_{k}"] = out[f"{m}_{k}"]
        rows.append(row)

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "frame", k))
    (run_dir / seq).mkdir()
    with open(run_dir / seq / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    ok = [r for r in rows if r.get("shape_equal")]
    tot = lambda k: int(sum(r[k] for r in ok))  # noqa: E731
    summary = {
        "frames": len(rows), "shape_mismatch_frames": len(rows) - len(ok),
        "md2_image_shape": list(md2_shape),
        "valid_legacy": tot("valid_legacy"), "valid_md2": tot("valid_md2"),
        "overlap_same_pixel": tot("overlap_same_pixel"),
        "overlap_shifted": tot("overlap_shifted"),
        "only_md2_shifted": tot("only_md2_shifted"),
        "only_legacy_shifted": tot("only_legacy_shifted"),
        "depth_diff_mean_m_framemean": float(np.mean([r["depth_diff_mean_m"] for r in ok])),
        "depth_diff_maxabs_m": float(np.max([r["depth_diff_maxabs_m"] for r in ok])),
        "rel_diff_mean_framemean": float(np.mean([r["rel_diff_mean"] for r in ok])),
        "rel_diff_maxabs": float(np.max([r["rel_diff_maxabs"] for r in ok])),
        "eval_px_legacy": tot("eval_px_legacy"), "eval_px_md2": tot("eval_px_md2"),
    }
    for name, er in eval_rows.items():
        if er:
            keys = [f"{m}_{k}" for m in ("m1", "metric") for k in EVAL_KEYS]
            summary[f"paired_{name}"] = {"frames": len(er), **mean_over_frames(er, keys)}
    log.info("%s: %s", seq, json.dumps(summary))
    return stems, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", default=None, help="completed candidate run (optional)")
    ap.add_argument("--protocol", default="configs/protocols/iet_kitti_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--name", default="gt_projection_compare")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    protocol = load_yaml(REPO / args.protocol)
    sequences = args.sequences or list(protocol["sequences"])
    cand_dir = (REPO / args.candidates).resolve() if args.candidates else None
    config = {"stage": "gt_projection_compare", "projections": ["legacy_v1", "monodepth2"],
              "sequences": sequences, "candidate_run": str(cand_dir) if cand_dir else None,
              "candidate_manifest_sha256": (sha256_file(cand_dir / "manifest.json")
                                            if cand_dir else None),
              "paired_protocol": LEGACY_PAIRED.name, "paths": paths}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("compare_gt_projections")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status, inputs, summary, frames = "failed", {}, {}, []
    try:
        for seq in sequences:
            cands = None
            if cand_dir is not None:
                cands = read_candidates(cand_dir / seq / "candidate_per_frame.csv")
            stems, summary[seq] = run_sequence(seq, paths, cands, run_dir, inputs, log)
            frames += [f"{seq}/{s}" for s in stems]
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("comparison failed")
        raise
    finally:
        manifest["frame_list"] = {"count": len(frames), "sha256": sha256_lines(frames)}
        manifest["extra"] = {"summary": summary, "input_files": len(inputs)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
