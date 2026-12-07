"""E1-4 (H1, H1b): raw vs oracle-scaled metric depth on the KITTI Eigen test split.

Evaluation stage (reads LiDAR; ``oracle_*`` = analysis only). Inputs: completed
``run_fm_inference.py --split eigen_test`` runs, given as ``--pred <label>=<run dir>``.
Frames: every Eigen-test entry present in **all** runs and whose Velodyne scan is on this
machine.

- GT: ``monodepth2`` projection, regenerated here and checked **bitwise** against the
  reference ``gt_depths.npz`` entry (any mismatch stops the run).
- Primary protocol ``standard_eigen``: raw, oracle_frame, oracle_drive, oracle_global
  (kinds median_ratio [primary], log_ls, ratio_of_medians); see eval/headroom.py.
- Secondary protocol ``standard_eigen_md2range``: raw only.
- Summaries for every subset of the E1 protocol (``all``, ``excl_dev``).
- ``--eval-crop-aspect A`` (E1-4b): GT outside the full-height centre strip with W'/H = A is
  set to 0 (invalid), so every method is scored only inside that strip.

Usage:
    python scripts/run_e1_headroom.py --pred unidepth_kitti=outputs/<run> --pred ...

Output: outputs/<YYYYMMDD-HHMMSS>_e1_headroom/
    manifest.json, config.yaml, run.log, frames.txt, per_frame.csv (long format),
    scales.csv, summary.json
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

from metric_grounding.data.image_crop import center_crop_columns  # noqa: E402
from metric_grounding.data.gt_monodepth2 import (project_velodyne_monodepth2,  # noqa: E402
                                                 rect_image_size)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin  # noqa: E402
from metric_grounding.data.splits import read_split_file, select_subset  # noqa: E402
from metric_grounding.eval.headroom import frame_values, headroom_rows, summarize  # noqa: E402
from metric_grounding.eval.oracles import ORACLE_KINDS  # noqa: E402
from metric_grounding.eval.protocols import (STANDARD_EIGEN,  # noqa: E402
                                             STANDARD_EIGEN_MD2RANGE)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"


def parse_preds(items):
    out = {}
    for it in items:
        label, path = it.split("=", 1)
        if label in out:
            raise ValueError(f"duplicate label {label}")
        run = (REPO / path).resolve()
        m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        cfg = m["config"]
        if m.get("status") != "completed" or cfg.get("frames_source") != "eigen_test":
            raise RuntimeError(f"{run}: not a completed eigen_test inference run")
        out[label] = {"run": str(run), "manifest_sha256": sha256_file(run / "manifest.json"),
                      "model": cfg["model"], "intrinsics": cfg["intrinsics"],
                      "git": m.get("git")}
    return out


def write_csv(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", action="append", required=True, help="label=run_dir")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="e1_headroom")
    ap.add_argument("--eval-crop-aspect", type=float, default=None,
                    help="score only the full-height centre strip with this W/H ratio")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    e1 = load_yaml(REPO / PROTOCOL)
    preds = parse_preds(args.pred)
    split_file = Path(paths["monodepth2"]["eigen_test_files"])
    gt_npz = Path(paths["monodepth2"]["eigen_gt_depths"])
    if sha256_file(split_file) != e1["split"]["file_sha256"]:
        raise RuntimeError("split file hash mismatch")
    if sha256_file(gt_npz) != e1["ground_truth"]["reference_sha256"]:
        raise RuntimeError("reference GT hash mismatch")
    entries = read_split_file(split_file)
    subsets = {name: {e.drive for e in select_subset(entries, s["exclude_drives"])}
               for name, s in e1["split"]["subsets"].items()}
    root = Path(paths["kitti_raw_root"])

    def velo(e):
        return root / e.date / e.drive / "velodyne_points" / "data" / f"{e.frame}.bin"

    usable = [e for e in entries if velo(e).is_file()
              and all((Path(p["run"]) / e.drive / f"{e.frame}.npy").is_file()
                      for p in preds.values())]
    config = {"stage": "e1_headroom", "protocol_file": PROTOCOL,
              "protocol_sha256": sha256_file(REPO / PROTOCOL), "preds": preds,
              "split_frames": len(entries), "usable_frames": len(usable),
              "primary_protocol": STANDARD_EIGEN.name,
              "secondary_protocol": STANDARD_EIGEN_MD2RANGE.name,
              "oracle_kinds": list(ORACLE_KINDS), "primary_oracle_kind": "median_ratio",
              "eval_crop_aspect": args.eval_crop_aspect,
              "subsets": {k: sorted(v) for k, v in subsets.items()}, "paths": paths}

    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_e1_headroom")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status = "failed"
    try:
        log.info("usable frames: %d of %d", len(usable), len(entries))
        if not usable:
            raise RuntimeError("no usable frames")
        ref_gt = np.load(gt_npz, allow_pickle=True)["data"]
        calib = {}
        fv = {STANDARD_EIGEN.name: [], STANDARD_EIGEN_MD2RANGE.name: []}
        dropped = []
        for e in usable:
            if e.date not in calib:
                calib[e.date] = (load_kitti_calib(root / e.date), rect_image_size(root / e.date))
            gt = project_velodyne_monodepth2(load_velodyne_bin(velo(e)), *calib[e.date])
            ref = ref_gt[e.index]
            if not (gt.dtype == ref.dtype and gt.shape == ref.shape
                    and gt.tobytes() == ref.tobytes()):
                raise RuntimeError(f"GT of {e.drive}/{e.frame} differs from gt_depths.npz")
            if args.eval_crop_aspect:
                x0, x1 = center_crop_columns(gt.shape[0], gt.shape[1], args.eval_crop_aspect)
                strip = np.zeros_like(gt)
                strip[:, x0:x1] = gt[:, x0:x1]
                gt = strip
            p = {k: np.load(Path(v["run"]) / e.drive / f"{e.frame}.npy") for k, v in preds.items()}
            for proto in (STANDARD_EIGEN, STANDARD_EIGEN_MD2RANGE):
                x = frame_values(gt, p, proto, e.drive, e.frame, e.index)
                if x is None:
                    dropped.append({"protocol": proto.name, "drive": e.drive, "frame": e.frame})
                else:
                    fv[proto.name].append(x)
        log.info("GT bitwise identical to gt_depths.npz for %d frames", len(usable))
        rows, scales = headroom_rows(fv[STANDARD_EIGEN.name], STANDARD_EIGEN, subsets)
        rows2, _ = headroom_rows(fv[STANDARD_EIGEN_MD2RANGE.name], STANDARD_EIGEN_MD2RANGE,
                                 subsets, oracles=False)
        rows += rows2
        summary = {"usable_frames": len(usable), "dropped_below_min_pixels": dropped,
                   "subsets": summarize(rows, subsets, STANDARD_EIGEN.name)}
        for sub, s in summary["subsets"].items():
            log.info("subset %s: %d frames, best raw method: %s", sub, s["frames"],
                     s["best_raw_method"])
            for key, h in s["hypotheses"].items():
                if key.endswith("|median_ratio"):
                    log.info("  %-28s raw %.4f frame %.4f drive %.4f global %.4f "
                             "H1 %.3f H1b(drive) %s", key.split("|")[0], h["raw_AbsRel"],
                             h["oracle_frame_AbsRel"], h["oracle_drive_AbsRel"],
                             h["oracle_global_AbsRel"], h["H1_rel_reduction_frame"],
                             None if h["H1b_drive_share_of_gain"] is None
                             else round(h["H1b_drive_share_of_gain"], 3))
        ids = [f"{e.drive}/{e.frame}" for e in usable]
        (run_dir / "frames.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        write_csv(run_dir / "per_frame.csv", rows)
        write_csv(run_dir / "scales.csv", scales)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        manifest["extra"] = {"hypotheses": {k: v["hypotheses"]
                                            for k, v in summary["subsets"].items()}}
        status = "completed"
    except Exception:
        log.exception("headroom evaluation failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
