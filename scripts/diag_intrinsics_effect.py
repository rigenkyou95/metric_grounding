"""Diagnostic: how the focal length given to (or estimated by) a metric FM changes its depth.

Analysis only (reads LiDAR; every LiDAR-based quantity is named ``oracle_*``). For each
model with a pair of runs on the same frames (``--pair <label>=<run with K>,<run without K>``),
per frame:

- ``f_true``: fx of P_rect_02; ``f_est``: the focal the model estimated in the run without K
  (Depth Pro ``pred_f_px``, UniDepth / MoGe ``pred_fx``, from that run's per_frame.csv);
- ``depth_ratio``: median over all pixels valid in both runs (no GT) of
  ``depth_withK / depth_noK``, compared with ``focal_ratio = f_true / f_est``;
- ``oracle_s_withK`` / ``oracle_s_noK``: median(gt / pred) on the ``standard_eigen`` pixels
  common to both runs (monodepth2 GT = Velodyne x);
- ``oracle_s_withK_camz``: the same for the run with K against ``legacy_v1`` GT (camera Z,
  projected here with ``project_velodyne_legacy_v1``), to separate the GT depth definition
  (+0.27 m);
- ``oracle_s_withK_bin_<a>_<b>``: oracle scale of the run with K inside GT depth bins.

Usage:
    python scripts/diag_intrinsics_effect.py --pair depth_pro=outputs/<k>,outputs/<none> ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_monodepth2 import (project_velodyne_monodepth2,  # noqa: E402
                                                 rect_image_size)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin, png_size  # noqa: E402
from metric_grounding.eval.metrics import positive_valid_mask  # noqa: E402
from metric_grounding.eval.protocols import STANDARD_EIGEN, standard_eigen_mask  # noqa: E402
from metric_grounding.legacy_v1.lidar_projection import project_velodyne_legacy_v1  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

BINS = ((1, 10), (10, 20), (20, 40), (40, 80))
FOCAL_KEYS = ("pred_f_px", "pred_fx")


def read_run(run: Path):
    rows = list(csv.DictReader(open(run / "per_frame.csv", encoding="utf-8")))
    out = {}
    for r in rows:
        extra = json.loads(r["extra"])
        f = next((extra[k] for k in FOCAL_KEYS if k in extra), None)
        out[(r["drive"], r["frame"])] = f
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", action="append", required=True, help="label=run_withK,run_noK")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="diag_intrinsics_effect")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    root = Path(paths["kitti_raw_root"])
    pairs = {}
    for p in args.pair:
        label, runs = p.split("=", 1)
        k, n = (REPO / x for x in runs.split(","))
        pairs[label] = {"withK": k.resolve(), "noK": n.resolve(),
                        "withK_manifest_sha256": sha256_file(k / "manifest.json"),
                        "noK_manifest_sha256": sha256_file(n / "manifest.json")}
    config = {"stage": "diag_intrinsics_effect", "bins": BINS,
              "pairs": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in pairs.items()},
              "camz_gt": "legacy_v1 projection, image size from the PNG header"}
    out = make_run_dir(REPO / paths["outputs_root"], args.name)
    dump_yaml(config, out / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)

    rows, calib = [], {}
    for label, pr in pairs.items():
        f_none = read_run(pr["noK"])
        for (drive, frame), f_est in sorted(f_none.items()):
            date = drive[:10]
            if date not in calib:
                calib[date] = (load_kitti_calib(root / date), rect_image_size(root / date))
            f_true = float(calib[date][0].intrinsics()["fx"])
            dk = np.load(pr["withK"] / drive / f"{frame}.npy").astype(np.float64)
            dn = np.load(pr["noK"] / drive / f"{frame}.npy").astype(np.float64)
            both = positive_valid_mask(dk, 0.0) & positive_valid_mask(dn, 0.0)
            velo = root / date / drive / "velodyne_points" / "data" / f"{frame}.bin"
            gt = project_velodyne_monodepth2(load_velodyne_bin(velo), *calib[date]).astype(np.float64)
            m = standard_eigen_mask(gt, STANDARD_EIGEN) & both
            g = gt[m]
            row = {"model": label, "drive": drive, "frame": frame, "f_true": f_true,
                   "f_est": f_est, "focal_ratio": f_true / f_est if f_est else "",
                   "depth_ratio": float(np.median(dk[both] / dn[both])),
                   "pixels": int(m.sum()),
                   "oracle_s_withK": float(np.median(g / dk[m])),
                   "oracle_s_noK": float(np.median(g / dn[m]))}
            h_img, w_img = png_size(root / date / drive / "image_02" / "data" / f"{frame}.png")
            pts = load_velodyne_bin(velo)
            lg = project_velodyne_legacy_v1(pts, calib[date][0], h_img, w_img).astype(np.float64)
            lm = standard_eigen_mask(lg, STANDARD_EIGEN) & both
            row["oracle_s_withK_camz"] = float(np.median(lg[lm] / dk[lm]))
            row["oracle_s_noK_camz"] = float(np.median(lg[lm] / dn[lm]))
            for a, b in BINS:
                sel = (g > a) & (g <= b)
                row[f"oracle_s_withK_bin_{a}_{b}"] = (float(np.median(g[sel] / dk[m][sel]))
                                                      if sel.sum() >= 50 else "")
            rows.append(row)

    summary = {}
    for label in pairs:
        rs = [r for r in rows if r["model"] == label]
        s = {"frames": len(rs)}
        for k in rs[0]:
            if k in ("model", "drive", "frame"):
                continue
            vals = [r[k] for r in rs if r[k] != "" and r[k] is not None]
            if vals:
                s[k] = float(np.median(vals))
        dr = np.array([r["depth_ratio"] for r in rs])
        fr = np.array([r["focal_ratio"] for r in rs if r["focal_ratio"] != ""])
        if len(fr) == len(dr):
            s["max_abs_log_depth_minus_focal_ratio"] = float(np.max(np.abs(np.log(dr / fr))))
            s["corr_log_depth_vs_focal_ratio"] = float(np.corrcoef(np.log(dr), np.log(fr))[0, 1])
        summary[label] = s
        print(label, json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                 for k, v in s.items()}))
    with open(out / "per_frame.csv", "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest["extra"] = {"summary": summary}
    write_manifest(out, finalize_manifest(manifest, "completed"))
    print("run directory:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
