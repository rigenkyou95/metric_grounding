"""E2-0: check which KITTI ground truth the MoGe benchmark (KITTI.zip, 652 images) contains.

Compares every ``eval/KITTI/<drive>/image_02/<frame>/depth.png`` of the MoGe benchmark (log-encoded
uint16, decoded as MoGe ``read_depth``) with the official KITTI depth-completion annotated map
(``data_depth_annotated.zip``: ``{train,val}/<drive>_sync/proj_depth/groundtruth/image_02/<frame>.png``,
uint16 / 256 m), read directly from the zip (nothing is extracted). Evaluation-side script: reads GT only.

Usage:
    python scripts/check_e2_0_gt_source.py [--name e2_0_gt_source]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/ manifest.json, run.log, per_frame.csv, summary.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def read_moge_depth(path) -> tuple:
    """MoGe ``read_depth`` (moge/utils/io.py @ 74fbce0) in float64; returns (depth, near, far)."""
    im = Image.open(path)
    near, far = float(im.info["near"]), float(im.info["far"])
    unit = float(im.info.get("unit", 1.0))
    d = np.array(im)
    invalid = (d == 0) | (d == 65535)
    x = (d.astype(np.float64) - 1) / 65533
    depth = near ** (1 - x) * far ** x * unit
    depth[invalid] = np.nan
    return depth, near * unit, far * unit


def annotated_index(z: zipfile.ZipFile) -> dict:
    out = {}
    for n in z.namelist():
        p = n.split("/")
        if len(p) == 6 and p[2:5] == ["proj_depth", "groundtruth", "image_02"] and p[5].endswith(".png"):
            out[(p[1].removesuffix("_sync"), p[5][:-4])] = n
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="e2_0_gt_source")
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    e = paths["e2_0"]
    root = Path(e["moge_eval_data_root"]) / "eval" / "KITTI"
    frames = (root / ".index.txt").read_text(encoding="utf-8").split()
    ann_zip = Path(e["kitti_depth_annotated_zip"])

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    log = logging.getLogger("gt_source")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config={"paths": e}, repo_root=REPO,
                              frame_list=frames,
                              extra={"moge_kitti_zip_sha256": sha256_file(e["moge_eval_kitti_zip"]),
                                     "annotated_zip_sha256": sha256_file(ann_zip),
                                     "annotated_zip_bytes": ann_zip.stat().st_size})
    z = zipfile.ZipFile(ann_zip)
    idx = annotated_index(z)
    rows = []
    for f in frames:
        drive, _, frame = f.split("/")
        member = idx.get((drive, frame))
        if member is None:
            rows.append({"frame": f, "annotated_member": ""})
            continue
        ann = np.array(Image.open(io.BytesIO(z.read(member)))).astype(np.float64) / 256.0
        d, near, far = read_moge_depth(root / f / "depth.png")
        ma, md = ann > 0, np.isfinite(d)
        both = ma & md
        ratio = d[both] / ann[both]
        step = (far / near) ** (1 / 65533) - 1        # relative step of MoGe's log encoding
        rows.append({"frame": f, "annotated_member": member, "split": member.split("/")[0],
                     "n_annotated": int(ma.sum()), "n_moge": int(md.sum()),
                     "mask_identical": bool((ma == md).all()),
                     "max_abs_ratio_minus_1": float(np.abs(ratio - 1).max()) if both.any() else float("nan"),
                     "log_step": float(step), "density": float(ma.mean())})
    with open(run_dir / "per_frame.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(max(rows, key=len).keys()))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["annotated_member"]]
    summary = {
        "n_frames": len(frames), "n_with_annotated": len(ok),
        "n_split": {s: sum(r["split"] == s for r in ok) for s in sorted({r["split"] for r in ok})},
        "n_mask_identical": sum(r["mask_identical"] for r in ok),
        "n_equal_pixel_counts": sum(r["n_annotated"] == r["n_moge"] for r in ok),
        "max_abs_ratio_minus_1": max(r["max_abs_ratio_minus_1"] for r in ok),
        "max_log_step": max(r["log_step"] for r in ok),
        "n_within_one_log_step": sum(r["max_abs_ratio_minus_1"] <= r["log_step"] * 1.0001 for r in ok),
        "density_median": float(np.median([r["density"] for r in ok])),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info("summary %s", summary)
    write_manifest(run_dir, finalize_manifest(manifest))
    log.info("all done %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
