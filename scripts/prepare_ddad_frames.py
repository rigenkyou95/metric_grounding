"""E3-DDAD: build the front-camera frame list of the test and development scenes (data preparation).

Reads ``ddad.json``, each scene JSON and its calibration; writes only what the method side may use
(image path, calibrated intrinsics, camera height / pitch / roll from the extrinsics) plus the
evaluation keys (scene, DGP sample index, official ``gt_val`` index). Datum poses and LiDAR file
names are not written. Requires the download to be complete (``fetch_ranges_done.json``).

Usage:
    python scripts/prepare_ddad_frames.py [--name ddad_frames]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/ manifest.json, config.yaml, frames.csv, run.log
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

from metric_grounding.data.ddad import CAMERA, camera_geometry, load_calibration, scene_frames  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

SCENES = REPO / "configs" / "datasets" / "ddad_e3_scenes.yaml"
FIELDS = ["role", "scene", "sample_idx", "time_rank", "timestamp", "image", "width", "height",
          "fx", "fy", "cx", "cy", "skew", "cam_height_m", "cam_pitch_deg", "cam_roll_deg", "gt_val_index"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="ddad_frames")
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    root = Path(paths["e3_ddad"]["ddad_root"])
    done = json.loads((root / "fetch_ranges_done.json").read_text(encoding="utf-8"))
    scenes = load_yaml(SCENES)
    if done["scene_list_sha256"] != sha256_file(SCENES):
        raise SystemExit("scene list changed since the download")
    split = json.loads((root / "ddad.json").read_text(encoding="utf-8"))["scene_splits"]
    val_order = [f.split("/")[0] for f in split["1"]["filenames"]]   # official val iteration order

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    log = logging.getLogger("ddad_frames")
    cfg = {"stage": "ddad_frames", "camera": CAMERA, "scene_list": str(SCENES.relative_to(REPO)),
           "scene_list_sha256": sha256_file(SCENES), "ddad_root": str(root)}
    dump_yaml(cfg, run_dir / "config.yaml")

    # gt_val index: DGP iterates val scenes in ddad.json order and samples in list order
    gt_index, k = {}, 0
    for sc in val_order:
        for fr in scene_frames(root / "ddad_train_val" / sc):
            gt_index[(sc, fr.sample_idx)] = k
            k += 1
    log.info("val samples in official order: %d", k)

    rows = []
    for role in ("test", "development"):
        for sc in scenes[role]:
            frames = scene_frames(root / "ddad_train_val" / sc)
            order = sorted(range(len(frames)), key=lambda i: frames[i].timestamp)
            rank = {i: r for r, i in enumerate(order)}
            calib = {}
            for fr in frames:
                if fr.calibration_key not in calib:
                    calib[fr.calibration_key] = load_calibration(
                        root / "ddad_train_val" / sc / "calibration" / f"{fr.calibration_key}.json")
                c = calib[fr.calibration_key]
                intr, geo = c.intrinsics[CAMERA], camera_geometry(c.extrinsics[CAMERA])
                img = f"ddad_train_val/{sc}/{fr.image}"
                if not (root / img).is_file():
                    raise SystemExit(f"missing image {img}")
                rows.append({"role": role, "scene": sc, "sample_idx": fr.sample_idx,
                             "time_rank": rank[fr.sample_idx], "timestamp": fr.timestamp, "image": img,
                             "width": fr.width, "height": fr.height,
                             "fx": intr["fx"], "fy": intr["fy"], "cx": intr["cx"], "cy": intr["cy"],
                             "skew": intr.get("skew", 0.0), "cam_height_m": geo["height_m"],
                             "cam_pitch_deg": geo["pitch_deg"], "cam_roll_deg": geo["roll_deg"],
                             "gt_val_index": gt_index.get((sc, fr.sample_idx), "")})
        log.info("%s: %d frames", role, sum(r["role"] == role for r in rows))
    with open(run_dir / "frames.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ids = [f"{r['scene']}/{r['sample_idx']}" for r in rows]
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO, frame_list=ids)
    manifest["extra"] = {"frames_csv_sha256": sha256_file(run_dir / "frames.csv"),
                         "n_test": sum(r["role"] == "test" for r in rows),
                         "n_development": sum(r["role"] == "development" for r in rows),
                         "download_record_sha256": sha256_file(root / "fetch_ranges_done.json"),
                         "frame_ids_sha256": sha256_lines(ids)}
    write_manifest(run_dir, finalize_manifest(manifest))
    log.info("all done %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
