"""Per-group (H, pitch) from the O2 per-frame 3-D road plane (D-A11b). Oracle stage.

Statistic (declared before the O2 run, protocol ``oracle_plane.validation``): the median of
O2 ``H`` and ``pitch_deg`` over the frames of the group that are in Eigen-697 and have
status ``ok``. Levels, same as E1-6b: ``oracle_date_plane3d``, ``oracle_drive_plane3d`` and
``oracle_date_lodo_plane3d`` (other drives of the same date; none if the date has one drive).
The output has the columns of the E1-6b ``extrinsics.csv`` (level, group, H, pitch_deg, n),
plus ``roll_deg`` (median, for information: the geometry candidate ignores roll).
Frame: rectified image_02 (the pixel frame of the candidate).

Usage:
    python scripts/make_oracle_plane_extrinsics.py --o2-run outputs/<clean_oracle_plane_test>
Output: outputs/<YYYYMMDD-HHMMSS>_oracle_plane_extrinsics/
    manifest.json, config.yaml, input_sha256.json, extrinsics_plane3d.csv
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

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def group_row(level, group, rows):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return {"level": level, "group": group, "status": "no_fit", "n": 0}
    return {"level": level, "group": group,
            "H": float(np.median([float(r["H"]) for r in ok])),
            "pitch_deg": float(np.median([float(r["pitch_deg"]) for r in ok])),
            "roll_deg": float(np.median([float(r["roll_deg"]) for r in ok])),
            "n": len(ok), "status": ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--o2-run", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    args = ap.parse_args()
    paths = load_yaml(REPO / args.paths)
    o2 = (REPO / args.o2_run).resolve()
    per_frame = o2 / "per_frame.csv"
    config = {"stage": "oracle_plane_extrinsics", "decision": "D-A11b", "o2_run": str(o2),
              "o2_manifest_sha256": sha256_file(o2 / "manifest.json"),
              "statistic": "median over Eigen-697 frames with status ok"}
    run_dir = make_run_dir(REPO / paths["outputs_root"], "oracle_plane_extrinsics")
    dump_yaml(config, run_dir / "config.yaml")
    (run_dir / "input_sha256.json").write_text(
        json.dumps({str(per_frame): sha256_file(per_frame)}, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name="oracle_plane_extrinsics", argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints={}, seed=None)
    status = "failed"
    try:
        with open(per_frame, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["eigen697"] == "1"]
        if len(rows) != 697:
            raise RuntimeError(f"expected 697 Eigen frames, found {len(rows)}")
        out = []
        for date in sorted({r["date"] for r in rows}):
            rd = [r for r in rows if r["date"] == date]
            out.append(group_row("oracle_date_plane3d", date, rd))
            drives = sorted({r["drive"] for r in rd})
            for d in drives:
                out.append(group_row("oracle_drive_plane3d", d,
                                     [r for r in rd if r["drive"] == d]))
                others = [r for r in rd if r["drive"] != d]
                out.append(group_row("oracle_date_lodo_plane3d", d, others) if others else
                           {"level": "oracle_date_lodo_plane3d", "group": d,
                            "status": "no_fit", "n": 0})
        fields = ["level", "group", "H", "pitch_deg", "roll_deg", "n", "status"]
        with open(run_dir / "extrinsics_plane3d.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)
        for r in out:
            if r["level"] == "oracle_date_plane3d":
                print(r)
        status = "completed"
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        print(run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
