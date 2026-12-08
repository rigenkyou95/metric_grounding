"""Frame lists and their hashes for the drives of a sequence protocol (kitti_seq_v1).

Writes one TSV row per drive of every split: frame counts, Velodyne / OXTS counts and the
``sha256_lines`` hashes of ``<drive>/<frame>`` over all frames and over the frames with a
Velodyne scan. This file is part of the protocol (``frame_lists.file``) and is created once,
when the protocol is frozen; the script refuses to overwrite an existing file.

It lists directories only (image_02, velodyne_points/data, oxts/data) and opens
``image_02/timestamps.txt``; it does not read any scan or OXTS packet.

Usage:
    python scripts/make_seq_frame_lists.py --out configs/protocols/kitti_seq_v1_drives.tsv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.data.sequences import (check_disjoint_splits, drive_dir,  # noqa: E402
                                             list_drive_frames, protocol_drives)
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402

FIELDS = ("drive", "split", "date", "status", "n_frames", "n_velodyne", "n_oxts",
          "frames_sha256", "velodyne_frames_sha256", "first_timestamp", "duration_s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", default="configs/protocols/kitti_seq_v1.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-missing", action="store_true",
                    help="write status=missing rows instead of failing")
    args = ap.parse_args()

    protocol = load_yaml(REPO / args.protocol)
    check_disjoint_splits(protocol)
    root = Path(load_yaml(REPO / args.paths)["kitti_raw_root"])
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    if out.exists():
        raise FileExistsError(f"{out} exists; frame lists are written once")

    rows = []
    for split in protocol["splits"]:
        for drive in protocol_drives(protocol, split):
            d = drive_dir(root, drive)
            row = {"drive": drive, "split": split, "date": drive[:10]}
            if not (d / "image_02" / "data").is_dir():
                if not args.allow_missing:
                    raise FileNotFoundError(d)
                rows.append({**row, "status": "missing"})
                continue
            df = list_drive_frames(root, drive, with_velodyne=True)
            oxts = sorted(p.stem for p in (d / "oxts" / "data").glob("*.txt"))
            if oxts != list(df.frames):
                raise ValueError(f"{drive}: OXTS frames differ from image frames")
            rows.append({**row, "status": "ok", "n_frames": len(df),
                         "n_velodyne": len(df.velodyne_frames()), "n_oxts": len(oxts),
                         "frames_sha256": df.frames_sha256(),
                         "velodyne_frames_sha256": df.velodyne_frames_sha256(),
                         "first_timestamp": repr(float(df.timestamps[0])),
                         "duration_s": f"{df.timestamps[-1] - df.timestamps[0]:.6f}"})
            print(f"{split:5s} {drive} frames={len(df)} velodyne={rows[-1]['n_velodyne']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for split in protocol["splits"]:
        ok = [r for r in rows if r["split"] == split and r["status"] == "ok"]
        print(f"{split}: {len(ok)} drives, {sum(r['n_frames'] for r in ok)} frames, "
              f"{sum(r['n_velodyne'] for r in ok)} with Velodyne")
    print(f"wrote {out} sha256={sha256_file(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
