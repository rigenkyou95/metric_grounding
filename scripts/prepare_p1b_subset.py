"""P1b-lite: draw the development subset (plan ``docs/p1/p1bc_plan.md`` 2.1; CPU, no images, no depth).

DDAD dev: 8 frames per scene (75 scenes, 600 frames); KITTI dev: 40 frames per drive (7 drives, 280 frames).
Scenes / drives sorted by name, frames in time order (DDAD ``time_rank``, KITTI frame number), split into k
consecutive segments (``numpy.array_split``), one uniform draw per segment with ``numpy.random.default_rng(seed)``,
a new rng per dataset. Only frames with ``frame_valid = 1`` in the evaluation runs named in the config are eligible
(the flag is the only ground-truth-derived value read; the subset files contain frame ids and camera intrinsics).

Usage (mg-repro):
    python scripts/prepare_p1b_subset.py

Output: outputs/<YYYYMMDD-HHMMSS>_p1b_subset_prelim/ manifest.json, config.yaml, run.log, input_sha256.json,
    ddad_subset.csv, kitti_subset.txt
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.zoom import sample_frames  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "p1b_lite.yaml"
DDAD_FIELDS = ["scene", "sample_idx", "time_rank", "image", "width", "height", "fx", "fy", "cx", "cy"]


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def valid(x) -> bool:
    return str(x) in ("1", "True", "true")


def main() -> int:
    C = load_yaml(CONFIG)
    S = C["subset"]
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    run_dir = make_run_dir(REPO / paths["outputs_root"], "p1b_subset_prelim")
    log = logging.getLogger("p1b_subset")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    inputs = {}

    def h(p: Path) -> Path:
        inputs[str(p)] = sha256_file(p)
        return p

    config = {"stage": "p1b_subset", "config_file": str(CONFIG.relative_to(REPO)),
              "config_sha256": sha256_file(CONFIG), "subset": S}
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=run_dir.name, argv=sys.argv, config=config, repo_root=REPO, seed=S["seed"])

    # DDAD
    D = S["ddad"]
    fdir = REPO / D["frames_run"]
    fman = json.loads(h(fdir / "manifest.json").read_text(encoding="utf-8"))
    if fman["status"] != "completed" or fman["extra"]["frames_csv_sha256"] != sha256_file(fdir / "frames.csv"):
        raise SystemExit("DDAD frame list run incomplete or changed")
    frames = [r for r in read_csv(h(fdir / "frames.csv")) if r["role"] == "development"]
    ok = {(r["scene"], int(r["sample_idx"])) for r in read_csv(h(REPO / D["validity_run"] / "decomp_per_frame.csv"))
          if r["range"] == "r80" and valid(r["frame_valid"])}
    groups = {}
    for r in sorted(frames, key=lambda r: (r["scene"], int(r["time_rank"]))):
        if (r["scene"], int(r["sample_idx"])) in ok:
            groups.setdefault(r["scene"], []).append(r)
    if len(groups) != D["scenes"]:
        raise SystemExit(f"DDAD: {len(groups)} scenes != {D['scenes']}")
    picks = sample_frames(groups, D["per_scene"], S["seed"])
    ddad_rows = [{k: r[k] for k in DDAD_FIELDS} for sc in sorted(picks) for r in picks[sc]]
    with open(run_dir / "ddad_subset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DDAD_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(ddad_rows)
    log.info("DDAD: %d eligible frames of %d, %d scenes, %d drawn", sum(map(len, groups.values())), len(frames),
             len(groups), len(ddad_rows))

    # KITTI
    K = S["kitti"]
    ids = [ln.strip() for ln in h(REPO / K["frames_file"]).read_text().splitlines() if ln.strip()]
    okk = {f"{r['drive']}/{r['frame']}" for r in read_csv(h(REPO / K["validity_run"] / "decomp_per_frame.csv"))
           if valid(r["frame_valid"])}
    kg = {}
    for fid in sorted(ids, key=lambda x: (x.split("/")[0], int(x.split("/")[1]))):
        if fid in okk:
            kg.setdefault(fid.split("/")[0], []).append(fid)
    if len(kg) != K["drives"]:
        raise SystemExit(f"KITTI: {len(kg)} drives != {K['drives']}")
    kp = sample_frames(kg, K["per_drive"], S["seed"])
    kitti_ids = [fid for d in sorted(kp) for fid in kp[d]]
    (run_dir / "kitti_subset.txt").write_text("".join(x + "\n" for x in kitti_ids), encoding="utf-8")
    log.info("KITTI: %d eligible frames of %d, %d drives, %d drawn", sum(map(len, kg.values())), len(ids), len(kg),
             len(kitti_ids))

    (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    manifest["extra"] = {"ddad_subset_sha256": sha256_file(run_dir / "ddad_subset.csv"),
                         "kitti_subset_sha256": sha256_file(run_dir / "kitti_subset.txt"),
                         "ddad_frames": len(ddad_rows), "kitti_frames": len(kitti_ids)}
    write_manifest(run_dir, finalize_manifest(manifest, "completed"))
    log.info("done %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
