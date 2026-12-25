"""motion0 check 6 (evaluation side): one image with 20 "static" and 20 "moving or uncertain" cells of the tuning scenes.

Every cell is shown at -1 s, now and +1 s. The crops follow the world position of the cell (dataset poses), so a static
object stays in the box (grey = outside the image, one contrast stretch per cell); the box has the size of the cell scaled with the distance. Main-group cells with a frame at +1 s.

Usage (mg-ff3d): python scripts/run_motion0_review_sheet.py --labels outputs/<run>_motion0_labels [--suffix _prelim]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.alpha0.common import consume, read_csv, write_csv  # noqa: E402
from metric_grounding.data.ddad import scene_frames  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun  # noqa: E402

CONFIG = "configs/experiments/motion0_v1.yaml"
HALF, SIZE, PER = 48, 170, 20


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    C, paths, inputs = load_yaml(REPO / CONFIG), load_yaml(REPO / "configs" / "paths.yaml"), {}
    ldir, fdir = Path(a.labels).resolve(), REPO / C["inputs"]["frames"]
    consume(ldir, ["labels.csv"], inputs)
    consume(fdir, ["frames.csv"], inputs)
    tuning, cell = set(C["data"]["tuning_scenes"]), int(C["data"]["cell_px"])
    root = Path(paths["e3_ddad"]["ddad_root"])
    frames = {(r["scene"], int(r["time_rank"])): r for r in read_csv(fdir / "frames.csv") if r["scene"] in tuning}
    pool = [r for r in read_csv(ldir / "labels.csv") if r["scene"] in tuning and r["group"] == "main" and (r["scene"], int(r["time_rank"]) + 10) in frames]
    rng = np.random.default_rng(int(C["seed"]))
    pick = []
    for flag in ("1", "0"):
        p = [r for r in pool if r["static"] == flag]
        pick += [p[i] for i in sorted(rng.choice(len(p), PER, replace=False))]
    poses = {s: {f.sample_idx: f for f in scene_frames(root / "ddad_train_val" / s)} for s in {r["scene"] for r in pick}}
    rc = {"stage": "motion0_review_sheet", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "labels_run": str(ldir)}
    with StageRun(REPO, REPO / paths["outputs_root"], f"motion0_review_sheet{a.suffix}", rc, inputs, int(C["seed"]), sys.argv) as run:
        bw, bh, top = 3 * SIZE + 30, SIZE + 26, 50
        sheet = np.full((top + 10 * bh, 4 * bw, 3), 255, np.uint8)
        for x, t in ((0, "STATIC (1-20)"), (2 * bw, "MOVING OR UNCERTAIN (21-40)")):
            cv2.putText(sheet, t + "   columns: -1 s | now | +1 s", (x + 8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        for i, r in enumerate(pick):
            x0, y0 = (i // 10) * bw, top + (i % 10) * bh
            sc, rank = r["scene"], int(r["time_rank"])
            F0 = frames[(sc, rank)]
            K = {k: float(F0[k]) for k in ("fx", "fy", "cx", "cy")}
            u, v, z = (int(r["col"]) + 0.5) * cell, (int(r["row"]) + 0.5) * cell, float(r["z"])
            Xw = poses[sc][int(F0["sample_idx"])].T_world_cam @ np.array([(u - K["cx"]) / K["fx"] * z, (v - K["cy"]) / K["fy"] * z, z, 1.0])
            cv2.putText(sheet, f"{i + 1}  {sc} t{rank} z{z:.0f}m x{float(r['lateral']):.0f}m hits " + "".join(r[f"hit_{o}"] or "-" for o in C["static"]["offsets"]),
                        (x0 + 8, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            crops = []
            for o in (-10, 0, 10):
                fr = frames[(sc, rank + o)]
                X = np.linalg.inv(poses[sc][int(fr["sample_idx"])].T_world_cam) @ Xw
                im = cv2.imdecode(np.frombuffer((root / fr["image"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                p = (X[0] / X[2] * K["fx"] + K["cx"], X[1] / X[2] * K["fy"] + K["cy"])
                A = np.array([[1.0, 0, HALF - p[0]], [0, 1.0, HALF - p[1]]])
                box = (2 * HALF, 2 * HALF)
                crop = cv2.warpAffine(im, A, box, flags=cv2.INTER_LINEAR)
                seen = cv2.warpAffine(np.ones(im.shape[:2], np.uint8), A, box, flags=cv2.INTER_NEAREST).astype(bool) & (X[2] > 1)
                crops.append((crop, seen, X[2]))
            lit = np.concatenate([c[m].ravel() for c, m, _ in crops if m.any()])
            lo, hi = np.percentile(lit, [1, 99])                    # one contrast stretch for the three crops of a cell
            for j, (crop, seen, zc) in enumerate(crops):
                crop = np.clip((crop.astype(np.float32) - lo) / max(hi - lo, 20) * 255, 0, 255).astype(np.uint8)
                crop[~seen] = 160                                   # grey: outside the image
                crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
                h = int(round(cell / 2 * z / max(zc, 1.0) * SIZE / (2 * HALF)))
                cv2.rectangle(crop, (SIZE // 2 - h, SIZE // 2 - h), (SIZE // 2 + h, SIZE // 2 + h), (0, 220, 255), 1)
                xs = x0 + 8 + j * (SIZE + 4)
                sheet[y0 + 21:y0 + 21 + SIZE, xs:xs + SIZE] = crop
        cv2.imwrite(str(run.dir / "review_sheet.png"), sheet)
        write_csv(run.dir / "picked.csv", [{"number": i + 1, **r} for i, r in enumerate(pick)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
