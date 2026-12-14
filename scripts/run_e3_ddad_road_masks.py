"""E3D-1b: TwinLiteNet++ road masks on DDAD CAMERA_01 frames (method side, no ground truth).

Same network, weights, pre- and post-processing as the KITTI protocol (``iet_kitti_v1``
segmentation block: 640x360 input, threshold 0.5, opening 3 / closing 7 / min area 200 at full
resolution); no retraining. Only the road mask is kept, bit-packed:
``<scene>/<sample_idx>.npz`` with ``road_bits`` (np.packbits of mask > 0, row-major) and ``shape``.
Runs under ``GroundTruthGuard`` (``data/ddad_guard.py``). Test frames need ``--preregistration``
(``utils/prereg.py``).

Usage (mg-repro):
    python scripts/run_e3_ddad_road_masks.py --frames outputs/<run>_ddad_frames [--overlays 20]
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.ddad_guard import ddad_guard_lists  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

PROTOCOL = "configs/protocols/iet_kitti_v1.yaml"
SEED = 0


def pack_mask(mask: np.ndarray) -> dict:
    return {"road_bits": np.packbits(mask.reshape(-1) > 0), "shape": np.array(mask.shape, np.int32)}


def unpack_mask(z) -> np.ndarray:
    h, w = (int(x) for x in z["shape"])
    return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--role", default="development", choices=["development", "test"])
    ap.add_argument("--overlays", type=int, default=20, help="overlay images for visual inspection")
    ap.add_argument("--name", default=None)
    ap.add_argument("--preregistration", default=None, help="required with --role test")
    a = ap.parse_args()
    prereg = None
    if a.role == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not a.preregistration:
            raise SystemExit("test scenes need --preregistration")
        prereg = {"document": a.preregistration, "config_sha256": check_preregistration(
            REPO, REPO / a.preregistration, REPO / "configs/experiments/e3_ddad_v1.yaml")}
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    root = Path(paths["e3_ddad"]["ddad_root"])
    seg = load_yaml(REPO / PROTOCOL)["segmentation"]
    fdir = Path(a.frames).resolve()
    fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
    if fman["status"] != "completed" or fman["extra"]["frames_csv_sha256"] != sha256_file(fdir / "frames.csv"):
        raise SystemExit("frame list run incomplete or changed")
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == a.role]
    name = a.name or f"e3_ddad_road_masks_{'dev' if a.role == 'development' else 'test'}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("road_masks")
    cfg = {"stage": "e3_ddad_road_masks", "role": a.role, "segmentation": seg, "protocol_file": PROTOCOL,
           "frames_run": str(fdir), "frames_csv_sha256": fman["extra"]["frames_csv_sha256"], "seed": SEED,
           **({"preregistration": prereg} if prereg else {})}
    dump_yaml(cfg, run_dir / "config.yaml")
    dirs, files = ddad_guard_lists(paths, REPO / paths["outputs_root"])
    guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    w = {"road": paths["weights"]["twinlitenetpp_road"], "lane": paths["weights"]["twinlitenetpp_lane"]}
    manifest, status, rows = None, "failed", []
    try:
        with guard:
            for role, p in w.items():
                if sha256_file(p) != seg["checkpoints_sha256"][role]:
                    raise RuntimeError(f"{role} checkpoint hash mismatch")
            from metric_grounding.models.segmentation import TwinLiteSegmenter, set_deterministic
            set_deterministic(SEED)
            segm = TwinLiteSegmenter(w["road"], w["lane"], seg, device="cuda")
            manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO,
                                      checkpoints={"twinlitenetpp_road": w["road"], "twinlitenetpp_lane": w["lane"]},
                                      seed=SEED, frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
            rng = np.random.default_rng(SEED)
            show = set(rng.choice(len(frames), size=min(a.overlays, len(frames)), replace=False).tolist())
            (run_dir / "overlays").mkdir()
            for i, r in enumerate(frames):
                bgr = cv2.imread(str(root / r["image"]), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"cannot read {r['image']}")
                road, _, dbg = segm(bgr)
                (run_dir / r["scene"]).mkdir(exist_ok=True)
                np.savez_compressed(run_dir / r["scene"] / f"{int(r['sample_idx']):04d}.npz", **pack_mask(road))
                ys = np.nonzero(road.any(axis=1))[0]
                rows.append({"scene": r["scene"], "sample_idx": r["sample_idx"], "road_pixels": dbg["road_pixels"],
                             "road_frac": dbg["road_pixels"] / road.size,
                             "road_top_row": int(ys.min()) if ys.size else ""})
                if i in show:
                    ov = bgr.copy()
                    ov[road > 0] = (0.5 * ov[road > 0] + np.array([0, 127, 0])).astype(np.uint8)
                    cv2.imwrite(str(run_dir / "overlays" / f"{r['scene']}_{int(r['sample_idx']):04d}.jpg"),
                                cv2.resize(ov, (968, 608)), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if (i + 1) % 1000 == 0:
                    log.info("%d / %d", i + 1, len(frames))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        status = "completed"
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED)
        manifest["extra"] = {"frames_done": len(rows), "gt_guard": {"blocked_open_attempts": guard.blocked},
                             **({"per_frame_csv_sha256": sha256_file(run_dir / "per_frame.csv")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
