"""V0: UniDepthV2 inference with its uncertainty output on the development frames (D-A20).

Runs in the ``mg-fm`` environment under ``GroundTruthGuard`` (same guard, weights check and
frame inputs as ``run_fm_inference.py``). Config: ``configs/experiments/v0_verifier_gate.yaml``.

Two uses (option A of D-A20b):
- ``--reference-run <D-A16b FM run>`` (default resolution): the depth of every frame must equal
  the reference ``.npy`` byte for byte, so the uncertainty comes from the same forward pass as
  the evaluated depth; the run stops at the first mismatch. Depth is not stored again.
- ``--resolution-level 9 --save-depth``: sensitivity rows; the depth is stored in the layout of
  ``run_fm_inference.py`` (``<drive>/<frame>.npy``, ``per_frame.csv``, ``config.yaml`` with
  ``model`` / ``intrinsics``), so the D-A16b F1 and evaluation scripts can consume it unchanged.

Per frame it stores the S2 statistics (mean and p90 of sigma = log confidence on the full frame
and on the TwinLiteNet++ road mask of the development seq-inputs run) and sigma at 1/4
resolution (float16, ``sigma/<drive>/<frame>.npz``).

Usage (from the repository root, mg-fm):
    python scripts/run_v0_unidepth.py --intrinsics none \
        --reference-run outputs/20261210-171550_clean_fm_unidepth_v2_vitl_none_dev
    python scripts/run_v0_unidepth.py --intrinsics none --resolution-level 9 --save-depth
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_fm_inference as rfi  # noqa: E402  (guard, weights check: shared with D-A16b)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import check_free_space  # noqa: E402
from metric_grounding.models.fm_unidepth_unc import UniDepthV2Uncertainty  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)
from metric_grounding.verify.signals import quarter_map, region_stats  # noqa: E402

MODEL = "unidepth_v2_vitl"
SEED = 0
DEPTH_BYTES = 1_863_128          # one full-size float32 .npy (D-A16b)
SIGMA_BYTES = 70_000             # one quarter-resolution float16 .npz, upper bound


def npy_sha256(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return sha256_bytes(buf.getvalue())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--intrinsics", required=True, choices=["kitti", "none"])
    ap.add_argument("--resolution-level", type=int, default=None)
    ap.add_argument("--reference-run", default=None)
    ap.add_argument("--save-depth", action="store_true")
    ap.add_argument("--config", default="configs/experiments/v0_verifier_gate.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if (args.reference_run is None) == (args.resolution_level is None):
        raise ValueError("give --reference-run (default resolution) or --resolution-level")
    if args.reference_run and args.save_depth:
        raise ValueError("the reference run already holds this depth")
    res = "default" if args.resolution_level is None else f"res{args.resolution_level}"
    name = args.name or f"v0_unidepth_{args.intrinsics}_{res}_dev"

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    if cfg.get("status") != "fixed":
        raise RuntimeError(f"{cfg_path} is not fixed")
    seq_dir = (REPO / cfg["inputs"]["road_masks"].split("/<drive>")[0]).resolve()
    frames = [ln.strip() for ln in (seq_dir / "frames.txt").read_text().splitlines() if ln.strip()]
    if len(frames) != int(cfg["inputs"]["frames"]):
        raise RuntimeError("development frame list has an unexpected length")
    ref_dir = None
    if args.reference_run:
        ref_dir = (REPO / args.reference_run).resolve()
        ref_cfg = load_yaml(ref_dir / "config.yaml")
        if (ref_cfg["model"], ref_cfg["intrinsics"]) != (MODEL, args.intrinsics) or \
                ref_cfg.get("crop_aspect") or ref_cfg.get("pad_rows_like_full"):
            raise RuntimeError(f"{ref_dir} is not a plain {MODEL}/{args.intrinsics} run")

    protocol = load_yaml(REPO / rfi.PROTOCOL)
    hashes, _ = rfi.expected_hashes(protocol, MODEL)
    weights = REPO / paths["fm_weights"][MODEL]
    out_root = REPO / paths["outputs_root"]
    needed = len(frames) * (SIGMA_BYTES + (DEPTH_BYTES if args.save_depth else 0))
    free_before = check_free_space(out_root, int(needed * 1.2) + 2_000_000_000)

    config = {"stage": "fm_inference", "v0_stage": "v0_unidepth_uncertainty",
              "model": MODEL, "intrinsics": args.intrinsics,
              "resolution_level": args.resolution_level, "crop_aspect": None,
              "pad_rows_like_full": False, "frames_source": str(seq_dir / "frames.txt"),
              "reference_run": str(ref_dir) if ref_dir else None,
              "reference_manifest_sha256": sha256_file(ref_dir / "manifest.json") if ref_dir else None,
              "save_depth": args.save_depth, "v0_config": str(cfg_path),
              "v0_config_sha256": sha256_file(cfg_path), "seed": SEED,
              "protocol_file": rfi.PROTOCOL, "protocol_sha256": sha256_file(REPO / rfi.PROTOCOL),
              "free_bytes_before": free_before, "paths": paths}
    run_dir = make_run_dir(out_root, name)
    log = logging.getLogger("run_v0_unidepth")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    guard = rfi.build_guard(paths)
    manifest, status, inputs, rows = None, "failed", {}, []
    try:
        with guard:
            checkpoints = rfi.verify_weights(weights, hashes)
            model = UniDepthV2Uncertainty(weights, resolution_level=args.resolution_level)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints=checkpoints, seed=SEED)
            calib_cache = {}
            root = Path(paths["kitti_raw_root"])
            for k, fid in enumerate(frames):
                drive, frame = fid.split("/")
                date = drive[:10]
                if date not in calib_cache:
                    calib_cache[date] = load_kitti_calib(root / date)
                img_path = root / date / drive / "image_02" / "data" / f"{frame}.png"
                mask_path = seq_dir / drive / "masks" / f"{frame}.npz"
                inputs[str(img_path)] = sha256_file(img_path)
                inputs[str(mask_path)] = sha256_file(mask_path)
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"cannot read {img_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                intr = calib_cache[date].intrinsics() if args.intrinsics == "kitti" else None
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred, sigma = model.predict(rgb, intr)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                d = pred.depth
                digest = npy_sha256(d)
                row = {"drive": drive, "frame": frame, "crop_x0": 0, "crop_width": d.shape[1],
                       "seconds": round(dt, 4)}
                if ref_dir is not None:
                    ref = ref_dir / drive / f"{frame}.npy"
                    ref_digest = sha256_file(ref)
                    inputs[str(ref)] = ref_digest
                    if digest != ref_digest:
                        diff = float(np.nanmax(np.abs(d - np.load(ref))))
                        raise RuntimeError(f"{fid}: depth differs from the reference run "
                                           f"(max abs diff {diff:.3g} m)")
                    row["depth_identical_to_reference"] = 1
                if args.save_depth:
                    (run_dir / drive).mkdir(exist_ok=True)
                    np.save(run_dir / drive / f"{frame}.npy", d, allow_pickle=False)
                row["depth_sha256"] = digest
                road = np.load(mask_path)["road"].astype(bool)
                full_s = region_stats(sigma, None)
                road_s = region_stats(sigma, road)
                (run_dir / "sigma" / drive).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(run_dir / "sigma" / drive / f"{frame}.npz",
                                    sigma_quarter=quarter_map(sigma))
                ok = np.isfinite(d) & (d > 0)
                row.update({"valid_frac": float(ok.mean()),
                            "median_depth": float(np.median(d[ok])) if ok.any() else "",
                            "sigma_full_mean": full_s["mean"], "sigma_full_p90": full_s["p90"],
                            "sigma_full_n": full_s["n"], "sigma_road_mean": road_s["mean"],
                            "sigma_road_p90": road_s["p90"], "sigma_road_n": road_s["n"],
                            "inputs_used": json.dumps(pred.inputs_used),
                            "extra": json.dumps(pred.extra)})
                rows.append(row)
                if (k + 1) % 200 == 0:
                    log.info("%d / %d frames", k + 1, len(frames))
            log.info("%s (%s, %s): %d frames", MODEL, args.intrinsics, res, len(rows))
        with open(run_dir / "per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=2),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("inference failed")
        raise
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={}, seed=SEED)
        manifest["frame_list"] = {"count": len(frames), "sha256": sha256_lines(frames)}
        manifest["extra"] = {"frames_done": len(rows),
                             "gt_guard": {"blocked_open_attempts": guard.blocked,
                                          "eval_package_imported": any(
                                              m.startswith("metric_grounding.eval")
                                              for m in sys.modules)}}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
