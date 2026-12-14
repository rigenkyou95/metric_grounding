"""E3D-2: metric foundation-model inference on DDAD front-camera frames (method side, no ground truth).

One variant per run (plan Section 5, D-A21.3): model x camera input (``K`` = calibrated DDAD
intrinsics, ``none`` = RGB only). E1 wrappers and settings, unchanged (UniDepthV2 through the V0
uncertainty wrapper, which gives the same depth plus sigma). Per frame:
- depth, float16 full resolution (D-A21.2), ``<scene>/<sample_idx>.npz`` key ``depth``;
- UniDepthV2 only: sigma at 1/4 resolution (cv2.INTER_AREA), float16, key ``sigma_q``;
- a second forward pass on the horizontally flipped image (principal point mirrored), stored only
  as frame statistics of |log D - log flip(D_flip)| (baseline B1);
- predicted intrinsics where the model gives them (signal S6), timing.

The whole run is under ``GroundTruthGuard``: DDAD LiDAR, scene JSON (datum poses), segmentation
labels, ``ddad.json``, the official gt_val zip, the MoGe benchmark data and every ``*_ddad_gt`` run
are unreadable. The frame list comes from ``scripts/prepare_ddad_frames.py``. Test-scene frames need
``--preregistration``: a committed document declaring the SHA256 of ``configs/experiments/e3_ddad_v1.yaml``,
on a clean tree (``utils/prereg.py``).

Usage (mg-fm environment):
    python scripts/run_e3_ddad_inference.py --frames outputs/<run>_ddad_frames --model unidepth_v2_vitl --camera K
    python scripts/run_e3_ddad_inference.py ... --resume outputs/<run>   # continue an interrupted run

Output: outputs/<YYYYMMDD-HHMMSS>_e3_ddad_<model>_<camera>_dev/ manifest.json, config.yaml, run.log,
    per_frame.csv, <scene>/<sample_idx>.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

SEED = 0
PROTOCOL = "configs/protocols/eigen_kitti_e1.yaml"     # weight hashes of the E1 models
PREREG_CONFIG = "configs/experiments/e3_ddad_v1.yaml"
VARIANTS = {"unidepth_v2_vitl": ("K", "none"), "depth_pro": ("K", "none"), "moge2_vitl": ("K", "none"),
            "dav2_metric_vkitti_vits": ("none",)}
FIELDS = ["scene", "sample_idx", "time_rank", "seconds", "seconds_flip", "valid_frac", "median_depth",
          "flip_valid_frac", "flip_absdlog_median", "flip_absdlog_p90", "flip_absdlog_mean",
          "sigma_mean", "sigma_p90", "pred_fx", "pred_fy", "pred_cx", "pred_cy", "inputs_used"]


def flip_stats(d: np.ndarray, d_flip_back: np.ndarray) -> dict:
    ok = np.isfinite(d) & (d > 0) & np.isfinite(d_flip_back) & (d_flip_back > 0)
    if not ok.any():
        return {"flip_valid_frac": 0.0, "flip_absdlog_median": "", "flip_absdlog_p90": "", "flip_absdlog_mean": ""}
    a = np.abs(np.log(d[ok].astype(np.float64)) - np.log(d_flip_back[ok].astype(np.float64)))
    return {"flip_valid_frac": float(ok.mean()), "flip_absdlog_median": float(np.median(a)),
            "flip_absdlog_p90": float(np.percentile(a, 90)), "flip_absdlog_mean": float(a.mean())}


def flipped_intrinsics(intr: dict | None, width: int) -> dict | None:
    if intr is None:
        return None
    return {**intr, "cx": (width - 1) - intr["cx"]}


def build_guard(paths: dict, root: Path) -> GroundTruthGuard:
    data = root / "ddad_train_val"
    dirs, files = [], [root / "ddad.json", Path(paths["e3_ddad"]["gt_val_zip"]),
                       Path(paths["e3_ddad"]["moge_eval_ddad_zip"])]
    for sc in data.iterdir():
        if sc.is_dir():
            dirs += [sc / "point_cloud", sc / "semantic_segmentation_2d", sc / "instance_segmentation_2d"]
            files += list(sc.glob("scene_*.json"))
    dirs += [root / "official", Path(paths["e2_0"]["moge_eval_data_root"]) / "eval" / "DDAD"]
    dirs += [p for p in (REPO / paths["outputs_root"]).glob("*_ddad_gt*") if p.is_dir()]
    from metric_grounding.data.ddad_guard import ddad_guard_lists
    d2, f2 = ddad_guard_lists(paths, REPO / paths["outputs_root"])
    return GroundTruthGuard(forbidden_dirs=dirs + d2, forbidden_files=files + f2)


def build_model(name: str, weights: Path):
    if name == "unidepth_v2_vitl":
        from metric_grounding.models.fm_unidepth_unc import UniDepthV2Uncertainty
        return UniDepthV2Uncertainty(weights)
    if name == "moge2_vitl":
        from metric_grounding.models.fm_moge import MoGe2Model
        return MoGe2Model(weights)
    if name == "depth_pro":
        from metric_grounding.models.fm_depth_pro import DepthProModel
        return DepthProModel(weights)
    from metric_grounding.models.fm_dav2_metric import DAV2MetricModel
    return DAV2MetricModel(weights, encoder="vits")


def verify_weights(path: Path, hashes: dict) -> dict:
    out = {}
    for name, digest in hashes.items():
        f = path / name if path.is_dir() else path
        if sha256_file(f) != digest:
            raise RuntimeError(f"{f}: SHA256 does not match {PROTOCOL}")
        out[Path(f).name] = f
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--camera", required=True, choices=["K", "none"])
    ap.add_argument("--role", default="development", choices=["development", "test"])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--preregistration", default=None, help="required with --role test")
    a = ap.parse_args()
    if a.camera not in VARIANTS[a.model]:
        raise SystemExit(f"{a.model} has no camera mode {a.camera}")
    prereg = None
    if a.role == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not a.preregistration:
            raise SystemExit("test scenes need --preregistration (plan Section 8)")
        prereg = {"document": a.preregistration, "config": PREREG_CONFIG,
                  "config_sha256": check_preregistration(REPO, REPO / a.preregistration, REPO / PREREG_CONFIG)}
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    root = Path(paths["e3_ddad"]["ddad_root"])
    protocol = load_yaml(REPO / PROTOCOL)
    hashes = protocol["models"]["list"][a.model]["sha256"]
    weights = REPO / paths["fm_weights"][a.model]
    fdir = Path(a.frames).resolve()
    fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
    if fman["status"] != "completed" or fman["extra"]["frames_csv_sha256"] != sha256_file(fdir / "frames.csv"):
        raise SystemExit("frame list run incomplete or changed")
    with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
        frames = [r for r in csv.DictReader(f) if r["role"] == a.role]
    frames.sort(key=lambda r: (r["scene"], int(r["time_rank"])))
    name = f"e3_ddad_{a.model}_{a.camera}_{'dev' if a.role == 'development' else 'test'}"
    config = {"stage": "e3_ddad_inference", "model": a.model, "camera": a.camera, "role": a.role,
              "flip_pass": not a.no_flip, "depth_storage": "float16 npz_compressed, full resolution (D-A21.2)",
              "sigma_storage": "UniDepthV2 sigma, 1/4 resolution INTER_AREA, float16",
              "frames_run": str(fdir), "frames_csv_sha256": fman["extra"]["frames_csv_sha256"],
              "protocol_file": PROTOCOL, "seed": SEED, **({"preregistration": prereg} if prereg else {})}

    if a.resume:
        run_dir = Path(a.resume).resolve()
        if (run_dir / "manifest.json").exists():
            raise SystemExit("run already finished")
        old = load_yaml(run_dir / "config.yaml")
        if {k: old.get(k) for k in config} != config:
            raise SystemExit("config differs from the run being resumed")
    else:
        run_dir = make_run_dir(REPO / paths["outputs_root"], name)
        dump_yaml(config, run_dir / "config.yaml")
    log = logging.getLogger("e3_ddad_inf")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))

    csv_path = run_dir / "per_frame.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            done = {(r["scene"], r["sample_idx"]) for r in csv.DictReader(f)}
    segments = json.loads((run_dir / "segments.json").read_text()) if (run_dir / "segments.json").exists() else []
    segments.append({"start": time.strftime("%Y-%m-%dT%H:%M:%S"), "already_done": len(done)})
    (run_dir / "segments.json").write_text(json.dumps(segments, indent=1))
    log.info("== %s: %d frames, %d already done", name, len(frames), len(done))

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    guard = build_guard(paths, root)
    status, manifest, n_new = "failed", None, 0
    try:
        with guard:
            ckpts = verify_weights(weights, hashes)
            model = build_model(a.model, weights)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO,
                                      checkpoints=ckpts, seed=SEED,
                                      frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
            new_file = not csv_path.exists()
            with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
                w = csv.DictWriter(fcsv, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                for r in frames:
                    if (r["scene"], r["sample_idx"]) in done:
                        continue
                    bgr = cv2.imread(str(root / r["image"]), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"cannot read {r['image']}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, wid = rgb.shape[:2]
                    intr = ({k: float(r[k]) for k in ("fx", "fy", "cx", "cy")} if a.camera == "K" else None)

                    def run(img, k):
                        if a.model == "unidepth_v2_vitl":
                            return model.predict(img, k)
                        return model(img, k), None
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    pred, sigma = run(rgb, intr)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    d = pred.depth
                    row = {"scene": r["scene"], "sample_idx": r["sample_idx"], "time_rank": r["time_rank"],
                           "seconds": round(dt, 4), "inputs_used": json.dumps(pred.inputs_used)}
                    ok = np.isfinite(d) & (d > 0)
                    row["valid_frac"] = float(ok.mean())
                    row["median_depth"] = float(np.median(d[ok])) if ok.any() else ""
                    ex = pred.extra
                    row["pred_fx"] = ex.get("pred_fx", ex.get("pred_f_px", ""))
                    row["pred_fy"] = ex.get("pred_fy", ex.get("pred_f_px", ""))
                    row["pred_cx"], row["pred_cy"] = ex.get("pred_cx", ""), ex.get("pred_cy", "")
                    out = {"depth": d.astype(np.float16)}
                    if sigma is not None:
                        s_ok = np.isfinite(sigma)
                        row["sigma_mean"] = float(sigma[s_ok].mean()) if s_ok.any() else ""
                        row["sigma_p90"] = float(np.percentile(sigma[s_ok], 90)) if s_ok.any() else ""
                        out["sigma_q"] = cv2.resize(sigma, (wid // 4, h // 4), interpolation=cv2.INTER_AREA
                                                    ).astype(np.float16)
                    if not a.no_flip:
                        t1 = time.perf_counter()
                        pf, _ = run(np.ascontiguousarray(rgb[:, ::-1]), flipped_intrinsics(intr, wid))
                        torch.cuda.synchronize()
                        row["seconds_flip"] = round(time.perf_counter() - t1, 4)
                        row.update(flip_stats(d, pf.depth[:, ::-1]))
                    (run_dir / r["scene"]).mkdir(exist_ok=True)
                    np.savez_compressed(run_dir / r["scene"] / f"{int(r['sample_idx']):04d}.npz", **out)
                    w.writerow(row)
                    fcsv.flush()
                    n_new += 1
                    if n_new % 200 == 0:
                        log.info("%d new frames (last %s/%s, %.3f s)", n_new, r["scene"], r["sample_idx"], dt)
        status = "completed"
    except Exception:
        log.exception("inference failed")
        raise
    finally:
        if status == "completed":
            manifest["extra"] = {"frames_total": len(frames), "frames_new_this_segment": n_new,
                                 "segments": segments, "per_frame_csv_sha256": sha256_file(csv_path),
                                 "gt_guard": {"blocked_open_attempts": guard.blocked}}
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d new frames; %s", name, status, n_new, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
