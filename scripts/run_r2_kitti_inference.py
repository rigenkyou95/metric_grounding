"""R2: metric foundation-model inference on KITTI for the R2 confirmation (method side, no GT).

Plan ``docs/r2/r2_kitti_plan.md`` Sections 6-7 (decisions 1A, 2A, 3B). One variant per run, on the
KITTI full frame (E1 / V0 protocol), with the E1 wrappers unchanged; UniDepthV2 goes through the V0
uncertainty wrapper with ``resolution_level`` = 9 (decision 2A; byte-identical to the default on the
full frame, V0).

Two modes:
- ``full``: depth (float32 full size, ``<drive>/<frame>.npy``, as E1), predicted intrinsics, UniDepthV2
  sigma (statistics on the full frame and the TwinLiteNet++ road mask, plus ``sigma/<drive>/<frame>.npz``
  at 1/4 resolution, as V0), and one forward pass on the horizontally flipped image, stored only as
  frame statistics of |log D - log flip(D_flip)| (baseline B1, as E3-DDAD). With ``--reference-run``
  the depth must equal the reference run's depth byte for byte (T0-c) and is not stored again.
- ``flip_only``: reads the depth of an existing inference run (``--source-run``) and runs only the
  flipped pass. With ``--expected-hashes`` (an ``input_sha256.json`` of an earlier consumer of that run)
  every source file must have the recorded SHA256 (T0-a).

Every output and consumed file is hashed (per-frame ``depth_sha256`` / ``source_sha256`` and
``input_sha256.json``). The run is under ``GroundTruthGuard`` (Velodyne, the Eigen GT file, legacy
caches, GT-cache and evaluation runs are unreadable). ``--frames test`` needs ``--preregistration``
(``utils/prereg.py``: committed document, config hash, clean tree).

Usage (mg-fm; DA-V2 in mg-repro, as E1):
    python scripts/run_r2_kitti_inference.py --model depth_pro --intrinsics none --frames dev --mode full
    python scripts/run_r2_kitti_inference.py --model moge2_vitl --intrinsics kitti --frames dev --mode flip_only
        --source-run outputs/20261210-175748_clean_fm_moge2_vitl_kitti_dev
        --expected-hashes outputs/20261212-184623_clean_v0_signals_dev/input_sha256.json
    ... --resume outputs/<run>        # continue an interrupted run with the same arguments

Output: outputs/<YYYYMMDD-HHMMSS>_r2_kitti_<model>_<intrinsics>_<mode>_<frames>/
    manifest.json, config.yaml, run.log, per_frame.csv, input_sha256.json, segments.json, [depth, sigma]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import logging
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import run_fm_inference as rfi  # noqa: E402  (weights check, guard and model builders shared with E1)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import check_free_space  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)
from metric_grounding.verify.signals import quarter_map, region_stats  # noqa: E402

_spec = importlib.util.spec_from_file_location("e3inf", REPO / "scripts" / "run_e3_ddad_inference.py")
_e3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e3)
flip_stats = _e3.flip_stats                    # identical B1 definition to E3-DDAD
flipped_intrinsics = _e3.flipped_intrinsics

SEED = 0
RESOLUTION_LEVEL = 9                           # decision 2A
PREREG_CONFIG = "configs/experiments/r2_kitti_v1.yaml"
DEV_SEQ_INPUTS = "outputs/20261208-212106_clean_seq_inputs_dev"    # V0 development frames + road masks
TEST_SEQ_INPUTS = "outputs/20261208-202305_clean_seq_inputs_test"  # road masks of the Eigen-test drives
DEV_FRAMES = 3193
TEST_FRAMES = 697
DEPTH_BYTES = 1_863_128                        # one full-size float32 .npy
VARIANTS = {"unidepth_v2_vitl": ("kitti", "none"), "depth_pro": ("kitti", "none"),
            "moge2_vitl": ("kitti", "none"), "dav2_metric_vkitti_vits": ("none",)}
FIELDS = ["drive", "frame", "seconds", "seconds_flip", "valid_frac", "median_depth", "depth_sha256",
          "source_sha256", "depth_identical_to_reference", "flip_valid_frac", "flip_absdlog_median",
          "flip_absdlog_p90", "flip_absdlog_mean", "sigma_full_mean", "sigma_full_p90", "sigma_full_n",
          "sigma_road_mean", "sigma_road_p90", "sigma_road_n", "pred_fx", "pred_fy", "pred_cx", "pred_cy",
          "inputs_used"]


def npy_sha256(arr: np.ndarray) -> str:
    """SHA256 of ``np.save(arr)``: equals ``sha256_file`` of a file written with ``np.save``."""
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return sha256_bytes(buf.getvalue())


def norm_path(p) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def load_expected_hashes(path: Path) -> dict:
    """{normalised path: sha256} from an ``input_sha256.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {norm_path(k): v for k, v in data.items()}


def check_source(path: Path, expected: dict | None) -> str:
    """SHA256 of a source depth file; with ``expected``, it must be listed there with this hash."""
    digest = sha256_file(path)
    if expected is not None:
        key = norm_path(path)
        if key not in expected:
            raise RuntimeError(f"{path}: not listed in the expected-hash file")
        if expected[key] != digest:
            raise RuntimeError(f"{path}: SHA256 {digest} != recorded {expected[key]} (T0-a)")
    return digest


def pred_intrinsics(extra: dict) -> dict:
    """Predicted intrinsics in pixels (Depth Pro gives one focal length)."""
    return {"pred_fx": extra.get("pred_fx", extra.get("pred_f_px", "")),
            "pred_fy": extra.get("pred_fy", extra.get("pred_f_px", "")),
            "pred_cx": extra.get("pred_cx", ""), "pred_cy": extra.get("pred_cy", "")}


def frame_ids(frames: str, paths: dict) -> list:
    """``[drive/frame]`` in a fixed order: V0 development list, or the Eigen test split order (E1)."""
    if frames == "dev":
        ids = [ln.strip() for ln in (REPO / DEV_SEQ_INPUTS / "frames.txt").read_text().splitlines()
               if ln.strip()]
        if len(ids) != DEV_FRAMES:
            raise RuntimeError("development frame list has an unexpected length")
        return ids
    ids = [f"{e.drive}/{e.frame}" for e in read_split_file(Path(paths["monodepth2"]["eigen_test_files"]))]
    if len(ids) != TEST_FRAMES:
        raise RuntimeError("Eigen test split has an unexpected length")
    return ids


def build_guard(paths: dict) -> GroundTruthGuard:
    """E1 guard plus every GT-cache, evaluation and analysis run in outputs/."""
    g = rfi.build_guard(paths)
    out = REPO / paths["outputs_root"]
    extra = [p for p in out.iterdir() if p.is_dir() and any(
        t in p.name for t in ("gt_cache", "_eval", "headroom", "_analysis", "diag_intrinsics", "oracle"))]
    return GroundTruthGuard(forbidden_dirs=list(g.forbidden_dirs) + extra,
                            forbidden_files=list(g.forbidden_files))


def build_model(model: str, weights: Path):
    if model == "unidepth_v2_vitl":
        from metric_grounding.models.fm_unidepth_unc import UniDepthV2Uncertainty
        return UniDepthV2Uncertainty(weights, resolution_level=RESOLUTION_LEVEL)
    return rfi.build_model(model, weights)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--intrinsics", required=True, choices=["kitti", "none"])
    ap.add_argument("--frames", required=True, choices=["dev", "test"])
    ap.add_argument("--mode", required=True, choices=["full", "flip_only"])
    ap.add_argument("--source-run", default=None, help="flip_only: run holding <drive>/<frame>.npy")
    ap.add_argument("--expected-hashes", default=None, help="flip_only: input_sha256.json to check against")
    ap.add_argument("--reference-run", default=None, help="full: depth must equal this run's depth")
    ap.add_argument("--preregistration", default=None, help="required with --frames test")
    ap.add_argument("--limit", type=int, default=None, help="first N frames only (smoke test)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    if a.intrinsics not in VARIANTS[a.model]:
        raise SystemExit(f"{a.model} has no intrinsics mode {a.intrinsics}")
    if (a.mode == "flip_only") != (a.source_run is not None):
        raise SystemExit("--source-run is required with, and only with, --mode flip_only")
    if a.expected_hashes and a.mode != "flip_only":
        raise SystemExit("--expected-hashes only with --mode flip_only")
    if a.reference_run and a.mode != "full":
        raise SystemExit("--reference-run only with --mode full")
    prereg = None
    if a.frames == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not a.preregistration:
            raise SystemExit("test frames need --preregistration (plan Section 6, step 4)")
        prereg = {"document": a.preregistration, "config": PREREG_CONFIG,
                  "config_sha256": check_preregistration(REPO, REPO / a.preregistration, REPO / PREREG_CONFIG)}

    paths = load_yaml(REPO / a.paths)
    protocol = load_yaml(REPO / rfi.PROTOCOL)
    hashes, _ = rfi.expected_hashes(protocol, a.model)
    weights = REPO / paths["fm_weights"][a.model]
    ids = frame_ids(a.frames, paths)
    if a.limit:
        ids = ids[:a.limit]
    seq_dir = (REPO / (DEV_SEQ_INPUTS if a.frames == "dev" else TEST_SEQ_INPUTS)).resolve()
    src_dir = (REPO / a.source_run).resolve() if a.source_run else None
    ref_dir = (REPO / a.reference_run).resolve() if a.reference_run else None
    for d, label in ((src_dir, "source"), (ref_dir, "reference")):
        if d is None:
            continue
        cfg = load_yaml(d / "config.yaml")
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if (cfg["model"], cfg["intrinsics"]) != (a.model, a.intrinsics) or cfg.get("crop_aspect") \
                or cfg.get("pad_rows_like_full") or man["status"] != "completed":
            raise SystemExit(f"{label} run {d} is not a completed plain {a.model}/{a.intrinsics} run")
    expected = load_expected_hashes(REPO / a.expected_hashes) if a.expected_hashes else None

    store_depth = a.mode == "full" and ref_dir is None
    name = a.name or f"r2_kitti_{a.model}_{a.intrinsics}_{a.mode}_{a.frames}"
    if a.limit:
        name += f"_smoke{a.limit}"
    config = {"stage": "r2_kitti_inference", "plan": "docs/r2/r2_kitti_plan.md", "model": a.model,
              "intrinsics": a.intrinsics, "frames": a.frames, "frames_count": len(ids), "limit": a.limit,
              "mode": a.mode, "resolution_level": RESOLUTION_LEVEL if a.model == "unidepth_v2_vitl" else None,
              "crop_aspect": None, "pad_rows_like_full": False, "flip_pass": True,
              "store_depth": store_depth, "seq_inputs": str(seq_dir),
              "source_run": str(src_dir) if src_dir else None,
              "source_manifest_sha256": sha256_file(src_dir / "manifest.json") if src_dir else None,
              "expected_hashes": str((REPO / a.expected_hashes).resolve()) if a.expected_hashes else None,
              "expected_hashes_sha256": sha256_file(REPO / a.expected_hashes) if a.expected_hashes else None,
              "reference_run": str(ref_dir) if ref_dir else None,
              "reference_manifest_sha256": sha256_file(ref_dir / "manifest.json") if ref_dir else None,
              "seed": SEED, "protocol_file": rfi.PROTOCOL, "protocol_sha256": sha256_file(REPO / rfi.PROTOCOL),
              **({"preregistration": prereg} if prereg else {})}

    if a.resume:
        run_dir = Path(a.resume).resolve()
        if (run_dir / "manifest.json").exists():
            raise SystemExit("run already finished")
        old = load_yaml(run_dir / "config.yaml")
        if {k: old.get(k) for k in config} != config:
            raise SystemExit("config differs from the run being resumed")
    else:
        out_root = REPO / paths["outputs_root"]
        per_frame = (DEPTH_BYTES if store_depth else 0) + (70_000 if a.model == "unidepth_v2_vitl" else 0)
        check_free_space(out_root, int(len(ids) * per_frame * 1.2) + 2_000_000_000)
        run_dir = make_run_dir(out_root, name)
        dump_yaml(config, run_dir / "config.yaml")
    log = logging.getLogger("r2_kitti_inf")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))

    csv_path = run_dir / "per_frame.csv"
    inp_path = run_dir / "input_sha256.json"
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            done = {f"{r['drive']}/{r['frame']}" for r in csv.DictReader(f)}
    inputs = json.loads(inp_path.read_text(encoding="utf-8")) if inp_path.exists() else {}
    seg_path = run_dir / "segments.json"
    segments = json.loads(seg_path.read_text()) if seg_path.exists() else []
    segments.append({"start": time.strftime("%Y-%m-%dT%H:%M:%S"), "already_done": len(done)})
    seg_path.write_text(json.dumps(segments, indent=1))
    log.info("== %s: %d frames, %d already done", name, len(ids), len(done))

    import torch
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    guard = build_guard(paths)
    status, manifest, n_new = "failed", None, 0
    root = Path(paths["kitti_raw_root"])
    is_uni = a.model == "unidepth_v2_vitl"
    try:
        with guard:
            ckpts = rfi.verify_weights(weights, hashes)
            model = build_model(a.model, weights)
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO,
                                      checkpoints=ckpts, seed=SEED)

            def run(img, k):
                if is_uni:
                    return model.predict(img, k)
                return model(img, k), None

            calib = {}
            new_file = not csv_path.exists()
            with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
                w = csv.DictWriter(fcsv, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                for fid in ids:
                    if fid in done:
                        continue
                    drive, frame = fid.split("/")
                    date = drive[:10]
                    if date not in calib:
                        calib[date] = load_kitti_calib(root / date)
                    img_path = root / date / drive / "image_02" / "data" / f"{frame}.png"
                    inputs[str(img_path)] = sha256_file(img_path)
                    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"cannot read {img_path}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    wid = rgb.shape[1]
                    intr = calib[date].intrinsics() if a.intrinsics == "kitti" else None
                    row = {"drive": drive, "frame": frame}
                    if a.mode == "full":
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        pred, sigma = run(rgb, intr)
                        torch.cuda.synchronize()
                        row["seconds"] = round(time.perf_counter() - t0, 4)
                        d = pred.depth
                        row["depth_sha256"] = npy_sha256(d)
                        row["inputs_used"] = json.dumps(pred.inputs_used)
                        row.update(pred_intrinsics(pred.extra))
                        if ref_dir is not None:
                            ref = ref_dir / drive / f"{frame}.npy"
                            inputs[str(ref)] = sha256_file(ref)
                            if inputs[str(ref)] != row["depth_sha256"]:
                                diff = float(np.nanmax(np.abs(d - np.load(ref))))
                                raise RuntimeError(f"{fid}: depth differs from the reference run "
                                                   f"(max abs diff {diff:.3g} m) (T0-c)")
                            row["depth_identical_to_reference"] = 1
                        if store_depth:
                            (run_dir / drive).mkdir(exist_ok=True)
                            np.save(run_dir / drive / f"{frame}.npy", d, allow_pickle=False)
                        if sigma is not None:
                            mask_path = seq_dir / drive / "masks" / f"{frame}.npz"
                            inputs[str(mask_path)] = sha256_file(mask_path)
                            road = np.load(mask_path)["road"].astype(bool)
                            fs, rs = region_stats(sigma, None), region_stats(sigma, road)
                            row.update({"sigma_full_mean": fs["mean"], "sigma_full_p90": fs["p90"],
                                        "sigma_full_n": fs["n"], "sigma_road_mean": rs["mean"],
                                        "sigma_road_p90": rs["p90"], "sigma_road_n": rs["n"]})
                            (run_dir / "sigma" / drive).mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(run_dir / "sigma" / drive / f"{frame}.npz",
                                                sigma_quarter=quarter_map(sigma))
                    else:
                        src = src_dir / drive / f"{frame}.npy"
                        row["source_sha256"] = inputs[str(src)] = check_source(src, expected)
                        d = np.load(src)
                    ok = np.isfinite(d) & (d > 0)
                    row["valid_frac"] = float(ok.mean())
                    row["median_depth"] = float(np.median(d[ok])) if ok.any() else ""
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    pf, _ = run(np.ascontiguousarray(rgb[:, ::-1]), flipped_intrinsics(intr, wid))
                    torch.cuda.synchronize()
                    row["seconds_flip"] = round(time.perf_counter() - t1, 4)
                    row.update(flip_stats(d, pf.depth[:, ::-1]))
                    w.writerow(row)
                    fcsv.flush()
                    n_new += 1
                    if n_new % 200 == 0:
                        inp_path.write_text(json.dumps(inputs, indent=1), encoding="utf-8")
                        log.info("%d new frames (last %s)", n_new, fid)
        inp_path.write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        with open(csv_path, newline="", encoding="utf-8") as f:
            n_rows = sum(1 for _ in csv.DictReader(f))
        if n_rows != len(ids):
            raise RuntimeError(f"per_frame.csv has {n_rows} rows, expected {len(ids)}")
        status = "completed"
    except Exception:
        log.exception("inference failed")
        raise
    finally:
        if status == "completed":
            manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
            manifest["extra"] = {"frames_new_this_segment": n_new, "segments": segments,
                                 "per_frame_csv_sha256": sha256_file(csv_path),
                                 "input_sha256_json_sha256": sha256_file(inp_path),
                                 "gt_guard": {"blocked_open_attempts": guard.blocked,
                                              "eval_package_imported": any(
                                                  m.startswith("metric_grounding.eval") for m in sys.modules)}}
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d new frames; %s", name, status, n_new, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
