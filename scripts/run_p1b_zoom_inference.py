"""P1b-lite: zoom and flip passes of UniDepthV2 on the development subset (method side, no ground truth).

Plan ``docs/p1/p1bc_plan.md`` 2.2 and 2.4, config ``configs/experiments/p1b_lite.yaml``. One run per dataset, both
UniDepthV2 variants (RGB only, +K) with one model instance and the resolution level of the stored runs (DDAD: default,
as E3; KITTI: 9, as R2). Per frame and variant:
- base pass on the full image; T0-depth: the depth must equal the stored depth byte for byte (DDAD: float16 cast
  against the E3 npz; KITTI: float32 against the npy the R2 flip runs read);
- flip pass (principal point mirrored), B1 / B1_scale / B1_struct (``verify.zoom.b1_split``); T0-B1: B1 must equal
  the stored ``flip_absdlog_median`` exactly;
- for each zoom factor s: centre crop, cubic up-sampling to (H, W), +K with the exact zoomed intrinsics; m_s and
  pixel count against the base pass; alpha by least squares through the origin on log s_eff.
A T0 mismatch stops the run (status failed) and logs the largest difference.

Everything runs under ``GroundTruthGuard`` with the DDAD (E3 + P1) and KITTI (R2) lists combined: LiDAR, scene JSON,
GT caches and every evaluation / analysis run are unreadable. Only frame ids and intrinsics come from the subset run.

Usage (mg-fm):
    python scripts/run_p1b_zoom_inference.py --dataset ddad --subset outputs/<ts>_p1b_subset_prelim
    python scripts/run_p1b_zoom_inference.py --dataset kitti --subset outputs/<ts>_p1b_subset_prelim

Output: outputs/<YYYYMMDD-HHMMSS>_p1b_zoom_<dataset>_dev/ manifest.json, config.yaml, run.log, per_frame.csv,
    input_sha256.json
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.p1_guard import P1_EXTRA_RUN_PATTERNS  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import zoom as zm  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "p1b_lite.yaml"
SEED = 0
MODEL = "unidepth_v2_vitl"
EXTRA_PATTERNS = P1_EXTRA_RUN_PATTERNS + ("*_p1_sigma_direction*", "*_p1b_analysis*")


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tag(s: float) -> str:
    return "s" + f"{s:.1f}".replace(".", "")


def fields(factors) -> list:
    f = ["dataset", "scene", "frame", "variant", "seconds", "depth_identical", "b1_valid_frac", "b1", "b1_scale",
         "b1_struct", "b1_stored", "b1_equal", "pred_fx"]
    for s in factors:
        t = tag(s)
        f += [f"{t}_sx", f"{t}_sy", f"{t}_seff", f"{t}_m", f"{t}_n", f"{t}_pred_fx"]
    return f + ["alpha"]


def build_guard(paths: dict, e3, r2) -> GroundTruthGuard:
    root = Path(paths["e3_ddad"]["ddad_root"])
    g1 = e3.build_guard(paths, root)
    g2 = r2.build_guard(paths)
    out = REPO / paths["outputs_root"]
    extra = [p for pat in EXTRA_PATTERNS for p in out.glob(pat) if p.is_dir()]
    return GroundTruthGuard(forbidden_dirs=list(g1.forbidden_dirs) + list(g2.forbidden_dirs) + extra,
                            forbidden_files=list(g1.forbidden_files) + list(g2.forbidden_files))


def same_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--subset", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N subset frames only (smoke test)")
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    I = C["inference"]
    DI = I[a.dataset]
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    e3 = _load("e3inf", "run_e3_ddad_inference.py")
    r2 = _load("r2inf", "run_r2_kitti_inference.py")

    sdir = (REPO / a.subset).resolve()
    sman = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    sub_file = sdir / ("ddad_subset.csv" if a.dataset == "ddad" else "kitti_subset.txt")
    if sman["status"] != "completed" or sman["extra"][f"{a.dataset}_subset_sha256"] != sha256_file(sub_file):
        raise SystemExit("subset run incomplete or changed")
    if a.dataset == "ddad":
        with open(sub_file, newline="", encoding="utf-8") as f:
            frames = [{"scene": r["scene"], "frame": r["sample_idx"], "image": r["image"],
                       "K": {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}} for r in csv.DictReader(f)]
    else:
        frames = [{"scene": x.split("/")[0], "frame": x.split("/")[1]}
                  for x in sub_file.read_text().splitlines() if x.strip()]
    if a.limit:
        frames = frames[:a.limit]
    variants, factors = list(I["variants"]), [float(s) for s in I["zoom_factors"]]
    stored_git = {}
    for v in variants:      # completed is required; the E3 DDAD dev runs are dirty-tree (preliminary) runs, recorded
        man = json.loads((REPO / DI["depth_runs"][v] / "manifest.json").read_text(encoding="utf-8"))
        if man["status"] != "completed":
            raise SystemExit(f"{v}: stored depth run is not completed")
        stored_git[v] = {"commit": man["git"]["commit"], "dirty": man["git"]["dirty"]}

    stored_b1 = {}
    for v in variants:
        src = REPO / (DI["depth_runs"][v] if a.dataset == "ddad" else DI["flip_runs"][v]) / "per_frame.csv"
        key = ("scene", "sample_idx") if a.dataset == "ddad" else ("drive", "frame")
        with open(src, newline="", encoding="utf-8") as f:
            stored_b1[v] = {(r[key[0]], r[key[1]]): r["flip_absdlog_median"] for r in csv.DictReader(f)}

    name = f"p1b_zoom_{a.dataset}_dev"
    config = {"stage": "p1b_zoom_inference", "dataset": a.dataset, "model": MODEL, "variants": variants,
              "zoom_factors": factors, "resolution_level": DI["resolution_level"], "subset_run": str(sdir),
              "subset_sha256": sha256_file(sub_file), "limit": a.limit, "config_file": str(CONFIG.relative_to(REPO)),
              "config_sha256": sha256_file(CONFIG), "inference": DI, "seed": SEED,
              "guard_extra_patterns": list(EXTRA_PATTERNS), "stored_depth_runs_git": stored_git}
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    dump_yaml(config, run_dir / "config.yaml")
    log = logging.getLogger("p1b_zoom")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.info("== %s: %d frames x %d variants", name, len(frames), len(variants))

    import torch
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from metric_grounding.models.fm_unidepth_unc import UniDepthV2Uncertainty
    protocol = load_yaml(REPO / e3.PROTOCOL)
    weights = REPO / paths["fm_weights"][MODEL]
    guard = build_guard(paths, e3, r2)
    inputs, status, manifest, n = {}, "failed", None, 0
    ddad_root = Path(paths["e3_ddad"]["ddad_root"])
    kitti_root = Path(paths["kitti_raw_root"])
    calib = {}
    try:
        with guard:
            ckpts = e3.verify_weights(weights, protocol["models"]["list"][MODEL]["sha256"])
            model = UniDepthV2Uncertainty(weights, resolution_level=DI["resolution_level"])
            manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO, checkpoints=ckpts,
                                      seed=SEED, frame_list=[f"{r['scene']}/{r['frame']}" for r in frames])
            with open(run_dir / "per_frame.csv", "w", newline="", encoding="utf-8") as fcsv:
                w = csv.DictWriter(fcsv, fieldnames=fields(factors), lineterminator="\n")
                w.writeheader()
                for r in frames:
                    if a.dataset == "ddad":
                        img_path = ddad_root / r["image"]
                    else:
                        date = r["scene"][:10]
                        img_path = kitti_root / date / r["scene"] / "image_02" / "data" / f"{r['frame']}.png"
                        if date not in calib:
                            from metric_grounding.data.kitti_calib import load_kitti_calib
                            calib[date] = load_kitti_calib(kitti_root / date).intrinsics()
                        r["K"] = calib[date]
                    inputs[str(img_path)] = sha256_file(img_path)
                    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"cannot read {img_path}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, wid = rgb.shape[:2]
                    for v in variants:
                        intr = r["K"] if v.endswith("_K") else None
                        t0 = time.perf_counter()
                        pred, _ = model.predict(rgb, intr)
                        d = pred.depth
                        row = {"dataset": a.dataset, "scene": r["scene"], "frame": r["frame"], "variant": v,
                               "pred_fx": pred.extra.get("pred_fx", "")}
                        # T0-depth
                        if a.dataset == "ddad":
                            sp = REPO / DI["depth_runs"][v] / r["scene"] / f"{int(r['frame']):04d}.npz"
                            inputs[str(sp)] = sha256_file(sp)
                            with np.load(sp) as z:
                                ref = z["depth"]
                            mine = d.astype(np.float16)
                        else:
                            sp = REPO / DI["depth_runs"][v] / r["scene"] / f"{r['frame']}.npy"
                            inputs[str(sp)] = sha256_file(sp)
                            ref, mine = np.load(sp), d
                        if not same_bytes(mine, ref):
                            diff = float(np.nanmax(np.abs(mine.astype(np.float64) - ref.astype(np.float64))))
                            raise RuntimeError(f"{r['scene']}/{r['frame']} {v}: depth differs from the stored run "
                                               f"(max abs diff {diff:.3g} m) (T0-depth)")
                        row["depth_identical"] = 1
                        # flip pass, B1 split, T0-B1
                        pf, _ = model.predict(np.ascontiguousarray(rgb[:, ::-1]), e3.flipped_intrinsics(intr, wid))
                        b = zm.b1_split(d, pf.depth[:, ::-1])
                        row.update(b)
                        stored = stored_b1[v][(r["scene"], r["frame"])]
                        row["b1_stored"] = stored
                        if float(stored) != b["b1"]:
                            raise RuntimeError(f"{r['scene']}/{r['frame']} {v}: B1 {b['b1']!r} != stored {stored} "
                                               f"(diff {abs(b['b1'] - float(stored)):.3g}) (T0-B1)")
                        row["b1_equal"] = 1
                        # zoom passes
                        logs, ms = [], []
                        for s in factors:
                            box = zm.crop_box(h, wid, s)
                            sx, sy, se = zm.effective_factors(box)
                            k2 = zm.zoom_intrinsics(intr, box) if intr is not None else None
                            ps, _ = model.predict(zm.zoom_image(rgb, box), k2)
                            m, npx = zm.zoom_log_ratio(d, ps.depth, box)
                            t = tag(s)
                            row.update({f"{t}_sx": sx, f"{t}_sy": sy, f"{t}_seff": se, f"{t}_m": m, f"{t}_n": npx,
                                        f"{t}_pred_fx": ps.extra.get("pred_fx", "")})
                            logs.append(math.log(se))
                            ms.append(m)
                        row["alpha"] = zm.fit_alpha(logs, ms)
                        row["seconds"] = round(time.perf_counter() - t0, 3)
                        w.writerow(row)
                    fcsv.flush()
                    n += 1
                    if n % 50 == 0:
                        log.info("%d / %d frames (%s/%s)", n, len(frames), r["scene"], r["frame"])
        status = "completed"
    except Exception:
        log.exception("P1b zoom inference failed")
        raise
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        if manifest is not None:
            manifest["extra"] = {"frames": n, "per_frame_csv_sha256": sha256_file(run_dir / "per_frame.csv"),
                                 "t0": "all frames: depth byte-identical and B1 equal" if status == "completed"
                                 else "stopped", "gt_guard": {"blocked_open_attempts": guard.blocked}}
            write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s, %d frames; %s", name, status, n, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
