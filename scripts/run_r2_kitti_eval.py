"""R2: paired evaluation and failure decomposition of the 7 variants on KITTI (evaluation side, CPU).

Plan ``docs/r2/r2_kitti_plan.md`` Sections 2-5, config ``configs/experiments/r2_kitti_v1.yaml``.
Protocol ``standard_eigen`` (decision 1A): monodepth2 GT, Garg crop, 1 < gt < 80, predictions and GT clipped
to [1, 80], common valid pixels of all 7 variants (``eval.headroom.frame_values``, as E1), >= 50 pixels.
Per frame and variant: the E3 frame metrics (``run_e3_ddad_eval.frame_metrics``), the R1 oracle ladder and
depth bands (``eval.failure_decomp.frame_ladder``) and, for UniDepthV2, the per-pixel Spearman of sigma with
the pixel error (``sigma_error_spearman``, H6).

Integrity checks (plan Section 5):
- T0-b (test): raw AbsRel, RMSE and delta1 equal the E1 headroom run's ``per_frame.csv`` (|diff| <= 1e-9);
- T0-d (development, descriptive): AbsRel differences to the D-A16b evaluation (4 variants), which paired
  pixels over 4 instead of 7 variants.
Depth files are hashed; on the development frames they are also checked against the recorded hashes (T0-a).

GT: development = the GT-cache run (``monodepth2.npz``); test = monodepth2 ``gt_depths.npz`` (E1 verified it
bitwise against the Velodyne projection). Test frames need ``--preregistration`` and ``--test-inputs``.

Usage (mg-repro):
    python scripts/run_r2_kitti_eval.py --frames dev --workers 6

Output: outputs/<YYYYMMDD-HHMMSS>_r2_kitti_eval_<frames>/ manifest.json, config.yaml, run.log,
    input_sha256.json, decomp_per_frame.csv, t0_check.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.splits import read_split_file  # noqa: E402
from metric_grounding.eval.failure_decomp import frame_ladder, sigma_error_spearman  # noqa: E402
from metric_grounding.eval.headroom import frame_values  # noqa: E402
from metric_grounding.eval.metrics import positive_valid_mask  # noqa: E402
from metric_grounding.eval.protocols import STANDARD_EIGEN, standard_eigen_mask  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("e3eval", REPO / "scripts" / "run_e3_ddad_eval.py")
_e3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e3)
frame_metrics = _e3.frame_metrics              # identical frame metrics to E3-DDAD / R1

CONFIG = "configs/experiments/r2_kitti_v1.yaml"


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(p) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def paired_mask(gt: np.ndarray, preds) -> np.ndarray:
    """The mask ``frame_values`` uses: standard_eigen GT mask and every prediction finite and > 0."""
    m = standard_eigen_mask(gt, STANDARD_EIGEN)
    for p in preds:
        m &= positive_valid_mask(p, STANDARD_EIGEN.pred_min_exclusive)
    return m


def evaluate_frame(gt: np.ndarray, preds: dict, sigmas: dict, rng: dict, min_band: int) -> list:
    """Rows for one frame: one per variant (``frame_valid`` 0 and no metrics below 50 common pixels)."""
    fv = frame_values(gt, preds, STANDARD_EIGEN, "", "", -1)
    lo, hi = float(rng["lo"]), float(rng["hi"])
    bands = [tuple(b) for b in rng["bands"]]
    rows = []
    if fv is None:
        return [{"variant": v, "frame_valid": 0, "n_valid": 0} for v in preds]
    mask = paired_mask(gt, preds.values())
    idx = np.flatnonzero(mask)
    if idx.size != fv.common_pixels or not np.array_equal(gt[mask], fv.gt):
        raise RuntimeError("paired mask differs from frame_values")
    for v, p in preds.items():
        pv, g = fv.preds[v], fv.gt
        row = {"variant": v, "frame_valid": 1, "n_valid": int(idx.size)}
        row.update(frame_metrics(pv, g, lo, hi))
        row.update(frame_ladder(pv, g, lo, hi, bands, min_band))
        if v in sigmas:
            row.update(sigma_error_spearman(sigmas[v], idx, gt.shape[1], pv, g, lo, hi, row["s_star"]))
        rows.append(row)
    return rows


def work(job):
    drive, frames, depth_runs, sigma_runs, gt_src, expected, rng, min_band = job
    rows, hashes, checked = [], {}, 0
    if gt_src["kind"] == "cache":
        gtm = load_sparse_maps(Path(gt_src["path"]) / drive / "monodepth2.npz")
    else:
        ref = np.load(gt_src["path"], allow_pickle=True)["data"]
    for frame, index in frames:
        gt = gtm.dense(frame) if gt_src["kind"] == "cache" else ref[index]
        preds, sigmas = {}, {}
        for v, rd in depth_runs.items():
            dp = Path(rd) / drive / f"{frame}.npy"
            h = sha256_file(dp)
            if expected is not None and norm(dp) in expected:
                if expected[norm(dp)] != h:
                    raise RuntimeError(f"{dp}: SHA256 differs from the recorded hash (T0-a)")
                checked += 1
            hashes[str(dp)] = h
            preds[v] = np.load(dp)
        for v, rd in sigma_runs.items():
            sp = Path(rd) / "sigma" / drive / f"{frame}.npz"
            hashes[str(sp)] = sha256_file(sp)
            with np.load(sp) as z:
                sigmas[v] = z["sigma_quarter"].astype(np.float32)
        for r in evaluate_frame(gt, preds, sigmas, rng, min_band):
            rows.append({"drive": drive, "frame": frame, **r})
    return drive, rows, hashes, checked


def t0_compare(rows, ref_rows, names: dict, cols: dict, tol: float, name: str) -> dict:
    """Max |diff| per column between our raw metrics and a reference CSV (keyed by method, drive, frame)."""
    ref = {(r["method"], r["drive"], r["frame"]): r for r in ref_rows}
    worst, bad, missing = {c: 0.0 for c in cols}, 0, 0
    for r in rows:
        if r["frame_valid"] != 1:
            missing += 1
            continue
        e = ref.get((names[r["variant"]], r["drive"], r["frame"]))
        if e is None:
            missing += 1
            continue
        for ours, theirs in cols.items():
            d = abs(float(r[ours]) - float(e[theirs]))
            worst[ours] = max(worst[ours], d)
            bad += int(tol is not None and not d <= tol)
    return {"name": name, "rows": len(rows), "missing": missing, "violations": bad, "max_abs_diff": worst,
            "tolerance": tol, "pass": bad == 0 and missing == 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True, choices=["dev", "test"])
    ap.add_argument("--test-inputs", default=None)
    ap.add_argument("--preregistration", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    prereg = None
    variants = list(C["variants"])
    if a.frames == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not (a.preregistration and a.test_inputs):
            raise SystemExit("test frames need --preregistration and --test-inputs")
        prereg = {"document": a.preregistration, "config": CONFIG,
                  "config_sha256": check_preregistration(REPO, REPO / a.preregistration, REPO / CONFIG)}
        depth = C["test_reference"]["depth"]
        sigma = load_yaml(REPO / a.test_inputs)["sigma"]
        gt_src = {"kind": "npz", "path": str(Path(paths["monodepth2"]["eigen_gt_depths"]))}
        expected = None
    else:
        depth, sigma = C["dev_inputs"]["depth"], C["dev_inputs"]["sigma"]
        gt_src = {"kind": "cache", "path": str((REPO / C["frames"]["dev"]["gt_cache"]).resolve())}
        exp_file = REPO / C["dev_inputs"]["depth_expected_hashes"]
        expected = {norm(k): v for k, v in json.loads(exp_file.read_text(encoding="utf-8")).items()}
    if sorted(depth) != sorted(variants) or any(str(x).startswith("TBD") for x in depth.values()):
        raise SystemExit("depth runs incomplete")
    depth_runs = {v: str((REPO / depth[v]).resolve()) for v in variants}
    sigma_runs = {v: str((REPO / sigma[v]).resolve()) for v in sigma}
    for d in [*depth_runs.values(), *sigma_runs.values()]:
        m = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
        if m["status"] != "completed":
            raise SystemExit(f"{d}: not completed")
        if prereg and d in sigma_runs.values() and \
                ((m.get("config") or {}).get("preregistration") or {}).get("config_sha256") != prereg["config_sha256"]:
            raise SystemExit(f"{d}: not gated by this pre-registration")
    ids = [f"{r['drive']}/{r['frame']}" for r in read_csv(Path(depth_runs[variants[0]]) / "per_frame.csv")]
    if len(ids) != int(C["frames"][a.frames]["count"]):
        raise SystemExit("unexpected number of frames")
    index = {}
    if a.frames == "test":
        split = read_split_file(Path(paths["monodepth2"]["eigen_test_files"]))
        index = {f"{e.drive}/{e.frame}": e.index for e in split}
    drives = list(dict.fromkeys(i.split("/")[0] for i in ids))
    by_drive = {d: [(i.split("/")[1], index.get(i, -1)) for i in ids if i.startswith(d + "/")] for d in drives}

    name = a.name or f"r2_kitti_eval_{a.frames}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("r2_eval")
    rng, min_band = C["protocol"]["range"], int(C["protocol"]["min_band_px"])
    cfg = {"stage": "r2_kitti_eval", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
           "frames": a.frames, "protocol": "standard_eigen", "depth_runs": depth_runs, "sigma_runs": sigma_runs,
           "gt": gt_src, "range": rng, "min_band_px": min_band, **({"preregistration": prereg} if prereg else {})}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(Path(d) / "manifest.json"): sha256_file(Path(d) / "manifest.json")
              for d in {*depth_runs.values(), *sigma_runs.values()}}
    if gt_src["kind"] == "npz":
        inputs[gt_src["path"]] = sha256_file(gt_src["path"])
    else:
        for d in drives:
            p = Path(gt_src["path"]) / d / "monodepth2.npz"
            inputs[str(p)] = sha256_file(p)
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO, frame_list=ids)
    status, rows, t0 = "failed", [], {}
    try:
        jobs = [(d, by_drive[d], depth_runs, sigma_runs, gt_src, expected, rng, min_band) for d in drives]
        parts, n_checked = {}, 0
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (d, rws, hs, ck) in enumerate(ex.map(work, jobs)):
                parts[d] = rws
                inputs.update(hs)
                n_checked += ck
                log.info("%d / %d drives (%s)", i + 1, len(jobs), d)
        order = {fid: k for k, fid in enumerate(ids)}
        vorder = {v: k for k, v in enumerate(variants)}
        rows = sorted((r for d in drives for r in parts[d]),
                      key=lambda r: (order[f"{r['drive']}/{r['frame']}"], vorder[r["variant"]]))
        if expected is not None:     # T0-a: every depth file of the 4 reused runs matched its recorded hash
            t0["T0-a"] = {"files_checked_against_record": n_checked, "files_expected": 4 * len(ids),
                          "pass": n_checked == 4 * len(ids)}
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "decomp_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        tr = C["test_reference"]
        if a.frames == "test":
            e1 = [r for r in read_csv(REPO / tr["e1_headroom"] / "per_frame.csv")
                  if r["protocol"] == "standard_eigen" and r["variant"] == "raw"]
            t0["T0-b"] = t0_compare(rows, e1, tr["e1_method_names"],
                                    {"abs_rel": "AbsRel", "rmse": "RMSE", "delta1": "delta1"},
                                    float(tr["t0_tolerance"]), "T0-b")
        else:
            d16 = [dict(r, method=r["model"]) for r in read_csv(REPO / C["dev_inputs"]["d_a16b_eval"] / "per_frame_metrics.csv")]
            names = {"unidepth_v2_vitl_K": "unidepth_v2_vitl/kitti", "unidepth_v2_vitl_none": "unidepth_v2_vitl/none",
                     "depth_pro_K": "depth_pro/kitti", "moge2_vitl_K": "moge2_vitl/kitti"}
            sub = [r for r in rows if r["variant"] in names]
            c = t0_compare(sub, d16, names, {"abs_rel": "f0_AbsRel"}, None, "T0-d (descriptive)")
            diffs = []
            ref = {(r["method"], r["drive"], r["frame"]): float(r["f0_AbsRel"]) for r in d16}
            for r in sub:
                if r["frame_valid"] == 1:
                    diffs.append(r["abs_rel"] - ref[(names[r["variant"]], r["drive"], r["frame"])])
            diffs = np.asarray(diffs)
            c.update({"diff_median": float(np.median(diffs)), "abs_diff_p99": float(np.percentile(np.abs(diffs), 99)),
                      "abs_diff_max": float(np.abs(diffs).max()), "identical_frac": float((diffs == 0).mean())})
            t0["T0-d"] = c
        (run_dir / "t0_check.json").write_text(json.dumps(t0, indent=1), encoding="utf-8")
        log.info("T0: %s", json.dumps(t0))
        if a.frames == "test" and not t0["T0-b"]["pass"]:
            raise RuntimeError("T0-b failed: raw metrics differ from the E1 record")
        if a.frames == "dev" and not t0["T0-a"]["pass"]:
            raise RuntimeError("T0-a failed")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), "t0": t0,
                             "invalid_frames": sorted({f"{r['drive']}/{r['frame']}" for r in rows if r["frame_valid"] != 1}),
                             **({"decomp_csv_sha256": sha256_file(run_dir / "decomp_per_frame.csv")}
                                if (run_dir / "decomp_per_frame.csv").exists() else {})}
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
