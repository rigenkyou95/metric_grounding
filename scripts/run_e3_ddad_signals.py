"""E3-DDAD method stage: frame-level signals S1, S2, S3, S5, S6, B1, B2 (plan Section 6.1). No GT.

Inputs: the seven completed ``run_e3_ddad_inference.py`` runs of one frame list (one per variant),
a completed ``run_e3_ddad_road_masks.py`` run and the frame list. Every worker runs inside
``GroundTruthGuard`` (``data/ddad_guard.py``); the evaluation package is never imported.

Signals per (variant, frame); definitions as V0 (D-A20, ``verify/signals.py``) unless stated:
- S1 = |log s_F1|, F1 of D-A16b (``geometry/fm_road_scale.py``) with the calibrated K and
  H = camera height from the calibrated extrinsics; road pixels on a stride-3 grid (DDAD frames have
  ~5x the KITTI pixel count; stride 3 gives ~60k road points per frame, the order of KITTI stride 1
  (~88k), at ~1 s per LMedS fit; stride 2 took ~2.5 s, 4-5 h for the development set).
- S5 (descriptive) = |log s_F1(t) - median log s_F1 over the valid frames t-5..t-1| (time order).
- S3 = median over the other architectures of the grid disagreement (V0 grid: Garg-fraction region,
  stride 8, offset 4, clip [1, 80]); each other architecture enters with its camera-input variant
  (UniDepthV2+K, Depth Pro+f, MoGe-2+fov, DA-V2).
- S2 (UniDepthV2 rows) = sigma mean / p90, full frame (from the inference run, full resolution)
  and road (quarter resolution: road mask downsampled with INTER_AREA, > 0.5; DDAD deviation from
  V0, which had full-resolution sigma).
- S6 = |log(f_pred / f_cal)| for variants without camera input that predict a focal length.
- B1 = flip-pass |log D - log flip(D_flip)| median and p90 (from the inference run).
- B2 = image mean luminance (gray, 0-255), Laplacian variance (gray, CV_64F), fraction of gray
  pixels >= 250.

Usage (mg-repro):
    python scripts/run_e3_ddad_signals.py --frames <run> --masks <run> --inference-runs <7 runs> --workers 6

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/ manifest.json, config.yaml, run.log, input_sha256.json,
    signals_per_frame.csv (one row per variant and frame)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.ddad_guard import ddad_guard_lists  # noqa: E402
from metric_grounding.geometry.fm_road_scale import estimate_fm_plane_scale  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.signals import region_stats, s1_road_inconsistency, sample_grid  # noqa: E402

MIN_ROAD_PIXELS = 2000
LMEDS_SAMPLES = 1000
LMEDS_SEED = 0
S1_STRIDE = 3
S5_WINDOW = 5
SAT_GRAY = 250
ARCH = {"unidepth_v2_vitl": "unidepth", "depth_pro": "depth_pro", "moge2_vitl": "moge",
        "dav2_metric_vkitti_vits": "dav2"}
S3_REP = {"unidepth": "unidepth_v2_vitl_K", "depth_pro": "depth_pro_K", "moge": "moge2_vitl_K",
          "dav2": "dav2_metric_vkitti_vits_none"}
_GUARD = None


def unpack_mask(z) -> np.ndarray:
    h, w = (int(x) for x in z["shape"])
    return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def image_stats(bgr: np.ndarray) -> dict:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {"b2_lum_mean": float(g.mean()), "b2_lap_var": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "b2_sat_frac": float((g >= SAT_GRAY).mean())}


def quarter_region(mask: np.ndarray, shape_q) -> np.ndarray:
    small = cv2.resize(mask.astype(np.float32), (shape_q[1], shape_q[0]), interpolation=cv2.INTER_AREA)
    return small > 0.5


def s5_series(s_f1, valid, window: int = S5_WINDOW):
    """Causal temporal inconsistency; inputs in time order. NaN without a valid current scale or history."""
    out, hist = [], []
    for s, v in zip(s_f1, valid):
        cur = math.log(s) if (v and s > 0 and math.isfinite(s)) else None
        past = [x for x in hist[-window:] if x is not None]
        out.append(abs(cur - float(np.median(past))) if (cur is not None and past) else float("nan"))
        hist.append(cur)
    return out


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def work(job):
    scene, frames, runs, mask_dir, root = job
    rows, hashes = [], {}
    for r in frames:
        sid = f"{int(r['sample_idx']):04d}"
        mp = Path(mask_dir) / scene / f"{sid}.npz"
        hashes[str(mp)] = sha256_file(mp)
        with np.load(mp) as z:
            road = unpack_mask(z)
        img = Path(root) / r["image"]
        hashes[str(img)] = sha256_file(img)
        bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
        b2 = image_stats(bgr)
        intr = {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}
        grids, per_v = {}, {}
        for v, rd in runs.items():
            dp = Path(rd) / scene / f"{sid}.npz"
            hashes[str(dp)] = sha256_file(dp)
            with np.load(dp) as z:
                depth = z["depth"].astype(np.float32)
                sig_q = z["sigma_q"].astype(np.float32) if "sigma_q" in z.files else None
            grids[v] = sample_grid(depth)
            f1 = estimate_fm_plane_scale(depth, road, intr, float(r["cam_height_m"]), MIN_ROAD_PIXELS,
                                         LMEDS_SAMPLES, LMEDS_SEED, f"{scene}/{r['sample_idx']}", stride=S1_STRIDE)
            row = {"variant": v, "scene": scene, "sample_idx": r["sample_idx"], "time_rank": r["time_rank"],
                   "road_pixels": int(road.sum()), "f1_valid": f1["valid"], "f1_reason": f1.get("reason", ""),
                   "f1_n": f1["n_pixels"], "f1_s": f1.get("s", ""), "f1_sigma": f1.get("sigma", ""),
                   "s1": s1_road_inconsistency(float(f1.get("s", float("nan"))), bool(f1["valid"])), **b2}
            if sig_q is not None:
                rs = region_stats(sig_q, quarter_region(road, sig_q.shape))
                row.update({"s2_road_mean_q": rs["mean"], "s2_road_p90_q": rs["p90"], "s2_road_n_q": rs["n"]})
            per_v[v] = row
        for v, row in per_v.items():
            own = ARCH[v.rsplit("_", 1)[0]]
            d = [float(np.median(np.abs(np.log(grids[v][ok] / grids[S3_REP[a]][ok]))))
                 for a in S3_REP if a != own
                 for ok in [np.isfinite(grids[v]) & np.isfinite(grids[S3_REP[a]])] if ok.any()]
            row["s3"] = float(np.median(d)) if d else float("nan")
            rows.append(row)
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return scene, rows, hashes, blocked, ev


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--inference-runs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    ap.add_argument("--role", default="development", choices=["development", "test"])
    ap.add_argument("--preregistration", default=None, help="required with --role test")
    a = ap.parse_args()
    a.name = a.name or f"e3_ddad_signals_{'dev' if a.role == 'development' else 'test'}"
    prereg = None
    if a.role == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not a.preregistration:
            raise SystemExit("test scenes need --preregistration")
        prereg = {"document": a.preregistration, "config_sha256": check_preregistration(
            REPO, REPO / a.preregistration, REPO / "configs/experiments/e3_ddad_v1.yaml")}
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    root = Path(paths["e3_ddad"]["ddad_root"])
    fdir, mdir = Path(a.frames).resolve(), Path(a.masks).resolve()
    fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
    fsha = fman["extra"]["frames_csv_sha256"]
    if fman["status"] != "completed" or fsha != sha256_file(fdir / "frames.csv"):
        raise SystemExit("frame list run incomplete or changed")
    mman = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    mcfg = load_yaml(mdir / "config.yaml")
    if mman["status"] != "completed" or mcfg["frames_csv_sha256"] != fsha or mcfg["role"] != a.role:
        raise SystemExit("mask run incomplete or for another frame list")
    runs, inf_rows = {}, {}
    for rd in a.inference_runs:
        rd = Path(rd).resolve()
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        c = load_yaml(rd / "config.yaml")
        if m["status"] != "completed" or c["frames_csv_sha256"] != fsha or c["role"] != a.role:
            raise SystemExit(f"{rd}: not a completed {a.role} run of this frame list")
        if m["extra"]["per_frame_csv_sha256"] != sha256_file(rd / "per_frame.csv"):
            raise SystemExit(f"{rd}: per_frame.csv changed")
        v = f"{c['model']}_{c['camera']}"
        if v in runs:
            raise SystemExit(f"two runs for {v}")
        runs[v] = str(rd)
        inf_rows[v] = {(r["scene"], r["sample_idx"]): r for r in read_csv(rd / "per_frame.csv")}
    if set(S3_REP.values()) - set(runs):
        raise SystemExit("S3 needs the four camera-input variants")
    frames = [r for r in read_csv(fdir / "frames.csv") if r["role"] == a.role]
    by_scene = {}
    for r in frames:
        by_scene.setdefault(r["scene"], []).append(r)

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("e3_signals")
    cfg = {"stage": "e3_ddad_signals", "frames_run": str(fdir), "frames_csv_sha256": fsha, "masks_run": str(mdir),
           "inference_runs": runs, "min_road_pixels": MIN_ROAD_PIXELS, "lmeds_samples": LMEDS_SAMPLES,
           "lmeds_seed": LMEDS_SEED, "s1_stride": S1_STRIDE, "s5_window": S5_WINDOW, "sat_gray": SAT_GRAY,
           "s3_representatives": S3_REP, "H": "cam_height_m of frames.csv (calibrated extrinsic z)",
           "K_for_F1": "calibrated fx, fy, cx, cy", "role": a.role,
           **({"preregistration": prereg} if prereg else {})}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(Path(d) / f): sha256_file(Path(d) / f) for d in [fdir, mdir, *runs.values()]
              for f in ("manifest.json",)}
    dirs, files = ddad_guard_lists(paths, REPO / paths["outputs_root"])
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO, seed=LMEDS_SEED,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
    status, rows, blocked, ev_any = "failed", [], [], False
    try:
        jobs = [(sc, fr, runs, str(mdir), str(root)) for sc, fr in by_scene.items()]
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for i, (sc, rws, hs, bl, ev) in enumerate(ex.map(work, jobs)):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%d / %d scenes (%s)", i + 1, len(jobs), sc)
        # S5 (causal, per scene and variant, time order), and columns from the inference runs
        by_key = {}
        for r in rows:
            by_key.setdefault((r["variant"], r["scene"]), []).append(r)
        for (v, sc), rs in by_key.items():
            rs.sort(key=lambda r: int(r["time_rank"]))
            s5 = s5_series([float(r["f1_s"]) if r["f1_s"] != "" else float("nan") for r in rs],
                           [bool(r["f1_valid"]) for r in rs])
            for r, x in zip(rs, s5):
                r["s5"] = x
        for r in rows:
            ir = inf_rows[r["variant"]][(r["scene"], r["sample_idx"])]
            fr = next(f for f in by_scene[r["scene"]] if f["sample_idx"] == r["sample_idx"])
            r["b1_flip_median"], r["b1_flip_p90"] = ir["flip_absdlog_median"], ir["flip_absdlog_p90"]
            r["s2_full_mean"], r["s2_full_p90"] = ir["sigma_mean"], ir["sigma_p90"]
            r["s6"] = (abs(math.log(float(ir["pred_fx"]) / float(fr["fx"])))
                       if r["variant"].endswith("_none") and ir["pred_fx"] not in ("", None) else "")
        rows.sort(key=lambda r: (r["variant"], r["scene"], int(r["time_rank"])))
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "signals_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), "gt_guard": {"blocked_open_attempts": blocked,
                                                              "eval_package_imported": ev_any},
                             **({"signals_csv_sha256": sha256_file(run_dir / "signals_per_frame.csv"),
                                 "input_sha256_json": sha256_file(run_dir / "input_sha256.json")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
