"""Zp method stage 2: window signals and the Zp-B road-height anchor from the MapAnything run (GT guard, CPU).

Plan ``docs/z/zp_plan.md`` v2 Sections 2.4 / 2.5 (D-A30), config ``configs/experiments/zp_precheck.yaml``
(``signals``), functions ``verify/zp_signals.py``, crop geometry ``geometry/zp_crop.py``, road plane
``verify/x0_corridor.fm_road_plane`` (rule and seed of ``geometry/fm_road_scale.estimate_fm_plane_scale``, X0 F1
parameters). One run per dataset; consumes one completed ``run_zp_infer.py`` run (manifest and window files hashed).

Per window and view: the MapAnything depth is placed on an original-size canvas (``to_canvas``: bilinear inside the
crop box, NaN outside), the road plane is fitted with the original road mask and the original intrinsics, and the
camera height c above it is kept. Window anchor: ``c_fm_w`` = median of the usable views' c (>= ``min_frames``, else
unavailable), ``c_fm_ref`` = the reference view's (ablation); ``s_anchor = H_cal / c``. H_cal: DDAD the calibrated
``CAMERA_01`` height of the frame list (``cam_height_m``; constant within a window, checked); KITTI 1.65 m.

Window signals (Zp-C baselines and monitors, no GT): learned conf (``-mean`` / ``-min`` used by the analysis),
``mv_conf`` (descriptive), B_raw (median log depth above the road, reference view), median log depth of the reference
view and log ``metric_scaling_factor`` (Z-C3), M_cos / E_cos (1 - mean pairwise cosine of the per-view pooled final
multi-view / encoder features; layers 7 and 11 descriptive), B2 image statistics (mean over the 8 original images).

Inputs read inside the guard: the infer run, the road masks (DDAD: preliminary TwinLiteNet++ masks run; KITTI: the T6
sequence-input run), the original images. Frame lists, intrinsics and heights are read before the guard starts.

Usage (mg-repro):
    python scripts/run_zp_signals.py --dataset ddad --infer-run outputs/<ts>_zp_infer_ddad_dev --workers 4
    python scripts/run_zp_signals.py --dataset kitti --infer-run outputs/<ts>_zp_infer_kitti_dev --workers 4

Output: outputs/<YYYYMMDD-HHMMSS>_zp_signals_<dataset>_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    signals_per_window.csv, anchor_per_view.csv
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.zp_guard import zp_guard_lists  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402
from metric_grounding.verify import zp_signals as zs  # noqa: E402

CONFIG = "configs/experiments/zp_precheck.yaml"
NAN = float("nan")
VIEW_FIELDS = ["dataset", "group", "t", "view", "frame", "c_valid", "c_reason", "c_n_pixels", "c", "nx", "ny", "nz"]
WIN_FIELDS = (["dataset", "group", "t", "time_index", "frames", "H_cal", "n_c_valid", "c_fm_w", "c_fm_ref",
               "s_anchor_w", "s_anchor_ref", "conf_mean", "conf_min", "mvconf_mean", "mvconf_min", "b_raw",
               "logdepth_ref", "log_msf", "m_cos", "e_cos", "cos_mv_7", "cos_mv_11",
               "b2_lum_mean", "b2_lap_var", "b2_sat_frac"])
_GUARD = None


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def unpack_mask(z) -> np.ndarray:
    h, w = (int(x) for x in z["shape"])
    return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def eval_imported() -> bool:
    return any(m == "metric_grounding.eval" or m.startswith("metric_grounding.eval.") for m in sys.modules)


def work(job):
    """All windows of one scene / drive."""
    ds, group, S = job["dataset"], job["group"], job["signals"]
    F1 = S["f1"]
    stride = int(F1["stride"][ds])
    hashes, vrows, wrows = {}, [], []

    def load(p: Path) -> bytes:
        b = p.read_bytes()
        hashes[str(p)] = sha256_bytes(b)
        return b

    road_cache, b2_cache = {}, {}

    def road(fr: str) -> np.ndarray:
        if fr not in road_cache:
            if ds == "ddad":
                with np.load(io.BytesIO(load(Path(job["masks"]) / group / f"{int(fr):04d}.npz"))) as z:
                    road_cache[fr] = unpack_mask(z)
            else:
                with np.load(io.BytesIO(load(Path(job["masks"]) / group / "masks" / f"{fr}.npz"))) as z:
                    road_cache[fr] = z["road"] > 0
        return road_cache[fr]

    def b2(fr: str) -> dict:
        if fr not in b2_cache:
            b = load(Path(job["images"][fr]))
            bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"cannot decode {job['images'][fr]}")
            b2_cache[fr] = zs.image_stats(bgr)
        return b2_cache[fr]

    for w in job["windows"]:
        t = w["t"]
        with np.load(io.BytesIO(load(Path(job["infer_run"]) / "windows" / group / f"{t}.npz"))) as z:
            frames = [str(x) for x in z["frames"]]
            depth = z["depth_z"].astype(np.float32)
            conf = z["conf"].astype(np.float32)
            mv = z["mv_conf"].astype(np.float32)
            scale = float(z["scale"])
            f = {k: z[k].astype(np.float64) for k in ("f_mv_final", "f_encoder", "f_mv_7", "f_mv_11")}
        if frames != w["frames"]:
            raise RuntimeError(f"{group}/{t}: frames differ from windows.csv")
        g = zc.CropGeometry(*(int(w[k]) for k in ("orig_w", "orig_h", "rw", "rh", "ox", "oy", "out_w", "out_h")))
        if g != zc.crop_geometry(g.w, g.h, g.out_w, g.out_h):
            raise RuntimeError(f"{group}/{t}: crop geometry differs from zp_crop.crop_geometry")
        cs, canv0 = [], None
        for j, fr in enumerate(frames):
            intr = job["intr"][fr]
            rd = road(fr)
            if rd.shape != (g.h, g.w):
                raise RuntimeError(f"{group}/{fr}: road mask {rd.shape} != image {(g.h, g.w)}")
            canvas = zc.to_canvas(depth[j], g)
            if j == 0:
                canv0 = canvas
            res = xc.fm_road_plane(canvas, rd, intr, int(F1["min_road_pixels"]), int(F1["lmeds_samples"]),
                                   int(F1["lmeds_seed"]), f"{group}/{fr}", stride)
            n = res.get("n", [NAN] * 3)
            c = float(res["c"]) if res["valid"] else NAN
            cs.append(c)
            vrows.append({"dataset": ds, "group": group, "t": t, "view": j, "frame": fr, "c_valid": int(res["valid"]),
                          "c_reason": res.get("reason", ""), "c_n_pixels": res.get("n_pixels", 0), "c": c,
                          "nx": float(n[0]), "ny": float(n[1]), "nz": float(n[2])})
        hs = [job["H_cal"][fr] for fr in frames]
        if max(hs) - min(hs) > 1e-9:
            raise RuntimeError(f"{group}/{t}: H_cal changes inside the window")
        anc = zs.window_anchor(cs, hs[0], int(S["anchor_min_frames"]))
        cf = zs.conf_stats(conf)
        mvs = zs.conf_stats(mv)
        b2s = [b2(fr) for fr in frames]
        wrows.append({"dataset": ds, "group": group, "t": t, "time_index": w["time_index"], "frames": " ".join(frames),
                      "H_cal": hs[0], **anc, "conf_mean": cf["mean"], "conf_min": cf["min"],
                      "mvconf_mean": mvs["mean"], "mvconf_min": mvs["min"],
                      "b_raw": zs.b_raw(canv0, road(frames[0])), "logdepth_ref": zs.log_depth_median(canv0),
                      "log_msf": math.log(scale) if scale > 0 else NAN,
                      "m_cos": zs.cos_divergence(f["f_mv_final"]), "e_cos": zs.cos_divergence(f["f_encoder"]),
                      "cos_mv_7": zs.cos_divergence(f["f_mv_7"]), "cos_mv_11": zs.cos_divergence(f["f_mv_11"]),
                      **{k: float(np.mean([s[k] for s in b2s])) for k in ("b2_lum_mean", "b2_lap_var", "b2_sat_frac")}})
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    return f"{group}#{job.get('chunk', 0)}", vrows, wrows, hashes, blocked, eval_imported()


def build_jobs(ds: str, C: dict, paths: dict, infer_run: Path, inputs: dict) -> tuple:
    """Jobs per group and the method-side input directories (frame metadata read here, before the guard)."""
    I = C["inputs"][ds]
    S = C["signals"]
    with open(infer_run / "windows.csv", newline="", encoding="utf-8") as f:
        wins = list(csv.DictReader(f))
    by = {}
    for r in wins:
        by.setdefault(r["group"], []).append(r)
    jobs, intr, H, images = [], {}, {}, {}
    if ds == "ddad":
        fdir = REPO / I["frames_run"]
        for fn in ("manifest.json", "frames.csv"):
            inputs[str(fdir / fn)] = sha256_file(fdir / fn)
        with open(fdir / "frames.csv", newline="", encoding="utf-8") as f:
            meta = {(r["scene"], r["sample_idx"]): r for r in csv.DictReader(f) if r["role"] == "development"}
        root = Path(paths["e3_ddad"]["ddad_root"])
        masks = (REPO / S["road_masks"]["ddad"]).resolve()
        keep = [masks]
        for g, ws in by.items():
            fr_all = sorted({x for w in ws for x in w["frames"].split()}, key=int)
            for fr in fr_all:
                r = meta[(g, fr)]
                if float(r.get("skew", 0.0) or 0.0) != 0.0:
                    raise RuntimeError(f"{g}/{fr}: non-zero skew")
                intr[(g, fr)] = {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}
                H[(g, fr)] = float(r["cam_height_m"])
                images[(g, fr)] = str(root / r["image"])
    else:
        from metric_grounding.data.kitti_calib import load_kitti_calib
        seq = (REPO / S["road_masks"]["kitti"]).resolve()
        inputs[str(seq / "frames.txt")] = sha256_file(seq / "frames.txt")
        keep = [seq]
        root = Path(paths["kitti_raw_root"])
        hk = float(S["H_cal"]["kitti"])
        cal = {}
        for g, ws in by.items():
            date = g[:10]
            if date not in cal:
                for fn in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
                    inputs[str(root / date / fn)] = sha256_file(root / date / fn)
                cal[date] = load_kitti_calib(root / date).intrinsics()
            for fr in {x for w in ws for x in w["frames"].split()}:
                intr[(g, fr)] = cal[date]
                H[(g, fr)] = hk
                images[(g, fr)] = str(root / date / g / "image_02" / "data" / f"{fr}.png")
    for g in sorted(by):
        ws = sorted(by[g], key=lambda r: int(r["t"]))
        # time index of the reference frame inside the group (frame lists are sorted by time)
        windows = [{"t": r["t"], "frames": r["frames"].split(), "time_index": i,
                    **{k: r[k] for k in ("orig_w", "orig_h", "rw", "rh", "ox", "oy", "out_w", "out_h")}}
                   for i, r in enumerate(ws)]
        frs = {x for w in windows for x in w["frames"]}
        jobs.append({"dataset": ds, "group": g, "windows": windows, "signals": S, "infer_run": str(infer_run),
                     "masks": str(keep[0]), "intr": {fr: intr[(g, fr)] for fr in frs},
                     "H_cal": {fr: H[(g, fr)] for fr in frs}, "images": {fr: images[(g, fr)] for fr in frs}})
    return jobs, keep, len(wins)


def split_jobs(jobs: list, chunk: int) -> list:
    """Split every group job into consecutive blocks of ``chunk`` windows (0: unchanged). Windows are computed
    independently (``time_index`` is set before splitting; the per-frame caches are pure), so the rows are identical."""
    if chunk <= 0:
        return jobs
    out = []
    for j in jobs:
        ws = j["windows"]
        for i in range(0, len(ws), chunk):
            out.append({**j, "windows": ws[i:i + chunk], "chunk": i // chunk})
    return out


def checked_infer_run(run: Path, ds: str) -> dict:
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed" or m["config"]["dataset"] != ds or m["config"]["smoke"]:
        raise SystemExit(f"{run}: not a completed full {ds} zp_infer run")
    if m["extra"]["windows_csv_sha256"] != sha256_file(run / "windows.csv"):
        raise SystemExit(f"{run}: windows.csv changed")
    if m["extra"]["gt_guard"]["blocked_open_attempts"] or m["extra"]["gt_guard"]["eval_package_imported"]:
        raise SystemExit(f"{run}: guard not clean")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--infer-run", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-groups", type=int, default=0, help="smoke: only the first N scenes / drives")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    ds = a.dataset
    infer_run = (REPO / a.infer_run).resolve()
    im = checked_infer_run(infer_run, ds)
    inputs = {str(infer_run / "manifest.json"): sha256_file(infer_run / "manifest.json"),
              str(infer_run / "windows.csv"): sha256_file(infer_run / "windows.csv")}
    jobs, keep, n_win = build_jobs(ds, C, paths, infer_run, inputs)
    if a.limit_groups:
        jobs = jobs[:a.limit_groups]
        n_win = sum(len(j["windows"]) for j in jobs)
    n_groups = len(jobs)
    jobs = split_jobs(jobs, int(C["signals"]["chunk_windows"][ds]))
    name = f"zp_signals_{ds}_dev" + ("_smoke" if a.limit_groups else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("zp_signals")
    rc = {"stage": "zp_signals", "dataset": ds, "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "signals": C["signals"], "infer_run": str(infer_run.relative_to(REPO)),
          "infer_manifest_sha256": inputs[str(infer_run / "manifest.json")], "infer_commit": im["git"]["commit"],
          "groups": n_groups, "jobs": len(jobs), "chunk_windows": int(C["signals"]["chunk_windows"][ds]),
          "windows": n_win, "limit_groups": a.limit_groups, "preliminary_inputs": ["road_masks"] if ds == "ddad" else []}
    dump_yaml(rc, run_dir / "config.yaml")
    dirs, files = zp_guard_lists(paths, REPO / paths["outputs_root"], [run_dir, infer_run, *keep])
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, vrows, wrows, blocked, ev_any = "failed", [], [], [], eval_imported()
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for g, vr, wr, hs, bl, ev in ex.map(work, jobs):
                vrows += vr
                wrows += wr
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%s done (%d windows)", g, len(wr))
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        if len(wrows) != n_win or len(vrows) != 8 * n_win:
            raise RuntimeError("row count differs from the infer run")
        wrows.sort(key=lambda r: (r["group"], int(r["t"])))
        vrows.sort(key=lambda r: (r["group"], int(r["t"]), r["view"]))
        for fn, fields, rows in (("signals_per_window.csv", WIN_FIELDS, wrows), ("anchor_per_view.csv", VIEW_FIELDS,
                                                                                   vrows)):
            with open(run_dir / fn, "x", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                wr.writeheader()
                wr.writerows(rows)
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        n_anchor = sum(1 for r in wrows if math.isfinite(r["c_fm_w"]))
        manifest["extra"] = {"windows": len(wrows), "anchor_available": n_anchor,
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any,
                                          "n_forbidden_dirs": len(dirs), "n_forbidden_files": len(files)},
                             "input_sha256_sha256": sha256_file(run_dir / "input_sha256.json"),
                             **({fn.replace(".", "_") + "_sha256": sha256_file(run_dir / fn)
                                 for fn in ("signals_per_window.csv", "anchor_per_view.csv")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s); anchor available %d / %d", run_dir, status, n_anchor, len(wrows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
