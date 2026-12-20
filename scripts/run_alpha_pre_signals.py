"""alpha' pre-check method stage 2: corridor distance d_hat per frame, backbone and half width (CPU, GT guard).

Plan ``docs/alpha/alpha_precheck_plan.md`` v2 Section 3, config ``configs/experiments/alpha_pre_v1.yaml``, helpers
``verify/x0_corridor.py`` (unchanged) and ``geometry/alpha_roi.py``. Consumes one inference run of
``scripts/run_alpha_pre_infer.py`` (hashes checked) and, for the comparison row, the existing UniDepthV2+K dense
development runs (DDAD dev scenes, KITTI dev drives), masked to the same ROI.

Per frame and backbone: the depth on the original grid (MapAnything: nearest-neighbour canvas, NaN outside the crop;
UniDepthV2: NaN outside the same ROI), the F1 road plane fitted once and shared by both half widths, the fallback
plane when F1 is invalid (DDAD calibration; KITTI H = 1.65 m, zero pitch / roll for all 35 drives), one
back-projection, then d_hat for each half width (``near_from_points`` with the X0 corridor and support).

Runs inside a GroundTruthGuard (``data/zp_guard.py`` lists, in every worker); the exempt inputs are this run's
directory, the inference run, the frame-list run, the road-mask runs and the comparison depth runs.

Usage (mg-repro):
    python scripts/run_alpha_pre_signals.py --infer outputs/<run> [--workers 4]

Output: outputs/<YYYYMMDD-HHMMSS>_alpha_pre_signals_<dataset>[_smoke]/ manifest.json, config.yaml, run.log,
    input_sha256.json, signals_per_frame.csv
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
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.zp_guard import zp_guard_lists  # noqa: E402
from metric_grounding.geometry import alpha_roi as ar  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.geometry.plane import pitch_roll_from_normal  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/alpha_pre_v1.yaml"
NAN = float("nan")
_GUARD = None
WIDTHS = ("w15", "w10")
FIELDS = (["dataset", "split", "group", "frame", "time_rank", "backbone", "height", "width", "roi_px", "valid_px",
           "ma_scale", "f1_valid", "f1_reason", "f1_n_pixels", "f1_c", "f1_pitch_deg", "f1_roll_deg", "h_cal",
           "h_ratio", "corridor_plane", "plane_nx", "plane_ny", "plane_nz", "plane_c", "seconds"]
          + [f"{k}_{w}" for w in WIDTHS for k in ("d_hat", "n_window_px", "n_corridor")])


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def corridors(G: dict):
    """{w15: Corridor(1.5), w10: Corridor(1.0)} and the support (X0 constants)."""
    cors = {k: xc.Corridor(half_width_m=float(G["half_widths_m"][k]), **G["corridor"]) for k in WIDTHS}
    return cors, xc.Support(**G["support"])


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def unpack_mask(z) -> np.ndarray:
    h, w = (int(x) for x in z["shape"])
    return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def geo_of(arr) -> zc.CropGeometry:
    return zc.CropGeometry(*(int(x) for x in arr))


def backbone_rows(depth: np.ndarray, road: np.ndarray, intr: dict, fallback, h_cal: float, M: dict, cors: dict,
                  sup, stride: int, fid: str) -> dict:
    """d_hat for both half widths from one depth map on the original grid (NaN outside the ROI)."""
    F1 = M["f1"]
    f1 = xc.fm_road_plane(depth, road, intr, int(F1["min_road_pixels"]), int(F1["lmeds_samples"]),
                          int(F1["lmeds_seed"]), fid, stride)
    row = {"f1_valid": f1["valid"], "f1_reason": f1.get("reason", ""), "f1_n_pixels": f1["n_pixels"],
           "h_cal": h_cal, "valid_px": int(np.sum(np.isfinite(depth) & (depth > 0)))}
    if f1["valid"]:
        plane = (f1["n"], f1["c"])
        phi, psi = pitch_roll_from_normal(f1["n"])
        row.update(f1_c=f1["c"], f1_pitch_deg=math.degrees(phi), f1_roll_deg=math.degrees(psi),
                   h_ratio=h_cal / f1["c"], corridor_plane="f1")
    else:
        plane = fallback
        row["corridor_plane"] = "fallback"
    row.update(plane_nx=plane[0][0], plane_ny=plane[0][1], plane_nz=plane[0][2], plane_c=plane[1])
    X, rr, cc = xc.backproject(depth, intr)
    h = xc.heights_above_plane(X, *plane)
    area = depth.shape[0] * depth.shape[1]
    for w in WIDTHS:
        near = xc.near_from_points(X, rr, cc, h, cors[w], sup, area)
        row.update({f"d_hat_{w}": near["d_hat"], f"n_window_px_{w}": len(near["rows"]),
                    f"n_corridor_{w}": near["n_corridor"]})
    return row


def work(job):
    """One block of frames of one scene / drive: rows for every backbone."""
    ds, group, C = job["dataset"], job["group"], job["cfg"]
    M, cors_sup = C["method"], corridors(C["geometry"])
    cors, sup = cors_sup
    stride = int(M["f1"]["stride"][ds])
    hashes, rows = {}, []
    roi_cache = {}

    def load(p: Path) -> bytes:
        b = p.read_bytes()
        hashes[str(p)] = sha256_bytes(b)
        return b

    for fr in job["frames"]:
        t0 = time.perf_counter()
        fkey = fr["frame"]
        if ds == "ddad":
            with np.load(io.BytesIO(load(Path(job["masks"]) / group / f"{fkey}.npz"))) as z:
                road = unpack_mask(z)
            intr = {k: float(fr[k]) for k in ("fx", "fy", "cx", "cy")}
            h_cal = float(fr["cam_height_m"])
            fallback = xc.plane_from_pitch_roll(math.radians(float(fr["cam_pitch_deg"])),
                                                math.radians(float(fr["cam_roll_deg"])), h_cal)
        else:
            with np.load(io.BytesIO(load(Path(job["masks"]) / group / "masks" / f"{fkey}.npz"))) as z:
                road = z["road"] > 0
            intr = job["intr"]
            fb = M["fallback_plane"]["kitti"]
            h_cal = float(fb["height_m"])
            fallback = xc.plane_from_pitch_roll(math.radians(fb["pitch_deg"]), math.radians(fb["roll_deg"]), h_cal)
        with np.load(io.BytesIO(load(Path(job["infer"]) / "frames" / group / f"{fkey}.npz"))) as z:
            geo = geo_of(z["geo"])
            depth_small = z["depth_z"].astype(np.float32)
            ma_scale = float(z["scale"])
        if (geo.h, geo.w) != road.shape:
            raise RuntimeError(f"{group}/{fkey}: crop geometry {(geo.h, geo.w)} differs from the mask {road.shape}")
        if (geo.h, geo.w) not in roi_cache:
            roi_cache[(geo.h, geo.w)] = ar.roi_mask(geo)
        roi = roi_cache[(geo.h, geo.w)]
        depths = {C["backbones"]["main"]: ar.canvas_nearest(depth_small, geo)}
        if job.get("comparison"):
            p = Path(job["comparison"]) / group / (f"{fkey}.npz" if ds == "ddad" else f"{fkey}.npy")
            b = load(p)
            if ds == "ddad":
                with np.load(io.BytesIO(b)) as z:
                    dc = z["depth"].astype(np.float32)
            else:
                dc = np.load(io.BytesIO(b)).astype(np.float32)
            if dc.shape != road.shape:
                raise RuntimeError(f"{group}/{fkey}: comparison depth {dc.shape} differs from the mask {road.shape}")
            depths[C["backbones"]["comparison"]] = ar.mask_outside_roi(dc, roi)
        t_load = time.perf_counter() - t0
        for bb, depth in depths.items():
            t1 = time.perf_counter()
            row = {k: "" for k in FIELDS}
            row.update(dataset=ds, split=fr["split"], group=group, frame=fkey, time_rank=fr.get("time_rank", ""),
                       backbone=bb, height=road.shape[0], width=road.shape[1], roi_px=int(roi.sum()),
                       ma_scale=ma_scale if bb == C["backbones"]["main"] else "")
            row.update(backbone_rows(depth, road, intr, fallback, h_cal, M, cors, sup, stride, f"{group}/{fkey}"))
            row["seconds"] = round(time.perf_counter() - t1 + t_load / len(depths), 4)
            rows.append(row)
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return f"{group}#{job['chunk']}", rows, hashes, blocked, ev


def chunks(items, size: int):
    items = list(items)
    if size <= 0 or len(items) <= size:
        return [items]
    return [items[i:i + size] for i in range(0, len(items), size)]


def build_jobs(C: dict, paths: dict, infer: Path, icfg: dict, inputs: dict):
    """Jobs for the groups of the inference run; returns (jobs, keep dirs, frame ids)."""
    ds = icfg["dataset"]
    I = C["inputs"][ds]
    groups = list(icfg["groups"])
    done = {(r["group"], r["frame"]) for r in read_csv(infer / "frames.csv")}
    size = int(C["method"]["chunk_frames"])
    comp = (REPO / I["comparison_depth"]).resolve()
    completed(comp)
    inputs[str(comp / "manifest.json")] = sha256_file(comp / "manifest.json")
    jobs, keep, ids = [], [comp], []
    if ds == "ddad":
        fdir, mdir = (REPO / I["frames_run"]).resolve(), (REPO / I["road_masks"]).resolve()
        fman = completed(fdir)
        fsha = sha256_file(fdir / "frames.csv")
        if fman["extra"]["frames_csv_sha256"] != fsha:
            raise SystemExit("frames.csv changed")
        completed(mdir)
        mcfg = load_yaml(mdir / "config.yaml")
        if mcfg["frames_csv_sha256"] != fsha or mcfg["role"] != "development":
            raise SystemExit("mask run is not for the development frames of this frame list")
        ccfg = load_yaml(comp / "config.yaml")
        if ccfg["frames_csv_sha256"] != fsha or ccfg["role"] != "development":
            raise SystemExit("comparison depth run is not the development run of this frame list")
        inputs.update({str(fdir / "frames.csv"): fsha, str(mdir / "manifest.json"): sha256_file(mdir / "manifest.json")})
        keep += [fdir, mdir]
        by = {}
        for r in read_csv(fdir / "frames.csv"):
            if r["role"] == "development":
                r = dict(r, frame=f"{int(r['sample_idx']):04d}", split="dev")
                by.setdefault(r["scene"], []).append(r)
        for sc in groups:
            frs = sorted(by[sc], key=lambda r: int(r["time_rank"]))
            for ci, blk in enumerate(chunks(frs, size)):
                jobs.append({"dataset": ds, "group": sc, "chunk": ci, "frames": blk, "masks": str(mdir),
                             "infer": str(infer), "comparison": str(comp), "cfg": C})
            ids += [f"{sc}/{r['frame']}" for r in frs]
    else:
        root = Path(paths["kitti_raw_root"])
        split_of, mask_dir = {}, {}
        for split in ("dev", "retired"):
            sdir = (REPO / I["seq_inputs"][split]).resolve()
            completed(sdir)
            keep.append(sdir)
            inputs[str(sdir / "frames.txt")] = sha256_file(sdir / "frames.txt")
            for x in (sdir / "frames.txt").read_text(encoding="utf-8").splitlines():
                if x.strip():
                    dr, fr = x.strip().split("/")
                    split_of.setdefault(dr, (split, []))[1].append(fr)
                    mask_dir[dr] = str(sdir)
        ccfg = load_yaml(comp / "config.yaml")
        comp_drives = set(ccfg["sequences"])
        for dr in groups:
            split, frs = split_of[dr]
            cal = root / dr[:10]
            for f in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
                inputs[str(cal / f)] = sha256_file(cal / f)
            intr = load_kitti_calib(cal).intrinsics()
            use_comp = split == "dev"
            if use_comp and dr not in comp_drives:
                raise SystemExit(f"{dr}: not in the comparison depth run")
            frs = sorted(frs, key=int)
            for ci, blk in enumerate(chunks(frs, size)):
                jobs.append({"dataset": ds, "group": dr, "chunk": ci,
                             "frames": [{"frame": f, "split": split} for f in blk], "masks": mask_dir[dr],
                             "infer": str(infer), "comparison": str(comp) if use_comp else "", "intr": intr,
                             "cfg": C})
            ids += [f"{dr}/{f}" for f in frs]
    missing = [x for x in ids if tuple(x.split("/")) not in done]
    if missing:
        raise SystemExit(f"{len(missing)} frames missing from the inference run, e.g. {missing[:3]}")
    return jobs, keep, ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--infer", required=True, help="completed run of run_alpha_pre_infer.py")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    infer = (REPO / a.infer).resolve()
    iman = completed(infer)
    icfg = load_yaml(infer / "config.yaml")
    if icfg["config_sha256"] != sha256_file(REPO / CONFIG):
        raise SystemExit("inference run used a different alpha_pre config")
    if iman["extra"]["frames_csv_sha256"] != sha256_file(infer / "frames.csv"):
        raise SystemExit("inference frames.csv changed")
    ds, smoke = icfg["dataset"], bool(icfg["smoke"])
    inputs = {str(infer / "manifest.json"): sha256_file(infer / "manifest.json"),
              str(infer / "frames.csv"): sha256_file(infer / "frames.csv")}
    jobs, keep, ids = build_jobs(C, paths, infer, icfg, inputs)
    out_root = REPO / paths["outputs_root"]
    name = f"alpha_pre_signals_{ds}" + ("_smoke" if smoke else "")
    run_dir = make_run_dir(out_root, name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("alpha_pre_signals")
    rc = {"stage": "alpha_pre_signals", "dataset": ds, "smoke": smoke, "infer_run": str(infer),
          "infer_manifest_sha256": inputs[str(infer / "manifest.json")], "config_file": CONFIG,
          "config_sha256": sha256_file(REPO / CONFIG), "geometry": C["geometry"], "method": C["method"],
          "backbones": C["backbones"], "inputs": C["inputs"][ds], "groups": icfg["groups"], "jobs": len(jobs),
          "workers": a.workers, "preliminary_inputs": ["road_masks"] if ds == "ddad" else []}
    dump_yaml(rc, run_dir / "config.yaml")
    dirs, files = zp_guard_lists(paths, out_root, [run_dir, infer, *keep])
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, rows, blocked, ev_any = "failed", [], [], False
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for g, rws, hs, bl, ev in ex.map(work, jobs):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%s done (%d rows)", g, len(rws))
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        order = {C["backbones"]["main"]: 0, C["backbones"]["comparison"]: 1}
        rows.sort(key=lambda r: (r["group"], int(r["frame"]), order[r["backbone"]]))
        n_main = sum(r["backbone"] == C["backbones"]["main"] for r in rows)
        if n_main != len(ids):
            raise RuntimeError(f"{n_main} main rows for {len(ids)} frames")
        with open(run_dir / "signals_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    finally:
        cnt = {k: {bb: dict(Counter(str(r[k]) for r in rows if r["backbone"] == bb))
                   for bb in sorted({r["backbone"] for r in rows})} for k in ("corridor_plane", "f1_reason")}
        manifest["extra"] = {"rows": len(rows), "counts": cnt, "wall_seconds": round(time.perf_counter() - t0, 1),
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             **({"signals_csv_sha256": sha256_file(run_dir / "signals_per_frame.csv")}
                                if (run_dir / "signals_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
