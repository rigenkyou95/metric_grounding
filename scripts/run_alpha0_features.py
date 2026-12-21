"""alpha'-0 method stage 2: road plane, d_hat, d_hat_road, branch-B summary and token geometry (CPU, GT guard).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Sections 2.1-2.2. Consumes one cache run (``run_alpha0_cache.py``) and the
road masks. Road plane: KITTI / DDAD reuse the F1 plane and h_ratio of the alpha' pre-check signals run (v2.1,
mapanything_K rows; no LMedS re-run); AV2 / vKITTI2 fit F1 here (same rule, seed and stride table), with the
calibration plane of the frames run as fallback. d_hat for the primary (1.0 m) and sensitivity (1.5 m) half widths
on the nearest-neighbour canvas (as D-A33). Per group ``features/<group>.npz``: branch_b (n, D), tokgeo
(n, h_t, w_t, 8), frame keys; ``features_per_frame.csv``.

Usage (mg-ff3d):
    python scripts/run_alpha0_features.py --cache outputs/<run> [--masks outputs/<run>] [--workers 6]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0 import features as ft  # noqa: E402
from metric_grounding.alpha0 import rigs  # noqa: E402
from metric_grounding.alpha0.common import consume, fnum, read_csv, setup_log, write_csv  # noqa: E402
from metric_grounding.data.alpha0_guard import alpha0_guard_lists  # noqa: E402
from metric_grounding.geometry import alpha_roi as ar  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"
_GUARD = None
NAN = float("nan")


def _init(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def frame_features(depth_c, conf_c, intr_c, geo, road, intr, plane_info, fr, C):
    """One frame: scalar row, branch-B vector, token geometry."""
    G, Mt = C["geometry"], C["method"]
    cor = G["corridor"]
    sup = xc.Support(**G["support"])
    hw, hs = float(G["half_width_m"]), float(G["half_width_sensitivity_m"])
    dmax = float(G["d_max_m"])
    depth = ar.canvas_nearest(depth_c, geo)
    confo = ar.canvas_nearest(conf_c, geo)
    if plane_info.get("reuse"):
        f1_valid = int(plane_info["f1_valid"])
        plane = plane_info["plane"]
        h_ratio = plane_info["h_ratio"] if f1_valid else NAN
        f1_reason, f1_n = plane_info.get("f1_reason", ""), plane_info.get("f1_n_pixels", "")
    else:
        F1 = Mt["f1"]
        f1 = xc.fm_road_plane(depth, road, intr, int(F1["min_road_pixels"]), int(F1["lmeds_samples"]),
                              int(F1["lmeds_seed"]), f"{fr['group']}/{fr['frame']}", int(F1["stride"][fr["rig"]]))
        f1_valid, f1_reason, f1_n = int(f1["valid"]), f1.get("reason", ""), f1["n_pixels"]
        plane = (f1["n"], f1["c"]) if f1_valid else fr["fallback"]
        h_ratio = fr["h_cal"] / f1["c"] if f1_valid else NAN
    X, rr, cc = xc.backproject(depth, intr)
    h = xc.heights_above_plane(X, *plane)
    area = depth.shape[0] * depth.shape[1]
    a_min = float(G["support"]["a_min_fraction"]) * area
    row = {"f1_valid": f1_valid, "f1_reason": f1_reason, "f1_n_pixels": f1_n, "h_cal": fr["h_cal"],
           "h_ratio": h_ratio, "plane_nx": plane[0][0], "plane_ny": plane[0][1], "plane_nz": plane[0][2],
           "plane_c": plane[1]}
    near = {}
    for tag, w in (("w10", hw), ("w15", hs)):
        cc_ = xc.Corridor(half_width_m=w, **cor)
        near[tag] = xc.near_from_points(X, rr, cc, h, cc_, sup, area)
        row[f"d_hat_{tag}"] = near[tag]["d_hat"]
    d = near["w10"]["d_hat"]
    empty = int(not math.isfinite(d))
    ratio = h_ratio if (f1_valid and math.isfinite(h_ratio)) else 1.0
    d_road = d * ratio if not empty else NAN
    wpx = len(near["w10"]["rows"])
    wconf = confo[near["w10"]["rows"], near["w10"]["cols"]].astype(np.float64) if wpx else np.zeros(0)
    # crop-grid corridor region for the confidence aggregators
    Pc = ft.backproject_grid(depth_c, intr_c).reshape(-1, 3)
    hc = float(plane[1]) - Pc @ np.asarray(plane[0], dtype=np.float64)
    okc = np.isfinite(Pc[:, 2])
    reg = np.zeros(okc.shape, bool)
    reg[okc] = ft.corridor_pixels(Pc[okc], hc[okc], hw, float(cor["z_min_m"]), float(cor["z_max_m"]),
                                  float(cor["h_max_m"]))
    U = 1.0 / np.maximum(conf_c.astype(np.float64), 1e-6)
    u_reg = U.reshape(-1)[reg]
    fg = float(np.mean(hc[reg] >= float(cor["h_min_m"]))) if reg.any() else 0.0
    B = Mt["bta"]
    s = {"log_d_hat": math.log(min(d, 1e6)) if not empty else math.log(dmax),
         "log_d_hat_road": math.log(d_road) if not empty else math.log(dmax), "empty": empty,
         "log_h_ratio": math.log(h_ratio) if (f1_valid and math.isfinite(h_ratio)) else 0.0,
         "f1_valid": f1_valid, "log1p_window_px": math.log1p(wpx),
         "window_conf_med": float(np.median(np.log(wconf))) if wpx else 0.0,
         "window_conf_missing": int(wpx == 0),
         "roi_conf_med": float(np.median(np.log(conf_c.reshape(-1)[reg].astype(np.float64)))) if reg.any() else 0.0,
         "qfr": ft.qfr(u_reg, fg, float(B["qfr_min_fraction"])) if reg.any() else NAN,
         "eds": ft.eds_smr(U, reg.reshape(U.shape), float(B["eds_gradient_threshold"]), int(B["eds_window"]))
         if reg.any() else NAN}
    edges = ft.profile_edges(**{k: float(v) for k, v in G["profile_bins"].items()})
    prof = ft.band_profiles(X, h, hw, G["buffer_m"], float(cor["h_min_m"]), float(cor["h_max_m"]), edges, a_min)
    sv = dict(s)
    for k in ("qfr", "eds"):
        if not math.isfinite(sv[k]):
            sv[k] = 0.0
    bvec = ft.branch_b_vector(sv, prof)
    tg = ft.token_geometry(depth_c, conf_c, intr_c, plane, int(C["model"]["patch_px"]), hw, float(cor["z_min_m"]),
                           float(cor["z_max_m"]), float(cor["h_min_m"]), float(cor["h_max_m"]))
    row.update({"d_hat_road": d_road, "empty": empty, "window_px": wpx, "n_corridor_w10": near["w10"]["n_corridor"],
                "window_conf_med": s["window_conf_med"] if wpx else NAN, "roi_conf_med": s["roi_conf_med"],
                "roi_px": int(reg.sum()), "qfr": s["qfr"], "eds": s["eds"],
                "profile_main_sum": float(prof["main"].sum())})
    return row, bvec, tg


def work(job):
    C = job["cfg"]
    hashes, out_rows = {}, []
    cache = Path(job["cache"])
    p = cache / "maps" / f"{job['group']}.npz"
    hashes[str(p)] = sha256_file(p)
    with np.load(p) as z:
        D, Cf = z["depth_z"].astype(np.float32), z["conf"].astype(np.float32)
        intr_in, geo_a, keys = z["intr_in"], z["geo"], [str(x) for x in z["frame"]]
    geo = zc.CropGeometry(*(int(x) for x in geo_a))
    B, T = [], []
    for j, fr in enumerate(job["frames"]):
        if keys[j] != fr["frame"]:
            raise RuntimeError(f"{job['group']}: frame order differs from the cache")
        t0 = time.perf_counter()
        hashes[str(fr["mask"])] = sha256_file(fr["mask"])
        road = rigs.load_mask(fr)
        if road.shape != (geo.h, geo.w):
            raise RuntimeError(f"{job['group']}/{fr['frame']}: mask {road.shape} vs crop geometry {(geo.h, geo.w)}")
        ic = dict(zip(("fx", "fy", "cx", "cy"), (float(x) for x in intr_in[j])))
        pi = job["reuse"].get(fr["frame"], {}) if job["reuse"] else {}
        row, bv, tg = frame_features(D[j], Cf[j], ic, geo, road, fr["K"], pi, fr, C)
        row.update({"rig": fr["rig"], "group": fr["group"], "frame": fr["frame"], "split": fr["split"],
                    "index": fr["index"], "d_hat_prev_w10": pi.get("d_hat_w10", ""),
                    "seconds": round(time.perf_counter() - t0, 4)})
        out_rows.append(row)
        B.append(bv)
        T.append(tg)
    np.savez(Path(job["run_dir"]) / "features" / f"{job['group']}.npz", branch_b=np.stack(B),
             tokgeo=np.stack(T).astype(np.float16), frame=np.array(keys))
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return job["group"], out_rows, hashes, blocked, ev


def reuse_table(C, rig, inputs):
    """{group: {frame: plane info}} from the alpha' pre-check signals run (mapanything_K rows)."""
    sdir = (REPO / C["rigs"][rig]["alpha_pre_signals"]).resolve()
    consume(sdir, ["signals_per_frame.csv"], inputs)
    out = {}
    for r in read_csv(sdir / "signals_per_frame.csv"):
        if r["backbone"] != "mapanything_K":
            continue
        n = np.array([float(r["plane_nx"]), float(r["plane_ny"]), float(r["plane_nz"])])
        out.setdefault(r["group"], {})[r["frame"]] = {
            "reuse": True, "f1_valid": int(r["f1_valid"]), "plane": (n, float(r["plane_c"])),
            "h_ratio": fnum(r["h_ratio"]), "f1_reason": r["f1_reason"], "f1_n_pixels": r["f1_n_pixels"],
            "d_hat_w10": fnum(r["d_hat_w10"])}
    return sdir, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--masks", default=None, help="AV2 / vKITTI2: run_alpha0_masks.py run")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    cache = (REPO / a.cache).resolve()
    ccfg = load_yaml(cache / "config.yaml")
    inputs = {}
    cman = consume(cache, ["frames.csv"], inputs)
    if ccfg["config_sha256"] != sha256_file(REPO / CONFIG):
        raise SystemExit("cache run used a different alpha0 config")
    if cman["extra"]["frames_csv_sha256"] != sha256_file(cache / "frames.csv"):
        raise SystemExit("cache frames.csv changed")
    rig, smoke = ccfg["rig"], bool(ccfg["smoke"])
    keep = [cache]
    fr_run = Path(ccfg["frames_run"]) if ccfg["frames_run"] else None
    masks = (REPO / a.masks).resolve() if a.masks else None
    if rig in ("av2", "vkitti2"):
        if masks is None:
            raise SystemExit("--masks is required for AV2 / vKITTI2")
        consume(masks, ["per_frame.csv"], inputs)
        if load_yaml(masks / "config.yaml")["frames_run"] != str(fr_run):
            raise SystemExit("mask run uses a different frames run")
        keep += [fr_run, masks]
    frames = rigs.frames_for(rig, C, paths, REPO, inputs, fr_run, masks)
    if rig == "kitti":
        keep += [(REPO / p).resolve() for p in C["rigs"]["kitti"]["seq_inputs"].values()]
    if rig == "ddad":
        keep += [(REPO / C["rigs"]["ddad"][k]).resolve() for k in ("frames_run", "road_masks")]
    reuse = {}
    if rig in ("kitti", "ddad"):
        sdir, reuse = reuse_table(C, rig, inputs)
        keep.append(sdir)
    groups = list(ccfg["groups"])
    done = {(r["group"], r["frame"]) for r in read_csv(cache / "frames.csv")}
    by = {}
    for r in frames:
        if r["group"] in groups:
            by.setdefault(r["group"], []).append(r)
    jobs = []
    for g in groups:
        frs = sorted(by[g], key=lambda r: r["index"])
        miss = [r["frame"] for r in frs if (g, r["frame"]) not in done]
        if miss:
            raise SystemExit(f"{g}: {len(miss)} frames missing from the cache")
        jobs.append({"group": g, "frames": frs, "cache": str(cache), "reuse": reuse.get(g, {}), "cfg": C})
    name = f"alpha0_features_{rig}" + ("_smoke" if smoke else "")
    out_root = REPO / paths["outputs_root"]
    run_dir = make_run_dir(out_root, name)
    (run_dir / "features").mkdir()
    for j in jobs:
        j["run_dir"] = str(run_dir)
    log = setup_log(run_dir, name)
    rc = {"stage": "alpha0_features", "rig": rig, "smoke": smoke, "cache_run": str(cache),
          "masks_run": str(masks) if masks else "", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "groups": groups, "workers": a.workers, "branch_b": {"scalars": list(ft.B_SCALARS),
                                                             "bands": list(ft.PROFILE_BANDS)},
          "tokgeo": list(ft.TOKGEO)}
    dump_yaml(rc, run_dir / "config.yaml")
    dirs, files = alpha0_guard_lists(paths, out_root, [run_dir, *keep])
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, rows, blocked, ev_any, t0 = "failed", [], [], False, time.perf_counter()
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(dirs, files)) as ex:
            for g, rws, hs, bl, ev in ex.map(work, jobs):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%s done (%d frames, %d / %d)", g, len(rws), len(rows), len(done))
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval={ev_any}")
        write_csv(run_dir / "features_per_frame.csv", rows)
        manifest["frame_list"] = {"count": len(rows), "sha256": sha256_lines([f"{r['group']}/{r['frame']}" for r in rows])}
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"rows": len(rows), "wall_seconds": round(time.perf_counter() - t0, 1),
                             "f1_valid": dict(Counter(str(r["f1_valid"]) for r in rows)),
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             **({"features_csv_sha256": sha256_file(run_dir / "features_per_frame.csv")}
                                if status == "completed" else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s; %s", name, status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
