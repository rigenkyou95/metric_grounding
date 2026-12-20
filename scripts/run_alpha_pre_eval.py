"""alpha' pre-check evaluation stage: LiDAR d* in the common ROI, labels, rates, B_raw, scene-level CRC (CPU).

Plan ``docs/alpha/alpha_precheck_plan.md`` v2 Sections 3-5, config ``configs/experiments/alpha_pre_v1.yaml``,
helpers ``eval/x0_eval.py``, ``eval/alpha_pre.py``, ``eval/scene_crc.py``. Evaluation side: reads LiDAR (DDAD point
clouds with the scene-JSON datum poses; KITTI Velodyne). Consumes the method-stage runs of
``scripts/run_alpha_pre_signals.py`` (hashes checked) and, for the corridor split of dangerous frames, the depth
inputs those runs used.

Usage (mg-repro):
    python scripts/run_alpha_pre_eval.py --signals outputs/<ddad run> --signals outputs/<kitti run> [--workers 4]

Output: outputs/<YYYYMMDD-HHMMSS>_alpha_pre_eval[_smoke]/ manifest.json, config.yaml, run.log, input_sha256.json,
    gt_per_frame.csv, eval_per_frame.csv (frame x backbone x half width), rates.csv, split.csv, auroc.csv,
    crc_splits.csv, crc_summary.csv, summary.json (decision steps of plan Section 5, computed mechanically)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.ddad import load_lidar, scene_frames, scene_json_path  # noqa: E402
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin  # noqa: E402
from metric_grounding.eval import alpha_pre as ap_  # noqa: E402
from metric_grounding.eval import scene_crc as crc  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.geometry import alpha_roi as ar  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/alpha_pre_v1.yaml"
NAN = float("nan")
WIDTHS = ("w15", "w10")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with open(p, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def json_safe(x):
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def corridors(G: dict):
    return ({k: xc.Corridor(half_width_m=float(G["half_widths_m"][k]), **G["corridor"]) for k in WIDTHS},
            xc.Support(**G["support"]))


# ------------------------------------------------------------------------------------------- per block (worker)

def fm_depth(job, r, group: str, fkey: str, roi: np.ndarray, geo, hashes) -> np.ndarray:
    """Depth on the original grid that the method stage used for backbone row ``r``."""
    if r["backbone"] == job["main"]:
        p = Path(job["infer"]) / "frames" / group / f"{fkey}.npz"
        hashes[str(p)] = sha256_file(p)
        with np.load(p) as z:
            return ar.canvas_nearest(z["depth_z"].astype(np.float32), geo)
    if job["dataset"] == "ddad":
        p = Path(job["comparison"]) / group / f"{fkey}.npz"
        hashes[str(p)] = sha256_file(p)
        with np.load(p) as z:
            d = z["depth"].astype(np.float32)
    else:
        p = Path(job["comparison"]) / group / f"{fkey}.npy"
        hashes[str(p)] = sha256_file(p)
        d = np.load(p).astype(np.float32)
    return ar.mask_outside_roi(d, roi)


def work(job):
    ds, group, C = job["dataset"], job["group"], job["cfg"]
    E = C["evaluation"]
    cors, sup = corridors(C["geometry"])
    LP, LB = E["lidar_plane"], E["labels"]
    size = C["input"][ds]
    seed = int(C["seed"])
    hashes, gt_rows, out_rows = {}, [], []
    if ds == "ddad":
        sdir = Path(job["ddad_root"]) / "ddad_train_val" / group
        frames = {fr.sample_idx: fr for fr in scene_frames(sdir)}
        hashes[str(scene_json_path(sdir))] = sha256_file(scene_json_path(sdir))
    else:
        calib = load_kitti_calib(Path(job["kitti_root"]) / group[:10])
        intr = calib.intrinsics()
    for fkey, vrows in job["frames"].items():
        t0 = time.perf_counter()
        r0 = vrows[0]
        Hh, Ww = int(r0["height"]), int(r0["width"])
        geo = zc.crop_geometry(Ww, Hh, int(size["width"]), int(size["height"]))
        roi = ar.roi_mask(geo)
        if int(roi.sum()) != int(r0["roi_px"]):
            raise RuntimeError(f"{group}/{fkey}: ROI differs from the method stage")
        if ds == "ddad":
            fr = frames[int(fkey)]
            meta = job["frame_meta"][fkey]
            intr = {k: float(meta[k]) for k in ("fx", "fy", "cx", "cy")}
            lp = sdir / fr.lidar
            hashes[str(lp)] = sha256_file(lp)
            X = xe.ddad_lidar_to_cam(load_lidar(lp), fr.T_world_lidar, fr.T_world_cam)
            calib_plane = xc.plane_from_pitch_roll(math.radians(float(meta["cam_pitch_deg"])),
                                                   math.radians(float(meta["cam_roll_deg"])),
                                                   float(meta["cam_height_m"]))
        else:
            vp = Path(job["kitti_root"]) / group[:10] / group / "velodyne_points" / "data" / f"{fkey}.bin"
            if not vp.is_file():
                gt_rows.append({"dataset": ds, "split": r0["split"], "group": group, "frame": fkey,
                                "lidar": "no_scan"})
                for r in vrows:
                    for w in WIDTHS:
                        out_rows.append(base_row(r, w) | {"status": "no_scan"})
                continue
            hashes[str(vp)] = sha256_file(vp)
            X = xe.kitti_velo_to_cam2(load_velodyne_bin(vp), calib)
            k = E["calib_plane"]["kitti"]
            calib_plane = xc.plane_from_pitch_roll(math.radians(k["pitch_deg"]), math.radians(k["roll_deg"]),
                                                   k["height_m"])
        pl = xe.lidar_road_plane(X, calib_plane, seed, f"{group}/{fkey}", int(LP["lmeds_samples"]),
                                 tuple(LP["z_range_m"]), float(LP["half_width_m"]), float(LP["band_m"]),
                                 int(LP["min_points"]))
        plane = (pl["n"], pl["c"])
        g = {"dataset": ds, "split": r0["split"], "group": group, "frame": fkey, "lidar": "ok",
             "plane_source": pl["source"], "plane_reason": pl["reason"], "plane_n_points": pl["n_points"]}
        near = {}
        for w, cor in cors.items():
            near[w] = ap_.lidar_near_roi(X, intr, roi, plane, cor, sup)
            g[f"d_star_{w}"] = near[w]["d_star"]
            g[f"n_window_{w}"] = near[w]["n_window"]
            g[f"n_corridor_{w}"] = near[w]["n_corridor"]
        g["n_fov_roi"] = near["w15"]["n_fov"]
        depth_cache = {}
        for r in vrows:
            for w in WIDTHS:
                lab = xe.frame_labels(fnum(r[f"d_hat_{w}"]), near[w]["d_star"], float(E["d_star_max_m"]),
                                      float(LB["log_primary"]), float(LB["log_secondary"]), float(LB["diff_m"]))
                o = base_row(r, w) | {"d_star": near[w]["d_star"], "status": lab["status"],
                                      "danger": int(lab["danger"]), "danger_015": int(lab["danger_015"]),
                                      "danger_2m": int(lab["danger_2m"]), "score": lab["score"],
                                      "phantom": int(lab["phantom"]), "split_class": "", "split_f_in": ""}
                if xe.needs_split(lab["status"], lab["danger"]):
                    if r["backbone"] not in depth_cache:
                        depth_cache[r["backbone"]] = fm_depth(job, r, group, fkey, roi, geo, hashes)
                    cp = (np.array([fnum(r["plane_nx"]), fnum(r["plane_ny"]), fnum(r["plane_nz"])]),
                          fnum(r["plane_c"]))
                    Xf = xe.fm_points_at(depth_cache[r["backbone"]], near[w]["rows"], near[w]["cols"], intr,
                                         int(E["split"]["fm_window_px"]))
                    sp = xe.classify_overestimate(Xf, cp, cors[w], int(E["split"]["min_points"]))
                    o.update(split_class=sp["class"], split_f_in=sp["f_in"])
                out_rows.append(o)
        g["seconds"] = round(time.perf_counter() - t0, 4)
        gt_rows.append(g)
    return ds, f"{group}#{job['chunk']}", gt_rows, out_rows, hashes


def base_row(r, w):
    d = fnum(r[f"d_hat_{w}"])
    return {"dataset": r["dataset"], "split": r["split"], "group": r["group"], "frame": r["frame"],
            "backbone": r["backbone"], "width": w, "d_hat": d, "b_raw": math.log(d) if math.isfinite(d) else NAN,
            "corridor_plane": r["corridor_plane"]}


# ------------------------------------------------------------------------------------------- aggregation

def subsets(ds: str, bb: str, main: str):
    """Frame subsets reported per (dataset, backbone): 'all'; KITTI also 'dev' (paired with the comparison row)."""
    if ds == "kitti":
        return ["all", "dev"] if bb == main else ["dev"]
    return ["all"]


def in_subset(r, sub: str) -> bool:
    return sub == "all" or r["split"] == sub


def rate(rows, flt, col, bs):
    sel = [r for r in rows if flt(r)]
    vals = [float(r[col]) for r in sel]
    m, lo, hi = xe.cluster_bootstrap_rate(vals, [r["group"] for r in sel], int(bs["resamples"]), int(bs["seed"]))
    return {"n": len(sel), "positives": int(sum(vals)), "rate": m, "ci_lo": lo, "ci_hi": hi}


def rates(groups, C):
    E = C["evaluation"]
    bs, bins = E["bootstrap"], E["distance_bins_m"]
    out = []
    for (ds, bb, sub, w), rows in sorted(groups.items()):
        obst = lambda r: r["status"] in ("eval", "missed")  # noqa: E731
        key = {"dataset": ds, "backbone": bb, "subset": sub, "width": w}
        dang = [r for r in rows if obst(r) and int(r["danger"])]
        for lab, col in (("log>0.10", "danger"), ("log>0.15", "danger_015"), ("diff>2m", "danger_2m"),
                         ("missed", "is_missed")):
            extra = {"danger_scenes": len({r["group"] for r in dang})} if col == "danger" else {}
            out.append(key | {"row": lab} | rate(rows, obst, col, bs) | extra)
        out.append(key | {"row": "phantom"} | rate(rows, lambda r: r["status"] == "gt_empty", "phantom", bs))
        for a, b in zip(bins[:-1], bins[1:]):
            last = b == bins[-1]
            out.append(key | {"row": f"d*[{a:g},{b:g}]:log>0.10"} | rate(
                rows, lambda r, a=a, b=b, last=last: obst(r) and a <= fnum(r["d_star"]) and
                (fnum(r["d_star"]) <= b if last else fnum(r["d_star"]) < b), "danger", bs))
    return out


def split_rows(groups):
    out = []
    for (ds, bb, sub, w), rows in sorted(groups.items()):
        for gname, st in (("all_dangerous", ("eval", "missed")), ("eval_only", ("eval",)), ("missed_only", ("missed",))):
            dang = [r for r in rows if r["status"] in st and int(r["danger"])]
            cnt = Counter(r["split_class"] for r in dang)
            for c in xe.SPLIT_CLASSES:
                out.append({"dataset": ds, "backbone": bb, "subset": sub, "width": w, "group": gname, "class": c,
                            "n": cnt.get(c, 0), "share": cnt.get(c, 0) / len(dang) if dang else NAN,
                            "n_dangerous": len(dang)})
    return out


def auroc_rows(groups):
    out = []
    for (ds, bb, sub, w), rows in sorted(groups.items()):
        ev = [r for r in rows if r["status"] == "eval"]
        res = xc.within_group_auroc([fnum(r["b_raw"]) for r in ev], [bool(int(r["danger"])) for r in ev],
                                    [r["group"] for r in ev])
        out.append({"dataset": ds, "backbone": bb, "subset": sub, "width": w, "score": "b_raw", "n_eval": len(ev),
                    **res})
    return out


def crc_scenes(rows):
    """Scene list for the CRC (pool = groups with >= 1 GT obstacle frame), in group-name order."""
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    out = []
    for g in sorted(by):
        rs = by[g]
        obst = [r for r in rs if r["status"] in ("eval", "missed")]
        if not obst:
            continue
        s = [math.inf if r["status"] == "missed" else fnum(r["score"]) for r in obst]
        b = [NAN if r["status"] == "missed" else fnum(r["b_raw"]) for r in obst]
        b_all = [fnum(r["b_raw"]) for r in rs if math.isfinite(fnum(r["b_raw"]))]
        out.append(crc.Scene(g, np.array(s), np.array(b), np.array(b_all)))
    return out


def crc_rows(groups, C):
    R = C["evaluation"]["crc"]
    split_out, summ = [], []
    for (ds, bb, sub, w), rows in sorted(groups.items()):
        scenes = crc_scenes(rows)
        for st in R["settings"]:
            if ds not in st["datasets"]:
                continue
            a, k = float(st["alpha"]), int(st["k"])
            for rr in R["reject_rates"]:
                key = {"dataset": ds, "backbone": bb, "subset": sub, "width": w, "alpha": a, "k": k,
                       "reject_rate": float(rr), "pool": len(scenes)}
                if k >= len(scenes):
                    summ.append(key | {"status": "pool_too_small"})
                    continue
                res = crc.run_splits(scenes, k, a, float(rr), int(R["splits"]), int(R["seed"]))
                split_out += [key | x for x in res]
                summ.append(key | {"status": "ok"} | crc.summarize(res))
    return split_out, summ


def decisions(rate_out, pools, C, main: str):
    """Plan Section 5, computed mechanically (step 1 corridor on the main backbone, step 2 backbone)."""
    D = C["decision"]
    get = {(r["dataset"], r["backbone"], r["subset"], r["width"], r["row"]): r for r in rate_out}
    step1 = {}
    for ds in ("ddad", "kitti"):
        r = get.get((ds, main, "all", "w10", "log>0.10"))
        if r is None:
            continue
        pool = pools.get((ds, main, "all", "w10"), 0)
        ok = (r["positives"] >= D["corridor"]["min_danger_frames"]
              and r["danger_scenes"] >= D["corridor"]["min_danger_scenes"]
              and pool >= D["corridor"]["min_pool_scenes"])
        step1[ds] = {"danger_frames": r["positives"], "danger_scenes": r["danger_scenes"], "pool": pool,
                     "meets_1m_conditions": bool(ok)}
    both = len(step1) == 2 and all(v["meets_1m_conditions"] for v in step1.values())
    primary = "w10" if both else "w15"
    step2 = {ds: get[(ds, main, "all", primary, "log>0.10")]["rate"] for ds in ("ddad", "kitti")
             if (ds, main, "all", primary, "log>0.10") in get}
    go, no = D["backbone"]["go"], D["backbone"]["no_go"]
    if len(step2) < 2:
        verdict = "incomplete (smoke or one dataset)"
    elif any(v >= go for v in step2.values()):
        verdict = "keep_mapanything"
    elif all(v < no for v in step2.values()):
        verdict = "switch_to_unidepth_v2_K (then step 3)"
    else:
        verdict = "user_decision"
    return {"step1_corridor": step1, "primary_width": primary if len(step1) == 2 else "incomplete",
            "step2_rates": step2, "step2_backbone": verdict}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signals", action="append", required=True, help="completed run of run_alpha_pre_signals.py")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    inputs, jobs, sig_runs, smokes = {}, [], {}, set()
    size = int(C["method"]["chunk_frames"])
    main_bb = C["backbones"]["main"]
    for s in a.signals:
        sd = (REPO / s).resolve()
        man = completed(sd)
        scfg = load_yaml(sd / "config.yaml")
        if scfg["config_sha256"] != sha256_file(REPO / CONFIG):
            raise SystemExit(f"{sd}: signals run used a different alpha_pre config")
        if man["extra"]["signals_csv_sha256"] != sha256_file(sd / "signals_per_frame.csv"):
            raise SystemExit(f"{sd}: signals csv changed")
        ds = scfg["dataset"]
        if ds in sig_runs:
            raise SystemExit(f"two signals runs for {ds}")
        sig_runs[ds] = str(sd)
        smokes.add(bool(scfg["smoke"]))
        for f in ("manifest.json", "signals_per_frame.csv"):
            inputs[str(sd / f)] = sha256_file(sd / f)
        infer = Path(scfg["infer_run"])
        if sha256_file(infer / "manifest.json") != scfg["infer_manifest_sha256"]:
            raise SystemExit(f"{infer}: manifest changed since the signals run")
        comp = str((REPO / C["inputs"][ds]["comparison_depth"]).resolve())
        rows = read_csv(sd / "signals_per_frame.csv")
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by[r["group"]][r["frame"]].append(r)
        meta = {}
        if ds == "ddad":
            fdir = (REPO / C["inputs"]["ddad"]["frames_run"]).resolve()
            inputs[str(fdir / "frames.csv")] = sha256_file(fdir / "frames.csv")
            for r in read_csv(fdir / "frames.csv"):
                if r["role"] == "development":
                    if float(r.get("skew", 0.0) or 0.0) != 0.0:
                        raise SystemExit("non-zero skew")
                    meta.setdefault(r["scene"], {})[f"{int(r['sample_idx']):04d}"] = r
        for g in sorted(by):
            keys = sorted(by[g], key=int)
            for ci in range(0, len(keys), size):
                blk = {k: by[g][k] for k in keys[ci:ci + size]}
                jobs.append({"dataset": ds, "group": g, "chunk": ci // size, "frames": blk, "cfg": C,
                             "main": main_bb, "infer": str(infer), "comparison": comp,
                             "ddad_root": paths["e3_ddad"]["ddad_root"], "kitti_root": paths["kitti_raw_root"],
                             "frame_meta": meta.get(g, {})})
    if len(smokes) != 1:
        raise SystemExit("mixing smoke and full signals runs")
    smoke = smokes.pop()
    name = "alpha_pre_eval" + ("_smoke" if smoke else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("alpha_pre_eval")
    rc = {"stage": "alpha_pre_eval", "smoke": smoke, "signals_runs": sig_runs, "config_file": CONFIG,
          "config_sha256": sha256_file(REPO / CONFIG), "evaluation": C["evaluation"], "geometry": C["geometry"],
          "decision": C["decision"], "jobs": len(jobs), "workers": a.workers}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, gt_rows, ev_rows = "failed", [], []
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(a.workers) as ex:
            for ds, g, gr, er, hs in ex.map(work, jobs):
                gt_rows += gr
                ev_rows += er
                inputs.update(hs)
                log.info("%s %s done (%d frames)", ds, g, len(gr))
        t_frames = time.perf_counter() - t0
        gt_rows.sort(key=lambda r: (r["dataset"], r["group"], int(r["frame"])))
        ev_rows.sort(key=lambda r: (r["dataset"], r["group"], int(r["frame"]), r["backbone"], r["width"]))
        for r in ev_rows:
            r["is_missed"] = int(r["status"] == "missed")
        groups = defaultdict(list)
        for r in ev_rows:
            if r["status"] == "no_scan":
                continue
            for sub in subsets(r["dataset"], r["backbone"], main_bb):
                if in_subset(r, sub):
                    groups[(r["dataset"], r["backbone"], sub, r["width"])].append(r)
        rate_out = rates(groups, C)
        pools = {k: len(crc_scenes(v)) for k, v in groups.items()}
        crc_split, crc_summ = crc_rows(groups, C)
        summary = {"decision": decisions(rate_out, pools, C, main_bb), "pools": {"|".join(k): v for k, v in pools.items()},
                   "frames": dict(Counter(r["dataset"] for r in gt_rows)),
                   "lidar": dict(Counter(f"{r['dataset']}:{r['lidar']}" for r in gt_rows)),
                   "plane_source": dict(Counter(f"{r['dataset']}:{r.get('plane_source', '')}" for r in gt_rows)),
                   "seconds_frames": round(t_frames, 1), "seconds_total": round(time.perf_counter() - t0, 1)}
        fields_gt = ["dataset", "split", "group", "frame", "lidar", "plane_source", "plane_reason", "plane_n_points",
                     *[f"{k}_{w}" for w in WIDTHS for k in ("d_star", "n_window", "n_corridor")], "n_fov_roi",
                     "seconds"]
        write_csv(run_dir / "gt_per_frame.csv", gt_rows, fields_gt)
        write_csv(run_dir / "eval_per_frame.csv", ev_rows,
                  ["dataset", "split", "group", "frame", "backbone", "width", "d_hat", "d_star", "status", "danger",
                   "danger_015", "danger_2m", "is_missed", "score", "phantom", "b_raw", "corridor_plane",
                   "split_class", "split_f_in"])
        write_csv(run_dir / "rates.csv", rate_out,
                  ["dataset", "backbone", "subset", "width", "row", "n", "positives", "rate", "ci_lo", "ci_hi",
                   "danger_scenes"])
        write_csv(run_dir / "split.csv", split_rows(groups))
        write_csv(run_dir / "auroc.csv", auroc_rows(groups))
        write_csv(run_dir / "crc_splits.csv", crc_split)
        summ_fields = sorted({k for r in crc_summ for k in r}, key=lambda k: (k not in (
            "dataset", "backbone", "subset", "width", "alpha", "k", "reject_rate", "pool", "status"), k))
        write_csv(run_dir / "crc_summary.csv", crc_summ, summ_fields)
        (run_dir / "summary.json").write_text(json.dumps(json_safe(summary), indent=1), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["frame_list"] = {"count": len(gt_rows),
                                  "sha256": sha256_lines([f"{r['dataset']}/{r['group']}/{r['frame']}" for r in gt_rows])}
        status = "completed"
    finally:
        manifest["extra"] = {"frames": len(gt_rows), "eval_rows": len(ev_rows),
                             **({"summary_sha256": sha256_file(run_dir / "summary.json")}
                                if (run_dir / "summary.json").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
