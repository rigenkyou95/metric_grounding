"""E-A2 / E-A3 evaluation of the flow-plane estimator M4 (T8; evaluation stage).

Reads LiDAR- and OXTS-derived data (O2 per-frame plane, GT cache, OXTS speed / yaw rate /
distance); every such quantity is evaluation-side or named ``oracle_*``. Design and rules:
the experiment config (``configs/experiments/e_a2_e_a3_flow_plane.yaml``), which must be the
config the M4 run used (SHA256 checked).

- **E-A2** (any M4 run, grid or frozen): pitch / roll error against O2 per pair, the HA2
  stratum (OXTS ground speed at frame t > 2 m/s), coverage, per-date bias, breakdowns by
  speed, yaw rate and gap, and the ``|T/H|`` check against the OXTS distance.
  ``--select`` (development grid run only): applies the declared selection rule and writes
  ``selection.json``.
- **E-A3** (frozen run with E-A3 columns): depth predictions of the M4 rows and the
  descriptive rows, metrics on the held-out pixel sets, the E1 D6 rule for E-A3a (road
  anchors) and E-A3b (road anchors + static points).

Usage:
    python scripts/run_e_a2_e_a3_eval.py --m4-run outputs/<flow_plane_grid_dev> --select
    python scripts/run_e_a2_e_a3_eval.py --m4-run outputs/<flow_plane_test> [--no-e-a3]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, e_a2_per_pair.csv,
    e_a2_summary.json, [selection.json], [e_a3_per_frame.csv, e_a3_summary.json]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.oxts import (distance_from_speed, field,  # noqa: E402
                                        ground_speed, read_oxts_drive)
from metric_grounding.eval.bootstrap import cluster_bootstrap  # noqa: E402
from metric_grounding.eval.protocols import (STANDARD_EIGEN, evaluate_standard_frame,  # noqa: E402
                                             standard_eigen_mask)
from metric_grounding.geometry import flow_plane as fp  # noqa: E402
from metric_grounding.geometry.alignment import rel_from_raw  # noqa: E402
from metric_grounding.geometry.robust_fit import depth_from_fit, huber_fit  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

SPEED_MIN = 2.0
HA2_MEDIAN_MAX = 0.3
HA2_DATE_BIAS_MAX = 0.2
KILL_MEDIAN = 0.6
SEL_COVERAGE = 0.95
SEL_TIE = 0.01
SEL_MIN_T = 5
GRID_STRIDE, GRID_OFFSET = 4, 2          # flow_sea_raft_v1.yaml sparse grid
ANCHOR_RANGE = (8.0, 40.0)
O3_MIN_POINTS = 8
GTS = ("monodepth2", "camz")
GT_FILES = {"monodepth2": "monodepth2.npz", "camz": "legacy_v1.npz"}
SETS = ("all_heldout", "road_heldout")
SCALE_ROWS = ("m0", "m2", "m4_scale", "m4s_scale", "m4_p5_scale", "oracle_frame_plane_scale",
              "oracle_frame_scale")
AFFINE_ONLY = ("m4_affine", "m4s_affine", "m4_p5_affine", "oracle_frame_plane_affine",
               "oracle_frame_affine")
RULE_PAIRS = {"E-A3a": ("m4_scale", "m4_affine"), "E-A3b": ("m4s_scale", "m4s_affine")}
METRICS = ("AbsRel", "RMSE", "delta1")


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def num(s):
    if s is None or s == "":
        return float("nan")
    return float(s)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# --------------------------------------------------------------------------- E-A2
def oxts_tables(root, drives, inputs):
    """Per drive: speed (m/s), |yaw rate| (deg/s), timestamps, packet count."""
    out = {}
    for d in drives:
        frames, packets, ts = read_oxts_drive(root, d)
        p = Path(root) / d[:10] / d / "oxts" / "timestamps.txt"
        inputs[str(p)] = sha256_file(p)
        out[d] = {"speed": ground_speed(packets), "yaw": np.degrees(np.abs(field(packets, "wu"))),
                  "ts": ts, "n": len(frames)}
    return out


def e_a2_rows(m4_rows, frame_key, o2, ox, mode):
    """Join M4 rows with O2 and OXTS; adds errors and strata."""
    out = []
    for r in m4_rows:
        d, ft = r["drive"], r[frame_key]
        t = int(ft)
        gap = int(r["gap"])
        pref = "" if mode == "grid" else "m4_"
        valid = int(num(r.get(f"{pref}valid", 0)) or 0) if r.get(f"{pref}valid", "") != "" else 0
        o = o2.get((d, ft))
        X = ox[d]
        row = {"drive": d, "date": d[:10], "frame_t": ft, "gap": gap,
               "config_id": r.get("config_id", "frozen"), "valid": valid,
               "reason": r.get(f"{pref}reason", ""),
               "o2_ok": int(o is not None),
               "speed": float(X["speed"][t]) if t < X["n"] else float("nan"),
               "yaw_rate_deg_s": float(X["yaw"][t]) if t < X["n"] else float("nan")}
        if t - gap >= 0 and t < X["n"]:
            seg = slice(t - gap, t + 1)
            row["oxts_dist_m"] = float(distance_from_speed(X["speed"][seg], X["ts"][seg])[-1])
        if valid:
            row.update({"pitch_deg": num(r[f"{pref}pitch_deg"]),
                        "roll_deg": num(r[f"{pref}roll_deg"]),
                        "std_pitch_deg": num(r[f"{pref}std_pitch_deg"]),
                        "t_norm": num(r[f"{pref}t_norm"])})
        if o is not None:
            row.update({"o2_pitch_deg": o["pitch_deg"], "o2_roll_deg": o["roll_deg"],
                        "o2_H": o["H"]})
            if valid:
                row["err_pitch_deg"] = row["pitch_deg"] - o["pitch_deg"]
                row["err_roll_deg"] = row["roll_deg"] - o["roll_deg"]
        out.append(row)
    return out


def stratum(rows, min_t):
    return [r for r in rows if r["o2_ok"] and r["speed"] > SPEED_MIN and int(r["frame_t"]) >= min_t]


def a2_stats(rows, with_ci=False, bs=None):
    """Statistics of one configuration on its stratum rows (already filtered)."""
    n = len(rows)
    v = [r for r in rows if r["valid"]]
    out = {"frames": n, "valid": len(v), "coverage": len(v) / n if n else float("nan")}
    if not v:
        return out
    e = np.array([r["err_pitch_deg"] for r in v])
    er = np.array([r["err_roll_deg"] for r in v])
    out.update({"pitch_median_abs": float(np.median(np.abs(e))),
                "pitch_median": float(np.median(e)),
                "pitch_p90_abs": float(np.quantile(np.abs(e), 0.9)),
                "roll_median_abs": float(np.median(np.abs(er))),
                "roll_median": float(np.median(er))})
    dates = sorted({r["date"] for r in v})
    out["per_date"] = {}
    for dt in dates:
        ed = np.array([r["err_pitch_deg"] for r in v if r["date"] == dt])
        rd = np.array([r["err_roll_deg"] for r in v if r["date"] == dt])
        nd = sum(1 for r in rows if r["date"] == dt)
        out["per_date"][dt] = {"frames": nd, "valid": int(ed.size),
                               "pitch_median": float(np.median(ed)),
                               "pitch_median_abs": float(np.median(np.abs(ed))),
                               "roll_median": float(np.median(rd))}
    out["max_date_abs_bias"] = max(abs(x["pitch_median"]) for x in out["per_date"].values())
    # |T/H| check
    tv = [r for r in v if math.isfinite(r.get("oxts_dist_m", float("nan")))
          and r["oxts_dist_m"] > 0]
    if tv:
        dist = np.array([r["oxts_dist_m"] for r in tv])
        tn = np.array([r["t_norm"] for r in tv])
        h2 = np.array([r["o2_H"] for r in tv])
        for name, est in (("prior_1.65", tn * 1.65), ("oracle_H_O2", tn * h2)):
            lr = np.log(est / dist)
            out[f"translation_{name}"] = {"median_ratio": float(np.exp(np.median(lr))),
                                          "median_abs_log": float(np.median(np.abs(lr))),
                                          "n": int(lr.size)}
    if with_ci:
        cl = [r["drive"] for r in v]
        out["ci_pitch_median_abs"] = cluster_bootstrap(
            cl, lambda i: float(np.median(np.abs(e[i]))), bs["resamples"], bs["seed"])
        out["ci_pitch_median"] = cluster_bootstrap(
            cl, lambda i: float(np.median(e[i])), bs["resamples"], bs["seed"])
        for dt in dates:
            sel = np.array([r["date"] == dt for r in v])
            ed = e[sel]
            cld = [c for c, s in zip(cl, sel) if s]
            out["per_date"][dt]["ci_pitch_median"] = cluster_bootstrap(
                cld, lambda i, ed=ed: float(np.median(ed[i])), bs["resamples"], bs["seed"])
    return out


def breakdown(rows, key, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if r["o2_ok"] and lo <= r[key] < hi]
        v = [r for r in sub if r["valid"]]
        e = np.array([r["err_pitch_deg"] for r in v])
        out.append({"bin": [lo, hi], "frames": len(sub), "valid": len(v),
                    "pitch_median_abs": float(np.median(np.abs(e))) if v else None,
                    "pitch_median": float(np.median(e)) if v else None})
    return out


def select_config(per_cfg, grid_order):
    eligible = {c: s for c, s in per_cfg.items()
                if s["frames"] and s["coverage"] >= SEL_COVERAGE and "pitch_median_abs" in s}
    if not eligible:
        return None, "no eligible configuration"
    best = min(s["pitch_median_abs"] for s in eligible.values())
    tied = [c for c, s in eligible.items() if s["pitch_median_abs"] <= best + SEL_TIE]
    tied.sort(key=lambda c: (eligible[c]["max_date_abs_bias"], -eligible[c]["coverage"],
                             grid_order.index(c)))
    return tied[0], {"best_objective": best, "tied": tied, "eligible": len(eligible)}


# --------------------------------------------------------------------------- E-A3
def _fit_xy(x, y, affine):
    f = fp.huber_fit_capped(x, y, affine=affine, init_max_points=2000)
    return f if f is not None and f.a > 0 else None


_GT_CACHE = {}


def _gt_maps(gt_dir, drive, g):
    """GT cache of one drive and projection; keeps only the current drive in memory."""
    key = (str(gt_dir), drive, g)
    if key not in _GT_CACHE:
        for k in [k for k in _GT_CACHE if k[1] != drive]:
            del _GT_CACHE[k]
        _GT_CACHE[key] = load_sparse_maps(Path(gt_dir) / drive / GT_FILES[g])
    return _GT_CACHE[key]


def e_a3_frame(job):
    (d, ft, row, seq_dir, run_dir, gt_dir, o2row, intr, H, s_geo, clip) = job
    raw = np.load(Path(seq_dir) / d / "depth_rel" / f"{ft}.npy")
    road = np.load(Path(seq_dir) / d / "masks" / f"{ft}.npz")["road"] > 0
    fpz = np.load(Path(run_dir) / d / "fit_pixels" / f"{ft}.npz")
    fitmask = np.zeros(raw.shape, dtype=bool)
    fitmask[fpz["anchor_rows"].astype(np.int64), fpz["anchor_cols"].astype(np.int64)] = True
    fitmask[fpz["static_rows"].astype(np.int64), fpz["static_cols"].astype(np.int64)] = True
    d_rel = rel_from_raw(raw, raw_clip_min=clip).astype(np.float64)
    preds = {}
    if s_geo is not None:
        preds["m0"] = s_geo * d_rel
    if num(row.get("m2_valid")) == 1:
        preds["m2"] = num(row["m2_a"]) * d_rel
    for r in ("m4_scale", "m4s_scale", "m4_affine", "m4s_affine"):
        if num(row.get(f"{r}_valid")) == 1:
            preds[r] = depth_from_fit(raw, num(row[f"{r}_a"]), num(row[f"{r}_b"]))
    if num(row.get("m4_p5_valid")) == 1:
        a, b = num(row["m4_p5_a"]), num(row["m4_p5_b"])
        preds["m4_p5_scale"] = a * d_rel
        preds["m4_p5_affine"] = depth_from_fit(raw, a, b)
    out = {"drive": d, "date": d[:10], "frame": ft, "fit_pixels": int(fitmask.sum())}
    # oracle_frame_plane: grid road anchors with the O2 plane
    if o2row is not None:
        rows_g = np.arange(GRID_OFFSET, raw.shape[0], GRID_STRIDE)
        cols_g = np.arange(GRID_OFFSET, raw.shape[1], GRID_STRIDE)
        vv, uu = np.meshgrid(rows_g.astype(float), cols_g.astype(float), indexing="ij")
        uu, vv = uu.ravel(), vv.ravel()
        on = road[vv.astype(np.int64), uu.astype(np.int64)]
        z = fp.plane_depth(uu, vv, intr, math.radians(o2row["pitch_deg"]),
                           math.radians(o2row["roll_deg"]), o2row["H"])
        with np.errstate(invalid="ignore"):
            ok = on & np.isfinite(z) & (z >= ANCHOR_RANGE[0]) & (z <= ANCHOR_RANGE[1])
        x = 1.0 / z[ok]
        y = raw[vv[ok].astype(np.int64), uu[ok].astype(np.int64)].astype(np.float64)
        for kind, aff in (("scale", False), ("affine", True)):
            f = _fit_xy(x, y, aff)
            if f is not None:
                preds[f"oracle_frame_plane_{kind}"] = depth_from_fit(raw, f.a, f.b) \
                    if aff else f.a * d_rel
    gts = {g: _gt_maps(gt_dir, d, g).dense(ft) for g in GTS}
    # O3 (E1 definition): Huber on GT-mask road pixels, per GT
    for g in GTS:
        gt = gts[g]
        sel = standard_eigen_mask(gt, STANDARD_EIGEN) & road & np.isfinite(raw) & (raw > 0)
        x = 1.0 / gt[sel].astype(np.float64)
        y = raw[sel].astype(np.float64)
        p = {}
        for kind, aff in (("scale", False), ("affine", True)):
            f = huber_fit(x, y, affine=aff, min_points=O3_MIN_POINTS)
            if f is not None and f.a > 0:
                p[f"oracle_frame_{kind}"] = depth_from_fit(raw, f.a, f.b)
        gts[g] = (gt, p)
    for g in GTS:
        gt, p_o3 = gts[g]
        allp = dict(preds)
        allp.update(p_o3)
        base = standard_eigen_mask(gt, STANDARD_EIGEN) & ~fitmask
        for sname, smask in (("all_heldout", base), ("road_heldout", base & road)):
            gsub = np.where(smask, gt, 0).astype(gt.dtype)
            # rule pairs: pairwise intersections
            for rule, (sr, ar) in RULE_PAIRS.items():
                if sr in allp and ar in allp:
                    try:
                        rr = evaluate_standard_frame(gsub, {sr: allp[sr], ar: allp[ar]},
                                                     STANDARD_EIGEN)
                    except ValueError:
                        continue
                    for m in (sr, ar):
                        for k in METRICS:
                            out[f"{g}_{sname}_{rule}_{m}_{k}"] = rr[f"{m}_{k}"]
                        out[f"{g}_{sname}_{rule}_{m}_failed_frac"] = rr[f"{m}_failed_frac"]
                    out[f"{g}_{sname}_{rule}_pixels"] = rr["common_pixels"]
            # groups: identical pixels for every row of the group present on this frame
            for grp, names in (("scale", SCALE_ROWS), ("affine", SCALE_ROWS + AFFINE_ONLY)):
                pg = {k: allp[k] for k in names if k in allp}
                if not pg:
                    continue
                try:
                    rr = evaluate_standard_frame(gsub, pg, STANDARD_EIGEN)
                except ValueError:
                    continue
                out[f"{g}_{sname}_{grp}_rows"] = ";".join(pg)
                out[f"{g}_{sname}_{grp}_pixels"] = rr["common_pixels"]
                for k in pg:
                    for m in METRICS:
                        out[f"{g}_{sname}_{grp}_{k}_{m}"] = rr[f"{k}_{m}"]
                    out[f"{g}_{sname}_{grp}_{k}_failed_frac"] = rr[f"{k}_failed_frac"]
    return out


def rule_verdict(rows, gt, sname, rule, bs):
    sr, ar = RULE_PAIRS[rule]
    ks, ka = f"{gt}_{sname}_{rule}_{sr}_AbsRel", f"{gt}_{sname}_{rule}_{ar}_AbsRel"
    # frames with all four M4 rows scored (experiment config e_a3.frames)
    need = [f"{gt}_{sname}_{q}_{m}_AbsRel" for q, pr in RULE_PAIRS.items() for m in pr]
    v = [r for r in rows if all(k in r and r[k] != "" for k in need)]
    if not v:
        return {"frames": 0, "verdict": "no frames"}
    s = np.array([r[ks] for r in v])
    a = np.array([r[ka] for r in v])
    cl = [r["drive"] for r in v]
    imp = float((s.mean() - a.mean()) / s.mean())
    win = float(np.mean(a < s))
    if imp >= 0.10 and win >= 0.60:
        verdict = "affine needed"
    elif imp < 0.03:
        verdict = "affine not needed"
    else:
        verdict = "inconclusive"
    out = {"frames": len(v), "scale_AbsRel": float(s.mean()), "affine_AbsRel": float(a.mean()),
           "relative_improvement": imp, "affine_win_frac": win, "verdict": verdict,
           "affine_failed_frac_mean": float(np.mean([r[f"{gt}_{sname}_{rule}_{ar}_failed_frac"]
                                                    for r in v]))}
    if bs is not None:
        out["ci_relative_improvement"] = cluster_bootstrap(
            cl, lambda i: float((s[i].mean() - a[i].mean()) / s[i].mean()), bs["resamples"],
            bs["seed"])
        out["ci_win_frac"] = cluster_bootstrap(cl, lambda i: float(np.mean(a[i] < s[i])),
                                               bs["resamples"], bs["seed"])
    per_date = {}
    for dt in sorted({r["date"] for r in v}):
        sel = np.array([r["date"] == dt for r in v])
        per_date[dt] = {"frames": int(sel.sum()), "scale_AbsRel": float(s[sel].mean()),
                        "affine_AbsRel": float(a[sel].mean()),
                        "relative_improvement": float((s[sel].mean() - a[sel].mean())
                                                      / s[sel].mean()),
                        "affine_win_frac": float(np.mean(a[sel] < s[sel]))}
    out["per_date"] = per_date
    return out


def group_table(rows, gt, sname, grp):
    """Mean metrics of every row of a group on the frames where all of them were scored."""
    key = f"{gt}_{sname}_{grp}_rows"
    names = SCALE_ROWS if grp == "scale" else SCALE_ROWS + AFFINE_ONLY
    full = [r for r in rows if r.get(key) and set(r[key].split(";")) == set(names)]
    out = {"frames_all_rows": len(full)}
    for k in names:
        out[k] = {m: float(np.mean([r[f"{gt}_{sname}_{grp}_{k}_{m}"] for r in full]))
                  for m in METRICS} if full else None
    return out


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--m4-run", required=True)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--no-e-a3", action="store_true")
    ap.add_argument("--no-ci", action="store_true", help="skip bootstrap intervals (debugging)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    m4_dir = (REPO / args.m4_run).resolve()
    m4_manifest = json.loads((m4_dir / "manifest.json").read_text(encoding="utf-8"))
    if m4_manifest.get("status") != "completed":
        raise RuntimeError(f"{m4_dir} is not completed")
    m4_cfg = load_yaml(m4_dir / "config.yaml")
    cfg_path = Path(m4_cfg["experiment_config"])
    if sha256_file(cfg_path) != m4_cfg["experiment_config_sha256"]:
        raise RuntimeError("experiment config changed since the M4 run")
    cfg = load_yaml(cfg_path)
    split, mode = m4_cfg["split"], m4_cfg["mode"]
    if args.select and (mode != "grid" or split != "dev"):
        raise SystemExit("--select needs a development grid run")
    bs = cfg["statistics"]["bootstrap"]
    bs = None if args.no_ci else {"resamples": int(bs["resamples"]), "seed": int(bs["seed"])}
    name = args.name or f"e_a2_e_a3_eval_{split}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    log = logging.getLogger("e_a2_e_a3")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    o2_dir = (REPO / cfg["inputs"][split]["o2_run"]).resolve()
    gt_dir = (REPO / cfg["inputs"]["gt_cache_run"]).resolve()
    seq_dir = Path(m4_cfg["seq_inputs_run"])
    config = {"stage": "e_a2_e_a3_eval", "work_item": "T8", "split": split, "mode": mode,
              "m4_run": str(m4_dir), "m4_manifest_sha256": sha256_file(m4_dir / "manifest.json"),
              "experiment_config": str(cfg_path), "experiment_config_sha256": sha256_file(cfg_path),
              "o2_run": str(o2_dir), "gt_cache_run": str(gt_dir), "select": args.select,
              "e_a3": not args.no_e_a3 and mode == "frozen" and bool(m4_cfg.get("e_a3")),
              "paths": paths}
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=bs["seed"] if bs else None)
    status, inputs = "failed", {}
    t0 = time.perf_counter()
    try:
        drives = list(m4_cfg["drives"])
        fname = "per_pair.csv" if mode == "grid" else "per_frame.csv"
        inputs[str(m4_dir / fname)] = sha256_file(m4_dir / fname)
        m4_rows = read_csv(m4_dir / fname)
        inputs[str(o2_dir / "per_frame.csv")] = sha256_file(o2_dir / "per_frame.csv")
        o2 = {(r["drive"], r["frame"]): {"pitch_deg": num(r["pitch_deg"]),
                                          "roll_deg": num(r["roll_deg"]), "H": num(r["H"]),
                                          "eigen697": r.get("eigen697", "0")}
              for r in read_csv(o2_dir / "per_frame.csv") if r["status"] == "ok"}
        root = Path(paths["kitti_raw_root"])
        ox = oxts_tables(root, drives, inputs)
        a2 = e_a2_rows(m4_rows, "frame_t" if mode == "grid" else "frame", o2, ox, mode)
        write_csv(run_dir / "e_a2_per_pair.csv", a2)
        summary = {"split": split, "mode": mode}
        if mode == "grid":
            order = list(m4_cfg["grid_configs"])
            per_cfg = {}
            by_cfg = defaultdict(list)
            for r in a2:
                by_cfg[r["config_id"]].append(r)
            for c in order:
                per_cfg[c] = a2_stats(stratum(by_cfg[c], SEL_MIN_T))
            summary["per_config"] = per_cfg
            gap_rows = defaultdict(list)
            for r in a2:
                gap_rows[r["gap"]].append(r)
            if args.select:
                chosen, info = select_config(per_cfg, order)
                sel = {"rule": cfg["m4"]["selection_rule"], "chosen": chosen, "info": info,
                       "chosen_stats": per_cfg.get(chosen)}
                (run_dir / "selection.json").write_text(json.dumps(jsonable(sel), indent=1),
                                                        encoding="utf-8")
                log.info("selected %s: %s", chosen, info)
                if chosen:
                    ch = by_cfg[chosen]
                    gap = int(ch[0]["gap"])
                    summary["chosen_breakdowns"] = {
                        "speed": breakdown([r for r in ch if int(r["frame_t"]) >= gap], "speed",
                                           cfg["e_a2"]["breakdowns"]["speed_mps"]),
                        "yaw_rate": breakdown(stratum(ch, gap), "yaw_rate_deg_s",
                                              cfg["e_a2"]["breakdowns"]["yaw_rate_deg_s"])}
        else:
            gap = int(a2[0]["gap"])
            st = stratum(a2, gap)
            s = a2_stats(st, with_ci=bs is not None, bs=bs)
            med = s.get("pitch_median_abs", float("nan"))
            s["HA2"] = {"median_abs_ok": bool(med <= HA2_MEDIAN_MAX),
                        "date_bias_ok": bool(s.get("max_date_abs_bias", 99) <= HA2_DATE_BIAS_MAX),
                        "kill_criterion_triggered": bool(med > KILL_MEDIAN)}
            s["HA2"]["holds"] = s["HA2"]["median_abs_ok"] and s["HA2"]["date_bias_ok"]
            summary["HA2"] = s
            summary["eigen697"] = a2_stats([r for r in st if o2.get(
                (r["drive"], r["frame_t"]), {}).get("eigen697") == "1"])
            summary["breakdowns"] = {
                "speed": breakdown([r for r in a2 if int(r["frame_t"]) >= gap], "speed",
                                   cfg["e_a2"]["breakdowns"]["speed_mps"]),
                "yaw_rate": breakdown(st, "yaw_rate_deg_s",
                                      cfg["e_a2"]["breakdowns"]["yaw_rate_deg_s"])}
            log.info("HA2: %s", json.dumps(jsonable(s["HA2"])))
            log.info("median |pitch err| %.3f deg, coverage %.3f, max date bias %.3f", med,
                     s.get("coverage", float("nan")), s.get("max_date_abs_bias", float("nan")))
        (run_dir / "e_a2_summary.json").write_text(json.dumps(jsonable(summary), indent=1),
                                                   encoding="utf-8")

        if config["e_a3"]:
            H = float(cfg["camera_prior"]["H_m"])
            clip = float(cfg["camera_prior"]["raw_clip_min"])
            jobs = []
            for d in drives:
                intr = load_kitti_calib(root / d[:10]).intrinsics()
                gtf = load_sparse_maps(gt_dir / d / GT_FILES["monodepth2"])
                cand = {r["frame"]: r for r in read_csv(seq_dir / d / "candidate_per_frame.csv")}
                for g in GTS:
                    inputs[str(gt_dir / d / GT_FILES[g])] = sha256_file(gt_dir / d / GT_FILES[g])
                for r in m4_rows:
                    if r["drive"] != d or num(r.get("m4_valid")) != 1:
                        continue
                    ft = r["frame"]
                    if ft not in gtf:
                        continue
                    c = cand.get(ft)
                    s_geo = num(c["s_geo"]) if c and c["candidate_valid"] == "1" else None
                    jobs.append((d, ft, r, str(seq_dir), str(m4_dir), str(gt_dir),
                                 o2.get((d, ft)), intr, H, s_geo, clip))
            log.info("E-A3: %d frames with valid M4 and GT", len(jobs))
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                e3 = list(ex.map(e_a3_frame, jobs, chunksize=8))
            for r in e3:
                r["eigen697"] = o2.get((r["drive"], r["frame"]), {}).get("eigen697", "")
            write_csv(run_dir / "e_a3_per_frame.csv", e3)
            s3 = {"frames": len(e3), "rules": {}, "tables": {}}
            for g in GTS:
                for sname in SETS:
                    for rule in RULE_PAIRS:
                        s3["rules"][f"{g}/{sname}/{rule}"] = rule_verdict(
                            e3, g, sname, rule,
                            bs if (g == "monodepth2" and sname == "all_heldout") else None)
                    for grp in ("scale", "affine"):
                        s3["tables"][f"{g}/{sname}/{grp}"] = group_table(e3, g, sname, grp)
            e697 = [r for r in e3 if r["eigen697"] == "1"]
            s3["eigen697"] = {"frames": len(e697),
                              "rules": {rule: rule_verdict(e697, "monodepth2", "all_heldout",
                                                           rule, None) for rule in RULE_PAIRS},
                              "scale_table": group_table(e697, "monodepth2", "all_heldout",
                                                         "scale")}
            (run_dir / "e_a3_summary.json").write_text(json.dumps(jsonable(s3), indent=1),
                                                       encoding="utf-8")
            for rule in RULE_PAIRS:
                v = s3["rules"][f"monodepth2/all_heldout/{rule}"]
                log.info("%s: %s (improvement %.4f, win %.3f, %d frames)", rule,
                         v.get("verdict"), v.get("relative_improvement", float("nan")),
                         v.get("affine_win_frac", float("nan")), v.get("frames", 0))
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("evaluation failed")
        raise
    finally:
        manifest["extra"] = {"wall_s": round(time.perf_counter() - t0, 1),
                             "input_files": len(inputs)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
