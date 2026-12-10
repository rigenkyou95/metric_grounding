"""T9 evaluation stage: noise identification, development selection, frozen-run scores and the
oracle sanity check of the M5 filter (configs/experiments/t9_selfcal_dev.yaml).

Reads LiDAR- and OXTS-derived data (GT cache, O2, scale curves, OXTS distance); everything here
is evaluation side, and every oracle row is named ``oracle_*``.

Modes:
- ``--identify --meas-run M --curves-run C`` (dev): the noise constants of section
  ``identification`` -> ``identified_noise.yaml``; plus the check that the gap-1 M4 and the
  M2 fit of the measurement run equal the T8 frozen run exactly (``m4_reference_run``).
- ``--select --grid-run G --curves-run C`` (dev): every M5 and M3 candidate scored from the
  scale curves; selection rules of section ``selection_rule`` -> ``selection.json``.
- ``--frozen-run F`` (dev; test only in T10): exact scores (no curves) of M2, M3 and M5 on
  identical pixels, pitch / roll against O2, uncertainty coverage and NEES, temporal metrics;
  with ``--curves-run`` also the curve-vs-exact check.
- ``--oracle-sanity --meas-run M --method-config P`` (dev): ``oracle_m5_o2_exact`` and
  ``oracle_m5_o2`` of section ``oracle_sanity``, scored exactly.

Usage (repository root, mg-repro): see docs/blueprint_a_t9_results.md.

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json, and the mode's files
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
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.oxts import distance_from_speed, ground_speed, read_oxts_drive  # noqa: E402
from metric_grounding.eval.bootstrap import cluster_bootstrap, ols_slope  # noqa: E402
from metric_grounding.eval.protocols import (STANDARD_EIGEN, evaluate_standard_frame,  # noqa: E402
                                             standard_eigen_mask)
from metric_grounding.geometry.alignment import rel_from_raw  # noqa: E402
from metric_grounding.geometry.plane import normal_from_pitch_roll  # noqa: E402
from metric_grounding.selfcal.measurements import (DeltaTable, RoadMeasurement,  # noqa: E402
                                                   RoadNoise, state_from_road)
from metric_grounding.selfcal.runner import M5Config, run_drive  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

import run_selfcal as rs  # noqa: E402

MAD = 1.4826
METRICS = ("AbsRel", "RMSE", "delta1")
TIE = 0.0005
COV_LO, COV_HI = 0.85, 0.99


# --------------------------------------------------------------------------- helpers
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def num(s):
    return float("nan") if s is None or s == "" else float(s)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def rstd(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(MAD * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def demean_by(values, groups):
    v = np.asarray(values, dtype=np.float64)
    out = np.full_like(v, np.nan)
    g = np.asarray(groups)
    for k in np.unique(g):
        s = (g == k) & np.isfinite(v)
        if s.any():
            out[s] = v[s] - np.median(v[s])
    return out


def load_o2(o2_dir):
    return {(r["drive"], r["frame"]): {"pitch": math.radians(num(r["pitch_deg"])),
                                       "roll": math.radians(num(r["roll_deg"])), "H": num(r["H"]),
                                       "eigen697": r.get("eigen697", "0")}
            for r in read_csv(o2_dir / "per_frame.csv") if r["status"] == "ok"}


class Curves:
    """Scale curves of one run (scripts/make_scale_curves.py)."""

    def __init__(self, run_dir: Path, drives):
        self.dir = run_dir
        self.data = {}
        for d in drives:
            with np.load(run_dir / f"{d}.npz", allow_pickle=False) as z:
                self.data[d] = {"frames": [str(f) for f in z["frames"]], "center": z["center"],
                                "u": z["u"], "curves": z["curves"],
                                "sets": [str(s) for s in z["sets"]],
                                "metrics": [str(m) for m in z["metrics"]]}
                self.data[d]["index"] = {f: i for i, f in enumerate(self.data[d]["frames"])}
        self.oracle = {(r["drive"], r["frame"]): r for r in read_csv(run_dir / "per_frame.csv")
                       if r.get("status") == "ok"}

    def frames(self, d):
        return self.data[d]["frames"]

    def l_oracle(self, d, f):
        r = self.oracle.get((d, f))
        return math.log(num(r["oracle_all_median"])) if r else float("nan")

    def value(self, d, idx, l, set_name="all", metric="AbsRel"):
        """Curve values at log scales ``l`` for curve rows ``idx``; returns (values, clamped)."""
        D = self.data[d]
        si, mi = D["sets"].index(set_name), D["metrics"].index(metric)
        u = np.asarray(l, dtype=np.float64) - np.log(D["center"][idx])
        u0, du = float(D["u"][0]), float(D["u"][1] - D["u"][0])
        n = len(D["u"])
        clamped = (u < D["u"][0]) | (u > D["u"][-1])
        pos = np.clip((u - u0) / du, 0, n - 1)
        i0 = np.minimum(np.floor(pos).astype(np.int64), n - 2)
        w = pos - i0
        c = D["curves"][idx, si, mi, :].astype(np.float64)
        rows = np.arange(len(idx))
        return (1 - w) * c[rows, i0] + w * c[rows, i0 + 1], clamped


# --------------------------------------------------------------------------- identify
def identify(cfg, meas_dir, curves, o2, drives, H, ref_dir, log):
    res = {"per_quantity_n": {}}
    acc = defaultdict(list)
    grp = defaultdict(list)
    dts = []
    logH = []
    for d in drives:
        M = rs.load_measurements(meas_dir, d)
        frames = [str(f) for f in M["frames"]]
        hd = [o2[(d, f)]["H"] for f in frames if (d, f) in o2]
        if hd:
            logH.append(math.log(float(np.median(hd)) / H))
        lO = np.array([curves.l_oracle(d, f) for f in frames])
        po = np.array([o2[(d, f)]["pitch"] if (d, f) in o2 else np.nan for f in frames])
        ro = np.array([o2[(d, f)]["roll"] if (d, f) in o2 else np.nan for f in frames])
        x2 = np.full((len(frames), 3), np.nan)
        for i in range(len(frames)):
            if int(M["road_valid"][i]):
                x2[i] = state_from_road(M["c"][i], H)
        v4 = M["m4_g1_valid"].astype(bool)
        p4 = np.where(v4, M["m4_g1_pitch_rad"], np.nan)
        r4 = np.where(v4, M["m4_g1_roll_rad"], np.nan)
        ok = np.isfinite(po) & np.isfinite(lO)
        for name, val in (("s_l", x2[:, 0] - lO), ("s_phi_r", x2[:, 1] - po),
                          ("s_psi_r", x2[:, 2] - ro), ("s_phi_f", p4 - po), ("s_psi_f", r4 - ro)):
            s = ok & np.isfinite(val)
            acc[name] += list(val[s])
            grp[name] += [d] * int(s.sum())
        # P8 against oracle differences; process noise from oracle differences
        lg = M["p8_log_gamma"]
        for i in range(1, len(frames)):
            dts.append(float(M["dt"][i]))
            if np.isfinite(lO[i]) and np.isfinite(lO[i - 1]):
                acc["dl_O"].append(lO[i] - lO[i - 1])
                if int(M["p8_valid"][i]):
                    z, _ = DeltaTable(lg, M["p8_median"][i], M["p8_mad"][i], 0).at(lO[i - 1])
                    acc["s_delta"].append(z - (lO[i] - lO[i - 1]))
            if np.isfinite(po[i]) and np.isfinite(po[i - 1]):
                acc["dphi_O2"].append(po[i] - po[i - 1])
                acc["dpsi_O2"].append(ro[i] - ro[i - 1])
    noise = {"H_m": H}
    for name in ("s_l", "s_phi_r", "s_psi_r", "s_phi_f", "s_psi_f"):
        dm = demean_by(acc[name], grp[name])
        noise[name] = rstd(dm)
        res["per_quantity_n"][name] = int(np.isfinite(dm).sum())
        res[f"{name}_raw_median"] = float(np.median(acc[name]))
        res[f"{name}_raw_rstd"] = rstd(acc[name])
    noise["s_delta"] = rstd(acc["s_delta"])
    res["per_quantity_n"]["s_delta"] = len(acc["s_delta"])
    res["s_delta_median_bias"] = float(np.median(acc["s_delta"]))
    dt_med = float(np.median(dts))
    res["dt_median_s"] = dt_med
    for name, key in (("q_l", "dl_O"), ("q_phi", "dphi_O2"), ("q_psi", "dpsi_O2")):
        noise[name] = rstd(acc[key]) ** 2 / dt_med
        res["per_quantity_n"][name] = len(acc[key])
    noise["s_logH"] = float(math.sqrt(np.mean(np.square(logH))))
    res["logH_per_drive"] = logH
    res["noise"] = noise
    # equality with the T8 frozen run (gap-1 M4, M2 fit)
    ref = {(r["drive"], r["frame"]): r for r in read_csv(ref_dir / "per_frame.csv")}
    mine = read_csv(meas_dir / "per_frame.csv")
    mism = defaultdict(int)
    n = 0
    for r in mine:
        a = ref.get((r["drive"], r["frame"]))
        if a is None:
            mism["missing_in_reference"] += 1
            continue
        n += 1
        if (r.get("m4_g1_valid") or "0") != (a.get("m4_valid") or "0"):
            mism["m4_valid"] += 1
        if r.get("m4_g1_reason", "") != a.get("m4_reason", ""):
            mism["m4_reason"] += 1
        for k_m, k_a in (("m4_g1_pitch_deg", "m4_pitch_deg"), ("m4_g1_roll_deg", "m4_roll_deg"),
                         ("m2_a", "m2_a"), ("road_valid", "m2_valid")):
            if (r.get(k_m) or "") != (a.get(k_a) or ""):
                mism[k_m] += 1
    res["t8_equality"] = {"frames_compared": n, "mismatches": dict(mism),
                          "passed": n == len(mine) and not mism}
    log.info("T8 equality: %s", res["t8_equality"])
    return res


# --------------------------------------------------------------------------- select
def load_grid(grid_dir, cid, drives):
    with np.load(grid_dir / "grid" / f"{cid}.npz", allow_pickle=False) as z:
        return {d: {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(d + "/")}
                for d in drives}


def score_candidate(G, curves, o2, drives, eval_frames):
    """Mean curve metrics on ``eval_frames`` (dict drive -> list of frame indices into G)."""
    vals = defaultdict(list)
    clusters, dates = [], []
    clamped = 0
    for d in drives:
        A = G[d]
        idx_g = eval_frames[d]
        if not idx_g:
            continue
        frames = [str(A["frames"][i]) for i in idx_g]
        cidx = np.array([curves.data[d]["index"][f] for f in frames])
        l = A["l"][idx_g]
        for s in ("all", "road"):
            for m in METRICS:
                v, cl = curves.value(d, cidx, l, s, m)
                vals[f"{s}_{m}"] += list(v)
                if s == "all" and m == "AbsRel":
                    clamped += int(cl.sum())
        clusters += [d] * len(idx_g)
        dates += [d[:10]] * len(idx_g)
        lO = np.array([curves.l_oracle(d, f) for f in frames])
        vals["err_l"] += list(l - lO)
        if "std_l_total" in A:
            vals["std_l_total"] += list(A["std_l_total"][idx_g])
        po = np.array([o2[(d, f)]["pitch"] if (d, f) in o2 else np.nan for f in frames])
        ro = np.array([o2[(d, f)]["roll"] if (d, f) in o2 else np.nan for f in frames])
        vals["err_pitch"] += list(A["pitch"][idx_g] - po)
        vals["err_roll"] += list(A["roll"][idx_g] - ro)
        if "std_pitch" in A:
            vals["std_pitch"] += list(A["std_pitch"][idx_g])
        # jitter over all consecutive initialized frames of the drive
        ini = A["initialized"].astype(bool)
        dl = np.diff(A["l"])[ini[1:] & ini[:-1]]
        vals["abs_dl"] += list(np.abs(dl))
    out = {"frames": len(clusters), "clamped": clamped}
    for k, v in vals.items():
        vals[k] = np.asarray(v, dtype=np.float64)
    for s in ("all", "road"):
        for m in METRICS:
            out[f"{s}_{m}"] = float(np.mean(vals[f"{s}_{m}"]))
    out["jitter"] = float(np.median(vals["abs_dl"])) if len(vals["abs_dl"]) else float("nan")
    e = vals["err_pitch"]
    ok = np.isfinite(e)
    out["pitch_median_abs_deg"] = math.degrees(float(np.median(np.abs(e[ok]))))
    out["roll_median_abs_deg"] = math.degrees(float(np.median(np.abs(vals["err_roll"][ok]))))
    out["l_median_abs"] = float(np.nanmedian(np.abs(vals["err_l"])))
    if "std_l_total" in vals and len(vals["std_l_total"]):
        el, sl = vals["err_l"], vals["std_l_total"]
        okl = np.isfinite(el)
        out["cov2_l"] = float(np.mean(np.abs(el[okl]) <= 2 * sl[okl]))
        out["cov1_l"] = float(np.mean(np.abs(el[okl]) <= sl[okl]))
        sp = vals["std_pitch"]
        out["cov2_pitch"] = float(np.mean(np.abs(e[ok]) <= 2 * sp[ok]))
        out["cov1_pitch"] = float(np.mean(np.abs(e[ok]) <= sp[ok]))
    per_date = {}
    da = np.array(dates)
    for dt in sorted(set(dates)):
        s = da == dt
        per_date[dt] = {"frames": int(s.sum()), "all_AbsRel": float(np.mean(vals["all_AbsRel"][s])),
                        "pitch_median_deg": math.degrees(float(np.nanmedian(e[s])))}
    out["per_date"] = per_date
    out["_clusters"] = clusters
    out["_all_AbsRel"] = vals["all_AbsRel"]
    return out


def select_m5(scores, order):
    elig = [c for c in order if COV_LO <= scores[c]["cov2_l"] <= COV_HI
            and COV_LO <= scores[c]["cov2_pitch"] <= COV_HI]
    fallback = not elig
    pool = elig if elig else list(order)
    best = min(scores[c]["all_AbsRel"] for c in pool)
    tied = [c for c in pool if scores[c]["all_AbsRel"] <= best + TIE]
    tied.sort(key=lambda c: (scores[c]["jitter"], order.index(c)))
    return tied[0], {"eligible": len(elig), "fallback_no_eligible": fallback, "best": best,
                     "tied": tied}


def select_m3(scores, order):
    best = min(scores[c]["all_AbsRel"] for c in order)
    tied = [c for c in order if scores[c]["all_AbsRel"] <= best + TIE]
    tied.sort(key=lambda c: (scores[c]["jitter"], order.index(c)))
    return tied[0], {"best": best, "tied": tied}


# --------------------------------------------------------------------------- exact scoring
_GT = {}


def _gt(gt_dir, d):
    if d not in _GT:
        _GT.clear()
        _GT[d] = load_sparse_maps(Path(gt_dir) / d / "monodepth2.npz")
    return _GT[d]


def exact_frame(job):
    d, f, gammas, seq_dir, gt_dir, clip = job
    gtm = _gt(gt_dir, d)
    if f not in gtm:
        return None
    gt = gtm.dense(f)
    raw = np.load(Path(seq_dir) / d / "depth_rel" / f"{f}.npy")
    road = np.load(Path(seq_dir) / d / "masks" / f"{f}.npz")["road"] > 0
    d_rel = rel_from_raw(raw, clip).astype(np.float64)
    base = standard_eigen_mask(gt, STANDARD_EIGEN) & np.isfinite(raw) & (raw > 0)
    out = {"drive": d, "date": d[:10], "frame": f}
    if base.sum() >= STANDARD_EIGEN.min_valid_pixels:
        out["oracle_all_median"] = float(np.median(gt[base] / d_rel[base]))
    preds = {k: g * d_rel for k, g in gammas.items()}
    for sname, m in (("all", base), ("road", base & road)):
        gsub = np.where(m, gt, 0).astype(gt.dtype)
        try:
            r = evaluate_standard_frame(gsub, preds, STANDARD_EIGEN)
        except ValueError:
            continue
        out[f"{sname}_pixels"] = r["common_pixels"]
        for k in preds:
            for mt in METRICS:
                out[f"{sname}_{k}_{mt}"] = r[f"{k}_{mt}"]
    return out


def exact_scores(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return [r for r in ex.map(exact_frame, jobs, chunksize=16) if r is not None]


def summarize_exact(rows, methods, bs, extra=None):
    out = {}
    for sname in ("all", "road"):
        full = [r for r in rows if all(f"{sname}_{m}_AbsRel" in r for m in methods)]
        tab = {"frames": len(full)}
        cl = [r["drive"] for r in full]
        for m in methods:
            tab[m] = {mt: float(np.mean([r[f"{sname}_{m}_{mt}"] for r in full])) for mt in METRICS}
        if bs and full and sname == "all":
            for m in methods:
                v = np.array([r[f"all_{m}_AbsRel"] for r in full])
                tab[m]["ci_AbsRel"] = cluster_bootstrap(cl, lambda i, v=v: float(np.mean(v[i])),
                                                        bs["resamples"], bs["seed"])
            for a, b in (("m5", "m2"), ("m5", "m3"), ("m3", "m2")):
                if a in methods and b in methods:
                    va = np.array([r[f"all_{a}_AbsRel"] for r in full])
                    vb = np.array([r[f"all_{b}_AbsRel"] for r in full])
                    tab[f"diff_{a}_minus_{b}"] = cluster_bootstrap(
                        cl, lambda i, va=va, vb=vb: float(np.mean(va[i] - vb[i])),
                        bs["resamples"], bs["seed"])
        per_date = {}
        for dt in sorted({r["date"] for r in full}):
            sub = [r for r in full if r["date"] == dt]
            per_date[dt] = {"frames": len(sub), **{m: float(np.mean([r[f"{sname}_{m}_AbsRel"]
                                                                     for r in sub]))
                                                   for m in methods}}
        tab["per_date_AbsRel"] = per_date
        out[sname] = tab
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------- temporal / geometry
def geometry_and_temporal(per_method, o2, oxts, bs):
    """per_method: method -> drive -> dict of arrays (frames, initialized, l, pitch, roll, std*,
    l_O). Returns descriptive statistics."""
    out = {}
    for m, D in per_method.items():
        st = defaultdict(list)
        cl = []
        drift = {}
        for d, A in D.items():
            ini = A["initialized"].astype(bool)
            frames = A["frames"]
            po = np.array([o2[(d, f)]["pitch"] if (d, f) in o2 else np.nan for f in frames])
            ro = np.array([o2[(d, f)]["roll"] if (d, f) in o2 else np.nan for f in frames])
            ep, er = A["pitch"] - po, A["roll"] - ro
            ok = ini & np.isfinite(ep)
            st["ep"] += list(ep[ok])
            st["er"] += list(er[ok])
            cl += [d] * int(ok.sum())
            st["date"] += [d[:10]] * int(ok.sum())
            lr = A["l_O"] - A["l"]          # log rho = log(oracle / gamma)
            okr = ini & np.isfinite(lr)
            st["abs_log_rho"] += list(np.abs(lr[okr]))
            st["dl"] += list(np.abs(np.diff(A["l"])[ini[1:] & ini[:-1]]))
            st["coverage_output"] += list(ini)
            if "std_l_total" in A:
                st["cov1_l"] += list(np.abs(lr[okr]) <= A["std_l_total"][okr])
                st["cov2_l"] += list(np.abs(lr[okr]) <= 2 * A["std_l_total"][okr])
                st["cov1_p"] += list(np.abs(ep[ok]) <= A["std_pitch"][ok])
                st["cov2_p"] += list(np.abs(ep[ok]) <= 2 * A["std_pitch"][ok])
                e3 = np.stack([lr, ep, er], axis=1)[ok & okr]
                for j, i in enumerate(np.nonzero(ok & okr)[0]):
                    P = np.array([[A["std_l_total"][i] ** 2, A["P_l_phi"][i], A["P_l_psi"][i]],
                                  [A["P_l_phi"][i], A["std_pitch"][i] ** 2, A["P_phi_psi"][i]],
                                  [A["P_l_psi"][i], A["P_phi_psi"][i], A["std_roll"][i] ** 2]])
                    st["nees"].append(float(e3[j] @ np.linalg.solve(P, e3[j])))
                gaps = 0
                longest = 0
                for i in range(len(frames)):
                    if ini[i] and not A["any_update"][i]:
                        gaps += 1
                        longest = max(longest, gaps)
                    else:
                        gaps = 0
                st["longest_no_update"].append(longest)
            if d in oxts:
                dist = oxts[d]
                s = okr[:len(dist)]
                if s.sum() > 10:
                    drift[d] = 1000.0 * ols_slope(dist[s], lr[:len(dist)][s])
        ep = np.array(st["ep"])
        r = {"frames_with_O2": len(ep),
             "pitch_median_deg": math.degrees(float(np.median(ep))) if len(ep) else None,
             "pitch_median_abs_deg": math.degrees(float(np.median(np.abs(ep)))) if len(ep) else None,
             "roll_median_deg": math.degrees(float(np.median(st["er"]))) if len(ep) else None,
             "roll_median_abs_deg": math.degrees(float(np.median(np.abs(st["er"])))) if len(ep) else None,
             "median_abs_log_rho": float(np.median(st["abs_log_rho"])),
             "jitter_median_abs_dl": float(np.median(st["dl"])),
             "output_coverage": float(np.mean(st["coverage_output"])),
             "drift_slope_log_rho_per_km": drift}
        dates = np.array(st["date"])
        r["pitch_median_deg_per_date"] = {dt: math.degrees(float(np.median(ep[dates == dt])))
                                          for dt in sorted(set(st["date"]))}
        if st["cov2_l"]:
            r.update({"cov1_l": float(np.mean(st["cov1_l"])), "cov2_l": float(np.mean(st["cov2_l"])),
                      "cov1_pitch": float(np.mean(st["cov1_p"])),
                      "cov2_pitch": float(np.mean(st["cov2_p"])),
                      "mean_nees_3d": float(np.mean(st["nees"])),
                      "longest_predict_only_stretch": int(max(st["longest_no_update"]))})
        if bs and len(ep):
            r["ci_pitch_median_abs_deg"] = cluster_bootstrap(
                cl, lambda i: math.degrees(float(np.median(np.abs(ep[i])))), bs["resamples"],
                bs["seed"])
        out[m] = r
    return out


def oxts_distance(root, drives, inputs):
    out = {}
    for d in drives:
        _, packets, ts = read_oxts_drive(root, d)
        p = Path(root) / d[:10] / d / "oxts" / "timestamps.txt"
        inputs[str(p)] = sha256_file(p)
        out[d] = distance_from_speed(ground_speed(packets), ts)
    return out


def frozen_arrays(rows, method, oracle_l):
    """drive -> arrays for one method of a frozen per_frame.csv."""
    by = defaultdict(list)
    for r in rows:
        if r["method"] == method:
            by[r["drive"]].append(r)
    out = {}
    for d, rr in by.items():
        A = {"frames": [r["frame"] for r in rr],
             "initialized": np.array([int(r["initialized"]) for r in rr], np.int8)}
        for k_out, k_in, conv in (("l", "l", 1), ("pitch", "pitch_deg", math.pi / 180),
                                  ("roll", "roll_deg", math.pi / 180),
                                  ("std_l_total", "std_l_total", 1),
                                  ("std_pitch", "std_pitch_deg", math.pi / 180),
                                  ("std_roll", "std_roll_deg", math.pi / 180),
                                  ("P_l_phi", "P_l_phi", 1), ("P_l_psi", "P_l_psi", 1),
                                  ("P_phi_psi", "P_phi_psi", 1)):
            if k_in in rr[0] or any(k_in in r for r in rr):
                A[k_out] = np.array([num(r.get(k_in)) * conv for r in rr])
        if "std_l_total" in A and np.all(np.isnan(A["std_l_total"])):
            for k in ("std_l_total", "std_pitch", "std_roll", "P_l_phi", "P_l_psi", "P_phi_psi"):
                A.pop(k, None)
        if method == "m5":
            A["any_update"] = np.array([bool(r.get("accepted")) for r in rr])
        A["l_O"] = np.array([oracle_l.get((d, f), np.nan) for f in A["frames"]])
        out[d] = A
    return out


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/experiments/t9_selfcal_dev.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--identify", action="store_true")
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--frozen-run", default=None)
    mode.add_argument("--oracle-sanity", action="store_true")
    ap.add_argument("--meas-run", default=None)
    ap.add_argument("--curves-run", default=None)
    ap.add_argument("--grid-run", default=None)
    ap.add_argument("--method-config", default=None)
    ap.add_argument("--no-ci", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    H = float(cfg["camera_prior"]["H_m"])
    clip = float(cfg["camera_prior"]["raw_clip_min"])
    bsc = cfg["statistics"]["bootstrap"]
    bs = None if args.no_ci else {"resamples": int(bsc["resamples"]), "seed": int(bsc["seed"])}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("selfcal_eval")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    config = {"stage": "selfcal_eval", "work_item": "T9", "experiment_config": str(cfg_path),
              "experiment_config_sha256": sha256_file(cfg_path), "args": vars(args), "paths": paths}
    inputs = {}

    def run_input(key, path):
        p = (REPO / path).resolve()
        m = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            raise RuntimeError(f"{p} is not completed")
        config[f"{key}"] = str(p)
        config[f"{key}_manifest_sha256"] = sha256_file(p / "manifest.json")
        return p

    manifest = None
    status = "failed"
    t0 = time.perf_counter()
    try:
        if args.identify or args.select or args.oracle_sanity:
            split = "dev"
        else:
            split = load_yaml(Path(args.frozen_run) / "config.yaml")["split"]
        config["split"] = split
        if split != "dev":
            raise SystemExit("T9 evaluates development drives only (test scoring is T10)")
        o2_dir = run_input("o2_run", cfg["inputs"]["dev"]["o2_run"])
        inputs[str(o2_dir / "per_frame.csv")] = sha256_file(o2_dir / "per_frame.csv")
        o2 = load_o2(o2_dir)
        dump_yaml(config, run_dir / "config.yaml")
        manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                                  checkpoints={}, seed=bs["seed"] if bs else None)
        if args.identify:
            meas = run_input("meas_run", args.meas_run)
            cur = run_input("curves_run", args.curves_run)
            drives = load_yaml(meas / "config.yaml")["drives"]
            curves = Curves(cur, drives)
            ref = (REPO / cfg["inputs"]["dev"]["m4_reference_run"]).resolve()
            res = identify(cfg, meas, curves, o2, drives, H, ref, log)
            (run_dir / "identification.json").write_text(json.dumps(jsonable(res), indent=1),
                                                         encoding="utf-8")
            dump_yaml({"source": {"identification_run": str(run_dir), "meas_run": str(meas),
                                  "curves_run": str(cur)},
                       "noise": res["noise"]}, run_dir / "identified_noise.yaml")
            log.info("noise: %s", json.dumps(jsonable(res["noise"])))
        elif args.select:
            grid = run_input("grid_run", args.grid_run)
            cur = run_input("curves_run", args.curves_run)
            gcfg = load_yaml(grid / "config.yaml")
            drives = gcfg["drives"]
            curves = Curves(cur, drives)
            cands = gcfg["candidates"]
            fam = {"m5": [c for c in cands if c.startswith("m5_")],
                   "m3": [c for c in cands if c.startswith("m3_")]}
            sel = {}
            all_scores = []
            for fname, order in fam.items():
                grids = {c: load_grid(grid, c, drives) for c in order}
                ev = {}
                for d in drives:
                    any_g = grids[order[0]][d]
                    fr = [str(f) for f in any_g["frames"]]
                    ini = np.all(np.stack([grids[c][d]["initialized"].astype(bool) for c in order]),
                                 axis=0)
                    ev[d] = [i for i, f in enumerate(fr) if ini[i] and f in curves.data[d]["index"]]
                scores = {c: score_candidate(grids[c], curves, o2, drives, ev) for c in order}
                if fname == "m5":
                    chosen, info = select_m5(scores, order)
                else:
                    chosen, info = select_m3(scores, order)
                sel[fname] = {"chosen": chosen, "info": info,
                              "chosen_scores": {k: v for k, v in scores[chosen].items()
                                                if not k.startswith("_")}}
                for c in order:
                    row = {"family": fname, "candidate": c}
                    row.update({k: v for k, v in scores[c].items()
                                if not k.startswith("_") and k != "per_date"})
                    all_scores.append(row)
                log.info("%s selected %s: %s", fname, chosen, json.dumps(jsonable(info))[:400])
            # M2 = M3 with alpha 1 (reported beside)
            sel["m2_reference"] = next(r for r in all_scores if r["candidate"] == "m3_ema_a1.0")
            write_csv(run_dir / "candidates.csv", all_scores)
            (run_dir / "selection.json").write_text(json.dumps(jsonable(sel), indent=1),
                                                    encoding="utf-8")
        elif args.frozen_run:
            fr_dir = run_input("frozen_run", args.frozen_run)
            fcfg = load_yaml(fr_dir / "config.yaml")
            drives = fcfg["drives"]
            meas_cfg = load_yaml(Path(fcfg["meas_run"]) / "config.yaml")
            seq_dir = Path(meas_cfg["seq_inputs_run"])
            gt_dir = (REPO / cfg["inputs"]["gt_cache_run"]).resolve()
            rows = read_csv(fr_dir / "per_frame.csv")
            inputs[str(fr_dir / "per_frame.csv")] = sha256_file(fr_dir / "per_frame.csv")
            by_frame = defaultdict(dict)
            for r in rows:
                if r["initialized"] == "1":
                    by_frame[(r["drive"], r["frame"])][r["method"]] = num(r["gamma"])
            jobs = [(d, f, g, str(seq_dir), str(gt_dir), clip) for (d, f), g in by_frame.items()]
            log.info("exact scoring of %d frames", len(jobs))
            ex_rows = exact_scores(jobs, args.workers)
            write_csv(run_dir / "per_frame_metrics.csv", ex_rows)
            methods = ("m2", "m3", "m5")
            summ = summarize_exact(ex_rows, methods, bs)
            oracle_l = {(r["drive"], r["frame"]): math.log(r["oracle_all_median"])
                        for r in ex_rows if "oracle_all_median" in r}
            ox = oxts_distance(Path(paths["kitti_raw_root"]), drives, inputs)
            per_method = {m: frozen_arrays(rows, m, oracle_l) for m in methods}
            summ["geometry_temporal"] = geometry_and_temporal(per_method, o2, ox, bs)
            if args.curves_run:
                cur = run_input("curves_run", args.curves_run)
                curves = Curves(cur, drives)
                diffs = []
                for r in ex_rows:
                    d, f = r["drive"], r["frame"]
                    if f not in curves.data[d]["index"] or "all_m5_AbsRel" not in r:
                        continue
                    i = curves.data[d]["index"][f]
                    v, _ = curves.value(d, np.array([i]), [math.log(by_frame[(d, f)]["m5"])])
                    diffs.append(abs(float(v[0]) - r["all_m5_AbsRel"]))
                summ["curve_vs_exact"] = {"frames": len(diffs),
                                          "max_abs_diff_AbsRel": float(max(diffs)) if diffs else None,
                                          "mean_abs_diff_AbsRel": float(np.mean(diffs)) if diffs else None}
            (run_dir / "summary.json").write_text(json.dumps(jsonable(summ), indent=1),
                                                  encoding="utf-8")
            log.info("all-pixel AbsRel: %s", {m: summ["all"][m]["AbsRel"] for m in methods})
        else:   # oracle sanity
            meas = run_input("meas_run", args.meas_run)
            mpath = (REPO / args.method_config).resolve()
            mcfg = load_yaml(mpath)
            config_m = M5Config.from_dict(mcfg["m5"])
            drives = load_yaml(meas / "config.yaml")["drives"]
            meas_cfg = load_yaml(meas / "config.yaml")
            seq_dir = Path(meas_cfg["seq_inputs_run"])
            gt_dir = (REPO / cfg["inputs"]["gt_cache_run"]).resolve()
            tiny = math.radians(1e-6)
            q_mult = float(cfg["oracle_sanity"].get("exact_q_multiplier", 1e6))  # v1: 1e6
            exact_cfg = M5Config(height=H, q=tuple(q_mult * q for q in config_m.q),
                                 road_noise=config_m.road_noise, flow_noise=(tiny, tiny),
                                 kappa_f=0.0, flow_gaps=(1,), temporal=False,
                                 s_logH=config_m.s_logH, p_gate=config_m.p_gate,
                                 p_huber=config_m.p_huber, max_iter=50, tol=1e-12)
            approx_cfg = M5Config(height=H, q=config_m.q, road_noise=config_m.road_noise,
                                  flow_noise=(tiny, tiny), kappa_f=0.0, flow_gaps=(1,),
                                  temporal=config_m.temporal, s_delta=config_m.s_delta,
                                  s_logH=config_m.s_logH, p_gate=config_m.p_gate,
                                  p_huber=config_m.p_huber, max_iter=config_m.max_iter,
                                  tol=config_m.tol)
            config["oracle_exact_config"] = exact_cfg.__dict__
            config["oracle_approx_config"] = approx_cfg.__dict__
            jobs, rel_err, n_exact = [], [], 0
            geo = []
            for d in drives:
                M = rs.load_measurements(meas, d)
                frames = [str(f) for f in M["frames"]]
                okf = np.array([(d, f) in o2 for f in frames])
                ov = {"valid": okf.astype(np.int8),
                      "pitch_rad": np.array([o2[(d, f)]["pitch"] if (d, f) in o2 else np.nan
                                             for f in frames]),
                      "roll_rad": np.array([o2[(d, f)]["roll"] if (d, f) in o2 else np.nan
                                            for f in frames]),
                      "std_pitch_rad": np.zeros(len(frames)), "std_roll_rad": np.zeros(len(frames))}
                hts = [o2[(d, f)]["H"] if (d, f) in o2 else H for f in frames]
                fin = rs.frame_inputs(M, (1,), heights=hts, flow_override={1: ov})
                ex_out = run_drive(fin, exact_cfg)
                ap_out = run_drive(fin, approx_cfg)
                for i, f in enumerate(frames):
                    if not okf[i] or not int(M["road_valid"][i]) or not ex_out[i].initialized:
                        continue
                    n = normal_from_pitch_roll(ov["pitch_rad"][i], ov["roll_rad"][i])
                    R = RoadMeasurement(M["c"][i], M["cov_c"][i], hts[i],
                                        RoadNoise(*config_m.road_noise), 3).R
                    Ri = np.linalg.inv(R)
                    gam = hts[i] * float(n @ Ri @ M["c"][i]) / float(n @ Ri @ n)
                    if i > 0 and ex_out[i - 1].initialized:
                        rel_err.append(abs(math.exp(ex_out[i].x[0]) / gam - 1.0))
                        n_exact += 1
                    if ap_out[i].initialized:
                        jobs.append((d, f, {"oracle_m5_o2_exact": math.exp(ex_out[i].x[0]),
                                            "oracle_m5_o2": math.exp(ap_out[i].x[0])},
                                     str(seq_dir), str(gt_dir), clip))
                        geo.append(ap_out[i].x[1] - ov["pitch_rad"][i])
            ex_rows = exact_scores(jobs, args.workers)
            write_csv(run_dir / "per_frame_metrics.csv", ex_rows)
            summ = summarize_exact(ex_rows, ("oracle_m5_o2_exact", "oracle_m5_o2"), None)
            a_ex = summ["all"]["oracle_m5_o2_exact"]["AbsRel"]
            a_ap = summ["all"]["oracle_m5_o2"]["AbsRel"]
            med_phi = math.degrees(float(np.median(np.abs(geo))))
            summ["checks"] = {
                "exact": {"frames": n_exact, "max_rel_err": float(max(rel_err)),
                          "passed": bool(max(rel_err) <= 1e-6)},
                "approx": {"AbsRel_exact_limit": a_ex, "AbsRel_filtered": a_ap,
                           "relative_change": (a_ap - a_ex) / a_ex,
                           "median_abs_pitch_err_deg": med_phi,
                           "passed": bool((a_ap - a_ex) / a_ex <= 0.02 and med_phi <= 0.05)}}
            (run_dir / "summary.json").write_text(json.dumps(jsonable(summ), indent=1),
                                                  encoding="utf-8")
            log.info("oracle sanity: %s", json.dumps(jsonable(summ["checks"])))
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0, sort_keys=True),
                                                   encoding="utf-8")
        status = "completed"
    except Exception:
        log.exception("evaluation failed")
        raise
    finally:
        if manifest is None:
            manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config,
                                      repo_root=REPO, checkpoints={})
        manifest["extra"] = {"wall_s": round(time.perf_counter() - t0, 1)}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
