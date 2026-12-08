"""E-A0: synthetic check of Blueprint A's observation model (plan Sections 2 and 5).

Sections (constants: configs/experiments/e_a0_observability.yaml, fixed before the run):
  S1  noise-free recovery: the T2 estimators recover (a, b, phi, psi, R, T/H) and triangulated
      depth on synthetic scenes to numerical precision;
  S2  P1 bias: decompose_b0 on data with b != 0 against the closed form;
  S3  GT-free noise model from development drive 0005 (raw-plane residual level relative to
      a, and the residual decorrelation length);
  S4  Jacobian ranks (P1-P8) on an idealized scene and on a real 0005 road layout;
  S5  Cramer-Rao standard deviations of b and phi for every 0005 frame's road layout, per
      speed / flow noise / pixel stride, and the plan's kill criterion;
  S6  Monte Carlo of the actual estimators against the Cramer-Rao numbers on one frame.

Synthetic stage: reads no LiDAR, OXTS or GT file. The only evaluation-side input is the E1
oracle summary (h2_per_frame.csv, oracle_affine_huber a and b) that plan Section 5 names for
the kill criterion; it also sets the synthetic truth a and b.

Usage:
    python scripts/run_observability.py [--config configs/experiments/e_a0_observability.yaml]

Output: outputs/<YYYYMMDD-HHMMSS>_e_a0_observability/
    manifest.json, config.yaml, input_sha256.json, run.log, s1_recovery.csv, s2_p1_bias.csv,
    s3_noise_per_frame.csv, s4_ranks.csv, s5_fisher_per_frame.csv, s5_fisher_summary.csv,
    s6_monte_carlo.csv, summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.analysis.observability import (Scene, analyze, fisher,  # noqa: E402
                                                     fisher_correlated,
                                                     fit_matern32_length, in_span, jacobian,
                                                     marginal_std, matern32, noise_vector,
                                                     null_direction_pitch_shift,
                                                     null_direction_scale, param_names,
                                                     row_pixels)
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.geometry.depth_plane_fit import (decompose_b0, fit_raw_plane,  # noqa: E402
                                                       road_samples, shift_bias_b0,
                                                       solve_ab_given_pitch_roll)
from metric_grounding.geometry.homography import estimate_plane_motion, so3_exp  # noqa: E402
from metric_grounding.geometry.plane import (depth_on_plane, normal_from_pitch_roll,  # noqa: E402
                                             plane_vector, rays_from_pixels)
from metric_grounding.geometry.triangulation import triangulate  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

log = logging.getLogger("e_a0")


def write_csv(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else str(v)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# --------------------------------------------------------------------------- scene helpers
def motion(n: np.ndarray, speed: float, dt: float, yaw_rad: float):
    """Car moving forward along the road and yawing about the road normal.

    ``X_t = R X_{t-1} + T`` with ``R = exp(yaw n)``, ``T = -d f``, ``f`` the camera optical axis
    projected on the road plane. ``n^T T = 0`` and ``R n = n`` keep the plane at height H.
    """
    e_z = np.array([0.0, 0.0, 1.0])
    f = e_z - (n @ e_z) * n
    f /= np.linalg.norm(f)
    return so3_exp(yaw_rad * n), -speed * dt * f


def project_px(X, intr):
    return np.column_stack([intr["fx"] * X[:, 0] / X[:, 2] + intr["cx"],
                            intr["fy"] * X[:, 1] / X[:, 2] + intr["cy"]])


def inside(px, shape):
    return (px[:, 0] >= 0) & (px[:, 0] <= shape[1] - 1) & (px[:, 1] >= 0) & \
        (px[:, 1] <= shape[0] - 1)


def road_scene_from_pixels(u, v, intr, g, R, T, zrange, shape):
    """Road rays of frame t-1 whose plane depth is in range and that stay in the image."""
    rays = rays_from_pixels(u, v, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    z = depth_on_plane(g, rays)
    ok = np.isfinite(z) & (z > zrange[0]) & (z <= zrange[1])
    rays, z = rays[ok], z[ok]
    X1 = (z[:, None] * rays) @ R.T + T
    ok = (X1[:, 2] > 0) & inside(project_px(X1, intr), shape)
    return rays[ok], z[ok]


def wall_points(cfg_sp, H, pitch, intr, R, T, shape, road_mask=None):
    """Static synthetic points on walls beside the road (zero roll), in frame t-1."""
    rng = np.random.default_rng(int(cfg_sp["seed"]))
    m = 10 * int(cfg_sp["count"])
    lat = rng.uniform(*cfg_sp["lateral_m"], m) * rng.choice([-1.0, 1.0], m)
    hgt = rng.uniform(*cfg_sp["height_above_road_m"], m)
    fwd = rng.uniform(*cfg_sp["forward_m"], m)
    c, s = math.cos(pitch), math.sin(pitch)
    y_l = H - hgt
    X = np.column_stack([lat, c * y_l - s * fwd, s * y_l + c * fwd])
    X1 = X @ R.T + T
    ok = (X[:, 2] > 0) & (X1[:, 2] > 0)
    px0 = project_px(X, intr)
    ok &= inside(px0, shape) & inside(project_px(X1, intr), shape)
    if road_mask is not None:
        uv = np.round(px0).astype(int)
        uv[:, 0] = np.clip(uv[:, 0], 0, shape[1] - 1)
        uv[:, 1] = np.clip(uv[:, 1], 0, shape[0] - 1)
        ok &= road_mask[uv[:, 1], uv[:, 0]] == 0
    X = X[ok][: int(cfg_sp["count"])]
    return X / X[:, 2:3], 1.0 / X[:, 2]


# --------------------------------------------------------------------------- S1
def s1_recovery(cfg, intr, shape, truth_a):
    c1 = cfg["noise_free_recovery"]
    H = float(cfg["synthetic_truth"]["H"])
    dt = float(cfg["synthetic_truth"]["frame_dt_s"])
    zr = cfg["synthetic_truth"]["road_depth_range_m"]
    gr = c1["grid"]
    v, u = np.mgrid[gr["row_start"]:shape[0]:gr["row_step"], gr["col_start"]:shape[1]:gr["col_step"]]
    u, v = u.ravel().astype(float), v.ravel().astype(float)
    rng = np.random.default_rng(0)
    Xs = np.column_stack([rng.uniform(-10, 10, 100), rng.uniform(-3, 1.4, 100),
                          rng.uniform(4, 70, 100)])
    rows = []
    for pd in c1["pitch_deg"]:
        for rd in c1["roll_deg"]:
            for b in c1["b"]:
                for sp in c1["speed_mps"]:
                    for yd in c1["yaw_deg_per_frame"]:
                        phi, psi = math.radians(pd), math.radians(rd)
                        n = normal_from_pitch_roll(phi, psi)
                        R, T = motion(n, sp, dt, math.radians(yd))
                        rays, z = road_scene_from_pixels(u, v, intr, n / H, R, T, zr, shape)
                        raw = truth_a / z + b
                        X1 = (z[:, None] * rays) @ R.T + T
                        x1 = X1[:, :2] / X1[:, 2:3]
                        fit = fit_raw_plane(rays, raw)
                        pm = estimate_plane_motion(rays[:, :2], x1)
                        ab = solve_ab_given_pitch_roll(fit.c, pm.pitch_rad, pm.roll_rad, H)
                        Xs1 = Xs @ R.T + T
                        tri = triangulate(Xs[:, :2] / Xs[:, 2:3], Xs1[:, :2] / Xs1[:, 2:3],
                                          pm.R, pm.t * H)
                        row = {"pitch_deg": pd, "roll_deg": rd, "b": b, "speed_mps": sp,
                               "yaw_deg": yd, "n_road": int(len(z)),
                               "err_pitch_rad": abs(pm.pitch_rad - phi),
                               "err_roll_rad": abs(pm.roll_rad - psi),
                               "err_R": float(np.abs(pm.R - R).max()),
                               "err_t": float(np.abs(pm.t - T / H).max()),
                               "relerr_a": abs(ab["a"] - truth_a) / truth_a,
                               "err_b": abs(ab["b"] - b),
                               "relerr_tri_depth": float(np.max(np.abs(tri["z0"] / Xs[:, 2] - 1)))}
                        if b == 0.0:
                            d0 = decompose_b0(fit.c, H)
                            row.update({"m2_err_pitch_rad": abs(d0["pitch_rad"] - phi),
                                        "m2_err_roll_rad": abs(d0["roll_rad"] - psi),
                                        "m2_relerr_a": abs(d0["a"] - truth_a) / truth_a})
                        rows.append(row)
    abs_keys = ("err_pitch_rad", "err_roll_rad", "err_R", "err_t", "err_b",
                "m2_err_pitch_rad", "m2_err_roll_rad")
    rel_keys = ("relerr_a", "relerr_tri_depth", "m2_relerr_a")
    mx = {k: max(r[k] for r in rows if k in r) for k in abs_keys + rel_keys}
    passed = all(mx[k] < c1["pass_abs_tol"] for k in abs_keys) and \
        all(mx[k] < c1["pass_rel_tol"] for k in rel_keys)
    return rows, {"max_errors": mx, "passed": passed, "n_configs": len(rows)}


# --------------------------------------------------------------------------- S2
def s2_p1_bias(cfg, intr, shape, truth_a, ba_values):
    H = float(cfg["synthetic_truth"]["H"])
    gr = cfg["noise_free_recovery"]["grid"]
    v, u = np.mgrid[gr["row_start"]:shape[0]:gr["row_step"], gr["col_start"]:shape[1]:gr["col_step"]]
    rows = []
    for label, ba in ba_values.items():
        for pd in (0.0, 1.0, 2.0):
            phi = math.radians(pd)
            b = ba * truth_a
            rays, z = road_scene_from_pixels(u.ravel().astype(float), v.ravel().astype(float),
                                             intr, plane_vector(phi, 0.0, H), np.eye(3),
                                             np.zeros(3), (1.0, 80.0), shape)
            fit = fit_raw_plane(rays, truth_a / z + b)
            dec = decompose_b0(fit.c, H)
            ref = shift_bias_b0(truth_a, b, phi, 0.0, H)
            rows.append({"b_over_a_label": label, "b_over_a": ba, "pitch_deg": pd,
                         "fitted_pitch_bias_deg": math.degrees(dec["pitch_rad"] - phi),
                         "exact_pitch_bias_deg": math.degrees(ref["exact_pitch_rad"] - phi),
                         "first_order_pitch_bias_deg": math.degrees(
                             math.asin(math.sin(phi) + ref["first_order_dsin_pitch"]) - phi),
                         "plan_formula_deg": math.degrees(H * ba),
                         "fitted_a_relbias": dec["a"] / truth_a - 1.0})
    return rows


# --------------------------------------------------------------------------- S3
def lag_list(max_lag):
    return [k for k in range(1, 11)] + list(range(12, max_lag + 1, 4))


def autocorr_curves(E, max_lag_h, max_lag_v):
    """Pearson autocorrelation of the residual image (NaN = off road) along rows / columns."""
    out = {}
    for axis, name, mx in ((1, "h", max_lag_h), (0, "v", max_lag_v)):
        lags, corr = [], []
        for k in lag_list(mx):
            if axis == 1:
                a, b = E[:, :-k], E[:, k:]
            else:
                a, b = E[:-k, :], E[k:, :]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 100:
                break
            lags.append(k)
            corr.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
        out[name] = (np.array(lags, dtype=float), np.array(corr))
    return out


def first_below(lags, corr, thr):
    idx = np.nonzero(corr < thr)[0]
    return (float(lags[idx[0]]), False) if idx.size else (float(lags[-1]), True)


def s3_noise(cfg, intr, dev_dir, frames):
    c3 = cfg["noise_model"]
    H = float(cfg["synthetic_truth"]["H"])
    rows = []
    for fr in frames:
        raw = np.load(dev_dir / "depth_rel" / f"{fr}.npy")
        road = np.load(dev_dir / "masks" / f"{fr}.npz")["road"]
        rays, vals, uv = road_samples(raw, road, intr["fx"], intr["fy"], intr["cx"],
                                      intr["cy"], stride=1)
        row = {"frame": fr, "n_road": int(len(vals))}
        fit = fit_raw_plane(rays, vals) if len(vals) >= c3["min_road_pixels"] else None
        if fit is None:
            row["status"] = "too_few_road_pixels"
            rows.append(row)
            continue
        r = vals - rays @ fit.c
        a_hat = H * float(np.linalg.norm(fit.c))
        E = np.full(raw.shape, np.nan)
        rc = np.clip(r, -c3["winsorize_sigma"] * fit.sigma, c3["winsorize_sigma"] * fit.sigma)
        E[uv[:, 1], uv[:, 0]] = rc
        row.update({"status": "ok", "c_x": fit.c[0], "c_y": fit.c[1], "c_0": fit.c[2],
                    "sigma_raw": fit.sigma, "a_hat_b0": a_hat,
                    "sigma_over_a": fit.sigma / a_hat,
                    "downweighted_frac": fit.downweighted_frac,
                    "m2_pitch_deg": math.degrees(decompose_b0(fit.c, H)["pitch_rad"])})
        cur = autocorr_curves(E, int(c3["max_lag_h_px"]), int(c3["max_lag_v_px"]))
        for ax in ("h", "v"):
            lg, cr = cur[ax]
            row[f"L_{ax}"], row[f"L_{ax}_capped"] = first_below(lg, cr,
                                                              float(c3["decorrelation_threshold"]))
            row[f"ell_{ax}"] = fit_matern32_length(lg, cr, float(c3["matern_fit_min_corr"]))
            for k in (10, 20, 40, 80, 120):
                hit = np.nonzero(lg == k)[0]
                row[f"corr_{ax}_{k}"] = float(cr[hit[0]]) if hit.size else ""
        rows.append(row)
    ok = [r for r in rows if r.get("status") == "ok"]
    summ = {"n_frames": len(rows), "n_ok": len(ok),
            "sigma_over_a_median": float(np.median([r["sigma_over_a"] for r in ok])),
            "sigma_over_a_p25_p75": [float(np.percentile([r["sigma_over_a"] for r in ok], q))
                                     for q in (25, 75)],
            "L_h_median": float(np.median([r["L_h"] for r in ok])),
            "L_v_median": float(np.median([r["L_v"] for r in ok])),
            "L_capped_frames": int(sum(r["L_h_capped"] or r["L_v_capped"] for r in ok)),
            "ell_h_median": float(np.nanmedian([r["ell_h"] for r in ok])),
            "ell_v_median": float(np.nanmedian([r["ell_v"] for r in ok])),
            "ell_h_p25_p75": [float(np.nanpercentile([r["ell_h"] for r in ok], q)) for q in (25, 75)],
            "ell_v_p25_p75": [float(np.nanpercentile([r["ell_v"] for r in ok], q)) for q in (25, 75)],
            "ell_nan_frames": int(sum(not (np.isfinite(r["ell_h"]) and np.isfinite(r["ell_v"]))
                                      for r in ok))}
    return rows, summ


# --------------------------------------------------------------------------- S4
FISHER_CONFIGS = {
    "road_only_b0": (("road_raw",), ("b", "H"), ("a", "phi")),
    "flow_only": (("road_flow",), ("H",), ("phi",)),
    "road_plus_flow": (("road_raw", "road_flow"), ("H",), ("a", "b", "phi")),
    "road_flow_static": (("road_raw", "road_flow", "static_flow", "static_raw0"), ("H",),
                         ("a", "b", "phi")),
}

RANK_CASES = [
    # (label, blocks, known, motion: normal | still | rotation, expected rank deficiency)
    ("P1P2_road", ("road_raw",), (), "normal", 2),
    ("P1_road_knownH", ("road_raw",), ("H",), "normal", 1),
    ("P3_road_b0_knownH", ("road_raw",), ("b", "H"), "normal", 0),
    ("P4_flow", ("road_flow",), (), "normal", 1),
    ("P4_flow_knownH", ("road_flow",), ("H",), "normal", 0),
    ("P5_road_flow", ("road_raw", "road_flow"), (), "normal", 1),
    ("P5_road_flow_knownH", ("road_raw", "road_flow"), ("H",), "normal", 0),
    ("P6_still_flow_knownH", ("road_flow",), ("H",), "still", 2),
    ("P6_still_road_flow_knownH", ("road_raw", "road_flow"), ("H",), "still", 1),
    ("P6_rotation_road_flow_knownH", ("road_raw", "road_flow"), ("H",), "rotation", 1),
    ("P7_all_knownH", ("road_raw", "road_flow", "static_flow", "static_raw0"), ("H",),
     "normal", 0),
    ("P8_static_only", ("static_flow", "static_raw0", "static_raw1"), (), "normal", 1),
    ("P8_static_only_knownH_irrelevant", ("static_flow", "static_raw0", "static_raw1"), ("H",),
     "normal", 1),
    ("P2_all", ("road_raw", "road_flow", "static_flow", "static_raw0", "static_raw1"), (),
     "normal", 1),
    ("all_knownH", ("road_raw", "road_flow", "static_flow", "static_raw0", "static_raw1"),
     ("H",), "normal", 0),
]


def build_scene(road_u, road_v, intr, shape, cfg, truth_a, truth_b, speed, yaw_rad,
                road_mask=None, static=True):
    st = cfg["synthetic_truth"]
    H = float(st["H"])
    phi, psi = math.radians(st["pitch_deg"]), math.radians(st["roll_deg"])
    n = normal_from_pitch_roll(phi, psi)
    R, T = motion(n, speed, float(st["frame_dt_s"]), yaw_rad)
    rays, _ = road_scene_from_pixels(road_u, road_v, intr, n / H, R, T,
                                     st["road_depth_range_m"], shape)
    srays, srho = (wall_points(st["static_points"], H, phi, intr, R, T, shape, road_mask)
                   if static else (np.zeros((0, 3)), np.zeros(0)))
    return Scene(road_rays=rays, truth={"a": truth_a, "b": truth_b, "phi": phi, "psi": psi,
                                        "H": H, "a1": truth_a, "b1": truth_b},
                 R=R, T=T, static_rays=srays, static_rho=srho)


def s4_ranks(cfg, intr, shape, truth_a, truth_b, layouts):
    rows = []
    for layout, (u, v, mask) in layouts.items():
        for label, blocks, known, mot, deficiency in RANK_CASES:
            speed = 0.0 if mot in ("still", "rotation") else 10.0
            yaw = math.radians(1.0) if mot == "rotation" else (
                0.0 if mot == "still" else math.radians(0.2))
            sc = build_scene(u, v, intr, shape, cfg, truth_a, truth_b, speed, yaw, mask)
            r = analyze(sc, blocks, known=known)
            names = r["names"]
            row = {"layout": layout, "case": label, "blocks": "+".join(blocks),
                   "known": "+".join(known), "motion": mot, "n_params": r["n_params"],
                   "rank": r["rank"], "expected_deficiency": deficiency,
                   "deficiency": r["n_params"] - r["rank"]}
            row["passed"] = row["deficiency"] == deficiency
            if r["null_space"].size:
                row["scale_dir_in_null"] = in_span(null_direction_scale(sc, names),
                                                   r["null_space"], tol=1e-5) \
                    if "H" in names or "Tz" in names else ""
                row["pitch_shift_dir_in_null"] = in_span(
                    null_direction_pitch_shift(sc, names), r["null_space"], tol=1e-5) \
                    if {"a", "b", "phi"} <= set(names) else ""
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- S5
def information(sc, blocks, names, sigma_raw, sigma_flow_norm, cond, ell, intr):
    """Fisher information of one configuration under a noise condition."""
    J = jacobian(sc, sc.theta(), blocks, names)
    sig = noise_vector(sc, blocks, sigma_raw, sigma_flow_norm)
    if cond["raw"] == "iid" and cond["flow"] == "iid":
        return fisher(J, sig)
    pix, grp = row_pixels(sc, blocks, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    lengths = {}
    gid = 0
    for blk in blocks:
        is_flow = blk.endswith("flow")
        model = cond["flow"] if is_flow else cond["raw"]
        for _ in range(2 if is_flow else 1):
            lengths[gid] = ell if model == "matern" else None
            gid += 1
    return fisher_correlated(J, sig, pix, grp, lengths)


def scene_for_condition(fr_mask, stride, intr, shape, cfg, truth_a, truth_b, speed, yaw,
                        static=True):
    sel = np.zeros_like(fr_mask, dtype=bool)
    sel[::stride, ::stride] = True
    vv, uu = np.nonzero(sel & (fr_mask > 0))
    return build_scene(uu.astype(float), vv.astype(float), intr, shape, cfg, truth_a, truth_b,
                       speed, yaw, fr_mask, static=static)


def s5_fisher(cfg, intr, shape, truth_a, truth_b, sigma_raw, dev_dir, frames, ell):
    c5 = cfg["fisher"]
    rows = []
    conds = c5["noise_conditions"]
    yaw = math.radians(c5["yaw_deg_per_frame"])
    for fi, fr in enumerate(frames[::int(c5["frame_step"])]):
        road = np.load(dev_dir / "masks" / f"{fr}.npz")["road"]
        for cond_name, cond in conds.items():
            for sp in c5["speeds_mps"]:
                sc = scene_for_condition(road, int(cond["stride"]), intr, shape, cfg, truth_a,
                                         truth_b, sp, yaw)
                for cname, (blocks, known, wanted) in FISHER_CONFIGS.items():
                    names = [p for p in param_names(sc, blocks) if p not in known]
                    for sf in c5["sigma_flow_px"]:
                        if "road_flow" not in blocks and sf != c5["sigma_flow_px"][0]:
                            continue          # flow noise irrelevant
                        F = information(sc, blocks, names, sigma_raw, sf / intr["fx"], cond,
                                        ell, intr)
                        std = marginal_std(F, names, wanted)
                        row = {"frame": fr, "noise_condition": cond_name,
                               "stride_px": int(cond["stride"]), "speed_mps": sp,
                               "sigma_flow_px": sf if "road_flow" in blocks else "",
                               "config": cname, "n_road": int(len(sc.road_rays)),
                               "n_static": int(len(sc.static_rho)) if "static_flow" in blocks else 0}
                        if "a" in std:
                            row["std_a_rel"] = std["a"] / truth_a
                        if "b" in std:
                            row["std_b"] = std["b"]
                            row["std_b_over_a"] = std["b"] / truth_a
                        row["std_phi_deg"] = math.degrees(std["phi"])
                        rows.append(row)
        if fi % 20 == 0:
            log.info("S5: frame %d/%d", fi + 1, len(frames))
    key = ("config", "noise_condition", "speed_mps", "sigma_flow_px")
    keys = sorted({tuple(r[k] for k in key) for r in rows}, key=str)
    summary = []
    for kv in keys:
        sel = [r for r in rows if tuple(r[k] for k in key) == kv]
        out = dict(zip(key, kv))
        out.update({"n_frames": len(sel),
                    "n_road_median": float(np.median([r["n_road"] for r in sel]))})
        for m in ("std_b", "std_b_over_a", "std_phi_deg", "std_a_rel"):
            vals = [r[m] for r in sel if m in r]
            if vals:
                out[f"{m}_median"] = float(np.median(vals))
                out[f"{m}_p10"] = float(np.percentile(vals, 10))
                out[f"{m}_p90"] = float(np.percentile(vals, 90))
        summary.append(out)
    return rows, summary


# --------------------------------------------------------------------------- S6
def correlated_noise(rng, pix, sigma, ell, jitter=1e-9):
    """One draw of Matern-3/2 noise at pixel positions (ell None: independent)."""
    if ell is None:
        return rng.normal(0, sigma, len(pix))
    du = (pix[:, None, 0] - pix[None, :, 0]) / ell[0]
    dv = (pix[:, None, 1] - pix[None, :, 1]) / ell[1]
    C = matern32(np.sqrt(du ** 2 + dv ** 2))
    C[np.diag_indices_from(C)] += jitter
    return sigma * (np.linalg.cholesky(C) @ rng.standard_normal(len(pix)))


def s6_monte_carlo(cfg, intr, shape, truth_a, truth_b, sigma_raw, dev_dir, frames, ell):
    c6 = cfg["monte_carlo"]
    H = float(cfg["synthetic_truth"]["H"])
    fr = frames[int(c6["frame_index"])]
    road = np.load(dev_dir / "masks" / f"{fr}.npz")["road"]
    sig_f = float(c6["sigma_flow_px"]) / intr["fx"]
    blocks = ("road_raw", "road_flow")
    rows, summ_all = [], {}
    for cond_name in c6["noise_conditions"]:
        cond = cfg["fisher"]["noise_conditions"][cond_name]
        sc = scene_for_condition(road, int(cond["stride"]), intr, shape, cfg, truth_a, truth_b,
                                 float(c6["speed_mps"]),
                                 math.radians(cfg["fisher"]["yaw_deg_per_frame"]), static=False)
        names = [p for p in param_names(sc, blocks) if p != "H"]
        crb = marginal_std(information(sc, blocks, names, sigma_raw, sig_f, cond, ell, intr),
                           names, ("a", "b", "phi"))
        crb_m2 = marginal_std(information(sc, ("road_raw",), ["a", "phi", "psi"], sigma_raw,
                                          sig_f, cond, ell, intr), ["a", "phi", "psi"], ("phi",))
        rays = sc.road_rays
        z = 1.0 / (rays @ (normal_from_pitch_roll(sc.truth["phi"], sc.truth["psi"]) / H))
        X1 = (z[:, None] * rays) @ sc.R.T + sc.T
        x1 = X1[:, :2] / X1[:, 2:3]
        pix = np.column_stack([intr["fx"] * rays[:, 0] + intr["cx"],
                               intr["fy"] * rays[:, 1] + intr["cy"]])
        ell_raw = ell if cond["raw"] == "matern" else None
        ell_flow = ell if cond["flow"] == "matern" else None
        rng = np.random.default_rng(int(c6["seed"]))
        res = []
        for k in range(int(c6["trials"])):
            raw = truth_a / z + truth_b + correlated_noise(rng, pix, sigma_raw, ell_raw)
            x1n = x1 + np.column_stack([correlated_noise(rng, pix, sig_f, ell_flow),
                                        correlated_noise(rng, pix, sig_f, ell_flow)])
            fit = fit_raw_plane(rays, raw, min_points=10)
            pm = estimate_plane_motion(rays[:, :2], x1n, noise_sigma=sig_f)
            row = {"noise_condition": cond_name, "trial": k,
                   "ok": fit is not None and pm is not None}
            if row["ok"]:
                ab = solve_ab_given_pitch_roll(fit.c, pm.pitch_rad, pm.roll_rad, H)
                m2 = decompose_b0(fit.c, H)
                row.update({"a": ab["a"], "b": ab["b"],
                            "pitch_flow_deg": math.degrees(pm.pitch_rad),
                            "pitch_m2_deg": math.degrees(m2["pitch_rad"])})
            res.append(row)
        rows += res
        ok = [r for r in res if r["ok"]]
        phi_true = math.degrees(sc.truth["phi"])
        bias = shift_bias_b0(truth_a, truth_b, sc.truth["phi"], sc.truth["psi"], H)
        sm = {"frame": fr, "stride_px": int(cond["stride"]), "n_road": int(len(z)),
              "n_ok": len(ok), "trials": len(res), "b_true": truth_b,
              "b_mean": float(np.mean([r["b"] for r in ok])),
              "b_std": float(np.std([r["b"] for r in ok], ddof=1)), "b_crb": crb["b"],
              "a_relstd": float(np.std([r["a"] for r in ok], ddof=1)) / truth_a,
              "a_crb_rel": crb["a"] / truth_a,
              "pitch_flow_mean_err_deg": float(np.mean([r["pitch_flow_deg"] for r in ok])) - phi_true,
              "pitch_flow_std_deg": float(np.std([r["pitch_flow_deg"] for r in ok], ddof=1)),
              "pitch_crb_deg": math.degrees(crb["phi"]),
              "pitch_m2_mean_err_deg": float(np.mean([r["pitch_m2_deg"] for r in ok])) - phi_true,
              "pitch_m2_bias_formula_deg": math.degrees(bias["exact_pitch_rad"]) - phi_true,
              "pitch_m2_std_deg": float(np.std([r["pitch_m2_deg"] for r in ok], ddof=1)),
              "pitch_m2_crb_deg": math.degrees(crb_m2["phi"])}
        sm["b_std_over_crb"] = sm["b_std"] / sm["b_crb"]
        sm["pitch_flow_std_over_crb"] = sm["pitch_flow_std_deg"] / sm["pitch_crb_deg"]
        summ_all[cond_name] = sm
        log.info("S6 %s: %s", cond_name, sm)
    return rows, summ_all


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/experiments/e_a0_observability.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="e_a0_observability")
    args = ap.parse_args()

    cfg_path = REPO / args.config
    cfg = load_yaml(cfg_path)
    paths = load_yaml(REPO / args.paths)
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    dump_yaml(cfg, run_dir / "config.yaml")

    inp = cfg["inputs"]
    dev_run = REPO / inp["dev_candidate_run"]
    dev_dir = dev_run / inp["dev_drive"]
    e1_run = REPO / inp["e1_h2h3_run"]
    frames = sorted(p.stem for p in (dev_dir / "depth_rel").glob("*.npy"))
    consumed = {}
    for fr in frames:
        for p in (dev_dir / "depth_rel" / f"{fr}.npy", dev_dir / "masks" / f"{fr}.npz"):
            consumed[str(p.relative_to(REPO)).replace("\\", "/")] = sha256_file(p)
    e1_csv = e1_run / "h2_per_frame.csv"
    consumed[str(e1_csv.relative_to(REPO)).replace("\\", "/")] = sha256_file(e1_csv)
    calib_dir = Path(paths["kitti_raw_root"]) / cfg["camera"]["calib_date"]
    consumed[str((calib_dir / "calib_cam_to_cam.txt").as_posix())] = \
        sha256_file(calib_dir / "calib_cam_to_cam.txt")
    with open(run_dir / "input_sha256.json", "x", encoding="utf-8") as f:
        json.dump(consumed, f, indent=1)

    manifest = build_manifest(
        run_name=args.name, argv=sys.argv, config=cfg, repo_root=REPO, frame_list=frames,
        seed=int(cfg["monte_carlo"]["seed"]),
        extra={"config_path": args.config, "config_sha256": sha256_file(cfg_path),
               "input_runs": {
                   "dev_candidate_run": {"dir": inp["dev_candidate_run"],
                                         "manifest_sha256": sha256_file(dev_run / "manifest.json")},
                   "e1_h2h3_run": {"dir": inp["e1_h2h3_run"],
                                   "manifest_sha256": sha256_file(e1_run / "manifest.json")}},
               "input_sha256_file_sha256": sha256_file(run_dir / "input_sha256.json")})
    t0 = time.time()
    try:
        intr = load_kitti_calib(calib_dir).intrinsics()
        shape = tuple(cfg["camera"]["image_size"])
        log.info("intrinsics %s", intr)

        # E1 oracle (kill-criterion reference and synthetic truth)
        sel = cfg["inputs"]["e1_oracle_rows"]
        meth = cfg["inputs"]["e1_oracle_method"]
        with open(e1_csv, newline="", encoding="utf-8") as f:
            e1 = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in sel.items())
                  and r[f"{meth}_a"] not in ("", None)]
        oa = np.array([float(r[f"{meth}_a"]) for r in e1])
        ob = np.array([float(r[f"{meth}_b"]) for r in e1])
        e1_summary = {"n_frames": len(e1), "a_median": float(np.median(oa)),
                      "b_median": float(np.median(ob)), "abs_b_median": float(np.median(np.abs(ob))),
                      "b_over_a_median": float(np.median(ob / oa)),
                      "abs_b_over_a_median": float(np.median(np.abs(ob / oa))),
                      "b_over_a_p25_p75": [float(np.percentile(ob / oa, q)) for q in (25, 75)]}
        log.info("E1 oracle: %s", e1_summary)
        truth_a = e1_summary["a_median"]
        truth_b = e1_summary["b_median"]

        log.info("S1 noise-free recovery")
        s1_rows, s1 = s1_recovery(cfg, intr, shape, truth_a)
        write_csv(run_dir / "s1_recovery.csv", s1_rows)
        log.info("S1: %s", s1)

        log.info("S2 P1 bias")
        s2_rows = s2_p1_bias(cfg, intr, shape, truth_a,
                             {"e1_oracle_median": e1_summary["b_over_a_median"],
                              "e1_oracle_p25": e1_summary["b_over_a_p25_p75"][0],
                              "e1_oracle_p75": e1_summary["b_over_a_p25_p75"][1],
                              "e1_anchor_affine_median": -0.0015})
        write_csv(run_dir / "s2_p1_bias.csv", s2_rows)

        log.info("S3 noise model on %d dev frames", len(frames))
        s3_rows, s3 = s3_noise(cfg, intr, dev_dir, frames)
        write_csv(run_dir / "s3_noise_per_frame.csv", s3_rows)
        log.info("S3: %s", s3)
        sigma_raw = s3["sigma_over_a_median"] * truth_a
        ell = (s3["ell_h_median"], s3["ell_v_median"])

        log.info("S4 ranks")
        mid = frames[int(cfg["monte_carlo"]["frame_index"])]
        road_mid = np.load(dev_dir / "masks" / f"{mid}.npz")["road"]
        gr = cfg["noise_free_recovery"]["grid"]
        vg, ug = np.mgrid[gr["row_start"]:shape[0]:gr["row_step"] * 4,
                          gr["col_start"]:shape[1]:gr["col_step"] * 4]
        sel_m = np.zeros_like(road_mid, dtype=bool)
        sel_m[::8, ::8] = True
        vm, um = np.nonzero(sel_m & (road_mid > 0))
        layouts = {"ideal_grid": (ug.ravel().astype(float), vg.ravel().astype(float), None),
                   f"dev_mask_{mid}_stride8": (um.astype(float), vm.astype(float), road_mid)}
        s4_rows = s4_ranks(cfg, intr, shape, truth_a, truth_b, layouts)
        write_csv(run_dir / "s4_ranks.csv", s4_rows)
        s4 = {"passed": all(r["passed"] for r in s4_rows), "n_cases": len(s4_rows)}
        log.info("S4: %s", s4)

        log.info("S5 Fisher (sigma_raw = %.5g, Matern lengths %s px)", sigma_raw, ell)
        s5_rows, s5_summary = s5_fisher(cfg, intr, shape, truth_a, truth_b, sigma_raw, dev_dir,
                                        [r["frame"] for r in s3_rows if r.get("status") == "ok"],
                                        ell)
        write_csv(run_dir / "s5_fisher_per_frame.csv", s5_rows)
        write_csv(run_dir / "s5_fisher_summary.csv", s5_summary)
        pr = cfg["fisher"]["primary"]
        prim = [r for r in s5_summary if r["config"] == pr["config"]
                and r["noise_condition"] == pr["noise_condition"]
                and r["speed_mps"] == pr["speed_mps"]
                and r["sigma_flow_px"] == pr["sigma_flow_px"]][0]
        kill = {"primary": pr, "std_b_median": prim["std_b_median"],
                "std_b_over_a_median": prim["std_b_over_a_median"],
                "typical_abs_b": e1_summary["abs_b_median"],
                "typical_abs_b_over_a": e1_summary["abs_b_over_a_median"],
                "kill_shift_term": prim["std_b_median"] > e1_summary["abs_b_median"]}
        log.info("kill criterion: %s", kill)

        log.info("S6 Monte Carlo")
        s6_rows, s6 = s6_monte_carlo(cfg, intr, shape, truth_a, truth_b, sigma_raw, dev_dir,
                                     frames, ell)
        write_csv(run_dir / "s6_monte_carlo.csv", s6_rows)
        log.info("S6: %s", s6)

        summary = {"e1_oracle": e1_summary, "truth": {"a": truth_a, "b": truth_b},
                   "sigma_raw": sigma_raw, "matern_lengths_px": list(ell),
                   "S1": s1, "S3": s3, "S4": s4, "S5_primary": prim, "kill_criterion": kill,
                   "S6": s6, "runtime_s": time.time() - t0}
        with open(run_dir / "summary.json", "x", encoding="utf-8") as f:
            json.dump(jsonable(summary), f, indent=2, allow_nan=False)
        finalize_manifest(manifest, "completed")
    except Exception:
        log.exception("failed")
        finalize_manifest(manifest, "failed")
        write_manifest(run_dir, manifest)
        raise
    write_manifest(run_dir, manifest)
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
