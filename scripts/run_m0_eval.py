"""M0-b evaluation: calibration, rows, error decomposition, oracles, two kinds of unknown, gates (plan
docs/m/m0_plan.md v2, Sections 3-6; CPU; evaluation side, reads labels and LiDAR).

Stage A (per scene): first the 1D regression V2 against the stored alpha'-0 values; when it is not exact the run stops
there, before any 2D residual. Then the ``oracle_plane`` profile (LiDAR road plane) and the FM / LiDAR range ratio at the
r* clusters. Stage B (per rig): everything else. Then the gates, mechanically, into decision.json.
Needs the committed pre-registration and a clean working tree.

Output: outputs/<time>_m0_eval/ decision.json, rows.csv, per_scene.csv, crc.csv, sensitivity.csv, attribution.csv,
attribution_shares.csv, cells.csv, v2_regression.csv, oracle/<rig>/<scene>.npz.

Usage (mg-ff3d): python scripts/run_m0_eval.py --profiles <kitti> <ddad> <av2> --probes <kitti> <ddad> <av2>
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import numpy as np  # noqa: E402

import run_m0_labels as rl  # noqa: E402
from metric_grounding.alpha0.common import fnum, json_safe, read_csv, write_csv  # noqa: E402
from metric_grounding.eval import m0_rows as mr  # noqa: E402
from metric_grounding.eval import polar_eval as pe  # noqa: E402
from metric_grounding.geometry import polar_profile as pp  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun, check_file, pinned_run, stage_run  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402
from metric_grounding.verify import m0_method as mm  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402
from run_m0_probe import CONFIG, GROUPS, PREREG, RIGS, label_run, load_npz, profile_runs  # noqa: E402

NAN = float("nan")
SENSITIVITY = ("without_suspicious", "suspect_true", "suspect_next", "h03")


# ------------------------------------------------------------------------------------------- stage A

def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def regression_1d(job):
    """V2: d_hat_road and d* of the old 1.0 m corridor, recomputed with the M0 loaders, against the stored values."""
    from metric_grounding.eval import alpha_pre as ap_
    from metric_grounding.eval.m0_sources import SceneSource
    from metric_grounding.geometry import alpha_roi as ar
    from metric_grounding.geometry import zp_crop as zc

    J, B = job["v2"], job["base"]
    if not J["frames"]:
        return [], {}
    maps = mm.open_maps(Path(job["cache"]) / "maps" / f"{job['group']}.npz")
    pos = {k: i for i, k in enumerate(maps["frame"])}
    geo = zc.CropGeometry(*(int(x) for x in maps["geo"]))
    roi, sup = ar.roi_mask(geo), xc.Support(**B["geometry"]["support"])
    cor = xc.Corridor(half_width_m=float(B["geometry"]["half_width_m"]), **B["geometry"]["corridor"])
    src = SceneSource(job["rig"], job["group"], job["paths"], tuple(job["cfg"]["neighbour_dt_s"]),
                      job["cfg"]["ddad_origin_cam_m"])
    out = []
    for fr in J["frames"]:
        old = J["stored"][fr["frame"]]
        depth = ar.canvas_nearest(np.asarray(maps["depth_z"][pos[fr["frame"]]], dtype=np.float32), geo)
        p = mm.plane_row(old)
        X, rr, cc = xc.backproject(depth, fr["K"])
        d = xc.near_from_points(X, rr, cc, xc.heights_above_plane(X, p["n"], p["c"]), cor, sup, depth.size)["d_hat"]
        d *= p["h_cal"] / p["c"] if p["valid"] else 1.0
        Y, s = src.sweep(fr, src.sweep_index(fr)), NAN
        if Y is not None:
            pl = rl.plane_of(Y, fr, B)
            s = ap_.lidar_near_roi(Y, fr["K"], roi, (pl["n"], pl["c"]), cor, sup)["d_star"]
        a, b = fnum(old["d_hat_road"]), fnum(old["d_star_w10"])
        out.append({"rig": job["rig"], "group": job["group"], "frame": fr["frame"], "d_hat_road": d, "stored_d_hat_road": a,
                    "d_star": s, "stored_d_star": b, "exact": int(same(d, a) and same(s, b))})
    return out, src.hashes


def oracle_scene(job):
    """oracle_plane profile and median log(FM range / LiDAR range) at the stored r* points of one scene."""
    M, g = job["cfg"], job["group"]
    sec, sup = pp.Sector(**M["sector"]), pp.PixelSupport(**M["method"]["pixel_support"])
    maps = mm.open_maps(Path(job["cache"]) / "maps" / f"{g}.npz")
    pos = {k: i for i, k in enumerate(maps["frame"])}
    L, P = load_npz(job["labels"]), load_npz(job["profile"])
    r_plane, ratio = np.full(P["r_road"].shape, np.inf), np.full(P["r_road"].shape, NAN)
    for j, row in enumerate(job["rows"]):
        if row["frame"] != P["frame"][j]:
            raise RuntimeError(f"{g}: labels and profiles hold different frames")
        if row.get("scoreable") != "1":
            continue
        i, k = pos[row["frame"]], float(P["h_ratio"][j])
        depth, K = np.asarray(maps["depth_z"][i], dtype=np.float32), mm.intr_dict(maps["intr_in"][i])
        X, rows, _ = xc.backproject(depth, K)
        X = X * k
        h = xc.heights_above_plane(X, np.array([float(row[x]) for x in ("n_x", "n_y", "n_z")]), float(row["plane_c"]))
        r_plane[j] = pp.profile_from_points(X, rows, h, K["fx"], K["fy"], sec, sup)[0]
        q = L["points"][L["points"][:, 0] == j]
        ratio[j] = cluster_ratio(depth, K, k, q[:, 1].astype(int), q[:, 2:].astype(np.float64), sec.n_bins)
    np.savez(Path(job["run_dir"]) / "oracle" / job["rig"] / f"{g}.npz", frame=P["frame"], r_plane=r_plane, log_ratio=ratio)
    return g


def cluster_ratio(depth, K, scale, b, X, n_bins):
    """Per bin the median over its LiDAR points of log(scaled FM range / LiDAR range) along the same ray; NaN when no
    point of the bin meets a valid FM pixel."""
    u = np.floor(K["fx"] * X[:, 0] / X[:, 2] + K["cx"] + 0.5).astype(int)
    v = np.floor(K["fy"] * X[:, 1] / X[:, 2] + K["cy"] + 0.5).astype(int)
    ok = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    z = np.full(len(b), NAN)
    z[ok] = depth[v[ok], u[ok]]
    ok = np.isfinite(z) & (z > 0)
    x = np.log(z[ok].astype(np.float64) * scale / X[ok, 2])
    return np.array([np.median(x[b[ok] == i]) if (b[ok] == i).any() else NAN for i in range(n_bins)])


# ------------------------------------------------------------------------------------------- stage B

def load_scenes(job, rig, variant="primary"):
    J = job["rigs"][rig]
    out = [mr.build_scene(g, load_npz(Path(J["labels"]) / "profiles" / f"{g}.npz"), rows,
                          load_npz(Path(J["profiles"]) / "profiles" / f"{g}.npz"), job["cfg"]["pool"], variant)
           for g, rows in J["rows"].items()]
    return [s for s in out if s is not None]


def build_rows(scenes, M, sec, scores=None, extra=None, key="r_road"):
    """{row name: Row}. ``scores`` = probe score arrays per scene, ``extra`` = oracle arrays per scene."""
    frac = float(M["risk"]["reject_frac"])
    road = mr.make_row(scenes, [s.P[key] for s in scenes], sec)
    R = {"road": road}
    if extra is not None:
        R["raw"] = mr.make_row(scenes, [s.P["r_raw"] for s in scenes], sec)
        R["oracle_plane"] = mr.make_row(scenes, [e["r_plane"][s.idx] for s, e in zip(scenes, extra)], sec)
        R["oracle_scale_frame"] = mr.make_row(
            scenes, [s.P[key] * mr.frame_scale(s.P[key], s.r)[:, None] for s in scenes], sec)
    R["oracle_abstain_10"] = mr.with_reject(scenes, road, [pe.margins(d, s.r, s.st, sec)
                                                           for s, d in zip(scenes, road.dil)], frac)
    if scores is not None:
        R["road_conf"] = mr.with_reject(scenes, road, [1.0 / s.P["conf"] for s in scenes], frac)
        for g in GROUPS:
            occ = [pe.occ2d(p[f"p_{g}"][s.idx].reshape(-1, p[f"p_{g}"].shape[-1]), d.reshape(-1), sec).reshape(d.shape)
                   for s, p, d in zip(scenes, scores, road.dil)]
            R[f"probe_{g}"] = mr.with_reject(scenes, road, occ, frac)
    return R


def usability(scenes, R, M, sec):
    """Pool lambda (limit reading) and per-scene U_area of every row."""
    lam = {k: pe.pool_lambda(r.bins(scenes, sec), float(M["risk"]["alpha"])) for k, r in R.items()}
    return lam, {k: np.array([mr.scene_u(s, d, j, lam[k], sec) for s, d, j in zip(scenes, r.dil, r.reject)])
                 for k, r in R.items()}


def gain_table(scenes, R, lam, U, M, sec):
    K = M["risk"]
    return mr.gain_intervals(scenes, R, lam, U, "road", sec, float(K["alpha"]), float(K["bootstrap_lambda_step"]),
                             int(K["bootstrap"]), int(M["seed"]))


def triple(g):
    return [g["gain_u"], g["gain_u_lo"], g["gain_u_hi"]]


def mean(x) -> float:
    """Mean over the scenes where the quantity is defined; NaN when it is nowhere."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else NAN


def evaluate_rig(job):
    M, rig = job["cfg"], job["rig"]
    sec, K, J = pp.Sector(**M["sector"]), M["risk"], job["rigs"][rig]
    scenes = load_scenes(job, rig)
    get = lambda S, d: [load_npz(Path(d) / f"{s.name}.npz") for s in S]                                # noqa: E731
    scores, extra = get(scenes, Path(J["probe"]) / "scores"), get(scenes, J["oracle"])
    for s, p in zip(scenes, scores):
        if [p["frame"][i] for i in s.idx] != [J["rows"][s.name][i]["frame"] for i in s.idx]:
            raise RuntimeError(f"{s.name}: probe scores hold different frames")
    R = build_rows(scenes, M, sec, scores, extra)
    lam, U = usability(scenes, R, M, sec)
    gain = gain_table(scenes, R, lam, U, M, sec)
    out, per, met = {"rows": [], "crc": [], "sens": [], "shares": [], "cells": []}, [], {}
    for k, r in R.items():
        m = [mr.scene_metrics(s, u, d, j, lam[k], sec, M["method_path"], M["path"]["fan_kappa"])
             for s, u, d, j in zip(scenes, r.und, r.dil, r.reject)]
        met[k] = {x: np.array([a[x] for a in m]) for x in m[0]}
        per += [{"rig": rig, "row": k, "scene": s.name, "lambda": lam[k], **a} for s, a in zip(scenes, m)]
        out["rows"].append({"rig": rig, "row": k, "scenes": len(scenes), "lambda": lam[k],
                            **{x: mean(v) for x, v in met[k].items()}, **gain[k]})
    # k = 20 CRC, the same splits for every row
    sp, C = mr.crc_splits(len(scenes), int(K["k"]), int(K["splits"]), int(K["split_seed"])), {}
    for k, r in R.items():
        C[k] = mr.crc_row(scenes, r, sp, float(K["alpha"]), sec)
        out["crc"].append({"rig": rig, "row": k, "k": int(K["k"]), "splits": len(sp),
                           "lambda_mean": mean(C[k]["lam"]), "no_lambda": int(np.isnan(C[k]["lam"]).sum()),
                           "loss": float(C[k]["loss"].mean()), "u_area": float(C[k]["u_area"].mean()),
                           "calibration_cost_u": float(U[k].mean() - C[k]["u_area"].mean()),
                           "gain_u": float((C[k]["u_area"] - C["road"]["u_area"]).mean())})
    # k = 0: one lambda from the two other rigs, equal weight per rig
    oth, share = [], []
    for o in (x for x in job["rigs"] if x != rig):
        S = load_scenes(job, o)
        oth += mr.make_row(S, [s.P["r_road"] for s in S], sec).bins(S, sec)
        share += [0.5 / len(S)] * len(S)
    l0 = pe.pool_lambda(oth, float(K["alpha"]), share)
    B = R["road"].bins(scenes, sec)
    out["crc"].append({"rig": rig, "row": "road", "k": 0, "splits": 1, "lambda_mean": l0, "no_lambda": 0,
                       "loss": float(np.mean([b.loss(l0) for b in B])),
                       "u_area": float(np.mean([mr.scene_u(s, d, None, l0, sec) for s, d in zip(scenes, R["road"].dil)]))})
    # error decomposition of row (ii) at its own lambda
    D = M["decomposition"]
    rec = mr.attribution(scenes, R["road"], R["oracle_plane"], R["oracle_scale_frame"],
                         [e["log_ratio"][s.idx] for s, e in zip(scenes, extra)], lam["road"], sec, float(D["front_min"]))
    shares, front = mr.class_shares(rec), mr.front_counts(scenes, rec)
    out["shares"] += [{"rig": rig, "stratum": "all", "violating_bins": len(rec), **shares, **strata_flags(rec)}]
    for name, f in strata(D):
        x = [r for r in rec if f(r)]
        out["shares"].append({"rig": rig, "stratum": name, "violating_bins": len(x), **mr.class_shares(x), **strata_flags(x)})
    # two kinds of unknown
    models = {g: load_npz(Path(J["probe"]) / "models" / f"{g}.npz") for g in GROUPS}
    E = mr.cell_errors(scenes, R["road"], {g: [p[f"cell_{g}"][s.idx] for s, p in zip(scenes, scores)] for g in GROUPS},
                       models, lam["road"], sec, math.log(float(M["cells"]["accurate_ratio"])), float(M["cells"]["cell_m"]))
    red = {}
    for g, e in E.items():
        for t in GROUPS:
            red[g, t] = mr.relative_reduction(e["geometry"], e[t], int(K["bootstrap"]), int(M["seed"]))
        out["cells"].append({"rig": rig, "bins": g, "cells": int(np.nansum(e["cells"])),
                             "scenes_scored": int(np.isfinite(e["geometry"]).sum()),
                             **{f"error_{t}": mean(e[t]) for t in ("geometry", *GROUPS)},
                             **{f"reduction_{t}{x}": red[g, t][i] for t in GROUPS for i, x in enumerate(("", "_lo", "_hi"))}})
    # sensitivity rows: every row re-calibrated, probes not re-trained
    drop, sus = {}, tuple(M["suspicious_scenes"])
    for v in SENSITIVITY:
        if v == "without_suspicious":
            i = [k for k, s in enumerate(scenes) if not s.name.startswith(sus)]
            S, sc = [scenes[k] for k in i], [scores[k] for k in i]
        else:
            S = load_scenes(job, rig, v)
            sc = None if v == "h03" else get(S, Path(J["probe"]) / "scores")
        R_ = build_rows(S, M, sec, sc, None, "r_road_h03" if v == "h03" else "r_road")
        l_, u_ = usability(S, R_, M, sec)
        G_ = gain_table(S, R_, l_, u_, M, sec)
        out["sens"] += [{"rig": rig, "variant": v, "row": k, "scenes": len(S), "lambda": l_[k], "u_area": float(u_[k].mean()),
                         **g} for k, g in G_.items()]
        if v == "without_suspicious":
            drop = {"gain_oracle": triple(G_["oracle_abstain_10"]), "gain_T": triple(G_["probe_T"])}
    rise = lambda x: mean(met["probe_T"][x]) - mean(met["road"][x])                                    # noqa: E731
    S = {"pool": len(scenes), "gain_oracle": triple(gain["oracle_abstain_10"]), "gain_T": triple(gain["probe_T"]),
         "gain_T_fixed_lambda": [gain["probe_T"][x] for x in ("gain_u", "gain_u_fixed_lo", "gain_u_fixed_hi")],
         "T_vs_iic": float((U["probe_T"] - U["road_conf"]).mean()), "T_vs_G": float((U["probe_T"] - U["probe_G"]).mean()),
         "crc_gain_T": float((C["probe_T"]["u_area"] - C["road"]["u_area"]).mean()), "d_path": rise("l_path"),
         "d_fan": rise("l_fan"), "visible_share": shares["radial"] + shares["missed"],
         "geo_error": mean(E["all"]["geometry"]), "cell_reduction_T": red["all", "T"],
         "cell_reduction_T_accurate": red["accurate", "T"], "drop": drop, "front_share_nan": front,
         "overtop_visible_share": float(sum(s.lab["overtop_hit"].sum() for s in scenes)
                                        / max(1.0, sum(s.lab["overtop_cells"].sum() for s in scenes)))}
    return rig, S, out, per, [{"rig": rig, **r} for r in rec]


def strata(D):
    e = [float(x) for x in D["range_edges_m"]]
    out = [(f"r_star_{a:g}_{b:g}", lambda r, a=a, b=b: a <= r["r_star"] < b or (b == e[-1] and r["r_star"] == b))
           for a, b in zip(e, e[1:])]
    w = [int(x) for x in D["segment_bins"]]
    return out + [(f"segment_{a}_{b - 1}", lambda r, a=a, b=b: a <= r["segment_bins"] < b) for a, b in zip(w, w[1:])]


def strata_flags(rec):
    """Weighted share of the violations each single test alone would explain (non-exclusive, plan 5.2), and the split of
    the radial class into common frame scale and local error."""
    w = np.array([r["weight"] for r in rec], dtype=float)
    f = lambda k: float((w * [r[k] for r in rec]).sum() / w.sum()) if w.sum() > 0 else NAN             # noqa: E731
    keys = ("is_occlusion", "is_plane", "is_frame_scale", "is_over_10pct", "is_over_50pct", "front_undefined")
    q = w * [r["class"] == "radial" for r in rec] if rec else w
    s = float((q * [r["radial_kind"] == "frame_scale" for r in rec]).sum() / q.sum()) if q.sum() > 0 else NAN
    return {k: f(k) for k in keys} | {"radial_frame_scale_share": s}


# ------------------------------------------------------------------------------------------- driver

def v2_job(repo, M, B, paths, rig, groups, feats, old, inputs):
    """Frames and stored 1D values of the V2 check: evenly spaced sampled frames of every scene."""
    n = int(M["v2"]["frames_per_scene"])
    if not n:
        return {g: {"frames": [], "stored": {}} for g in groups}
    fr = pinned_run(repo, M["inputs"]["av2_frames"], inputs) if rig == "av2" else None
    J = {j["group"]: [j["frames"][i] for i in mm.sample_frames(len(j["frames"]), n)]
         for j in rl.build_jobs(rig, M, B, paths, inputs, fr)}
    want = {(g, f["frame"]) for g, x in J.items() for f in x}
    st = {}
    for d, name, keys in ((feats, "features_per_frame.csv", ("plane_nx", "plane_ny", "plane_nz", "plane_c", "h_cal",
                                                             "f1_valid", "d_hat_road")),
                          (old, "labels_per_frame.csv", ("d_star_w10",))):
        for r in read_csv(d / name):
            if (r["group"], r["frame"]) in want:
                st.setdefault(r["group"], {}).setdefault(r["frame"], {}).update({k: r[k] for k in keys})
    return {g: {"frames": J[g], "stored": st[g]} for g in groups}


def main(argv=None, repo: Path = REPO) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles", nargs=3, required=True)
    ap.add_argument("--probes", nargs=3, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    sha = check_preregistration(repo, repo / PREREG, repo / CONFIG)
    M, paths, inputs = load_yaml(repo / CONFIG), load_yaml(repo / "configs" / "paths.yaml"), {}
    B, I = load_yaml(repo / M["base_config"]), M["inputs"]
    prof, probe = profile_runs(M, sha, [repo / x for x in a.profiles], inputs), {}
    for d in a.probes:
        rc = stage_run(repo / d, "m0_probe", sha, inputs, ("models", "scores"))
        if rc["profile_runs"] != {k: str(v) for k, v in prof.items()}:
            raise SystemExit(f"{d}: fitted on other profile runs")
        probe[rc["target"]] = (repo / d).resolve()
    if sorted(probe) != sorted(RIGS):
        raise SystemExit("need one probe run per target rig")
    rc = {"stage": "m0_eval", "config_file": CONFIG, "config_sha256": sha,
          "profile_runs": {k: str(v) for k, v in prof.items()}, "probe_runs": {k: str(v) for k, v in probe.items()}}
    with StageRun(repo, repo / paths["outputs_root"], "m0_eval", rc, inputs, int(M["seed"]), sys.argv) as run:
        R, jobs = {}, []
        for rig in RIGS:
            (run.dir / "oracle" / rig).mkdir(parents=True)
            lab, rows = label_run(repo, M, rig, inputs)
            cache, feats, old = (pinned_run(repo, I[k][rig], inputs) for k in ("cache", "features", "alpha0_labels"))
            check_file(feats / "features_per_frame.csv", I["features"][rig]["csv_sha256"], inputs)
            check_file(old / "labels_per_frame.csv", I["alpha0_labels"][rig]["csv_sha256"], inputs)
            R[rig] = {"labels": str(lab), "profiles": str(prof[rig]), "probe": str(probe[rig]), "rows": rows,
                      "oracle": str(run.dir / "oracle" / rig)}
            v2 = v2_job(repo, M, B, paths, rig, list(rows), feats, old, inputs)
            jobs += [{"rig": rig, "group": g, "rows": rows[g], "cache": str(cache), "cfg": M, "base": B, "paths": paths,
                      "labels": str(lab / "profiles" / f"{g}.npz"), "profile": str(prof[rig] / "profiles" / f"{g}.npz"),
                      "run_dir": str(run.dir), "v2": v2[g]} for g in rows]
        V = []
        with ProcessPoolExecutor(a.workers) as ex:
            for v, h in ex.map(regression_1d, jobs):
                V += v
                inputs.update(h)
            write_csv(run.dir / "v2_regression.csv", V)
            v2_ok = {r: bool([x for x in V if x["rig"] == r]) and all(x["exact"] for x in V if x["rig"] == r) for r in RIGS}
            run.log.info("V2 (1D regression, %d frames): %s", len(V), v2_ok)
            if V and not all(v2_ok.values()):
                raise RuntimeError("V2 failed: the new loaders do not reproduce the stored 1D values; no 2D result computed")
            run.log.info("oracle profiles: %d scenes", sum(1 for _ in ex.map(oracle_scene, jobs)))
        S, T, per, rec = {}, defaultdict(list), [], []
        with ProcessPoolExecutor(min(3, a.workers)) as ex:
            for rig, s, out, p, c in ex.map(evaluate_rig, [{"rig": r, "rigs": R, "cfg": M} for r in RIGS]):
                S[rig], per, rec = s | {"v2_ok": v2_ok[rig]}, per + p, rec + c
                for k, v in out.items():
                    T[k] += v
                run.log.info("%s evaluated: %d scenes", rig, s["pool"])
        G = mr.gates(S, M["gates"])
        for k, name in (("rows", "rows"), ("crc", "crc"), ("sens", "sensitivity"), ("shares", "attribution_shares"),
                        ("cells", "cells")):
            write_csv(run.dir / f"{name}.csv", T[k], list(dict.fromkeys(x for r in T[k] for x in r)))
        write_csv(run.dir / "per_scene.csv", per)
        write_csv(run.dir / "attribution.csv", rec)
        (run.dir / "decision.json").write_text(json.dumps(json_safe({"gates": G, "per_rig": S}), indent=1), encoding="utf-8")
        run.extra |= {"decision": G["decision"], "front_share_nan": {r: S[r]["front_share_nan"] for r in RIGS}}
        for r in RIGS:
            run.log.info("%s front_share NaN (treated as not occluded): %s", r, S[r]["front_share_nan"])
        run.log.info("decision: %s", json.dumps(json_safe(G)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
