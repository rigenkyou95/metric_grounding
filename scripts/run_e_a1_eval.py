"""E-A1 evaluation: single-frame depth-plane pitch and scale on Eigen-697 (T5; evaluation stage).

Reads LiDAR-derived data (GT cache, O2, E1 oracle runs); every LiDAR-derived quantity is named
``oracle_*``. Design, rows, pixel sets and hypothesis rules: the experiment config
(``configs/experiments/e_a1_depth_plane.yaml``), which must be the config the method run used
(SHA256 checked).

Steps per frame:
1. M0 and the E1-6b oracle cameras (O1): re-run the frozen candidate; reproduction checks R1
   (every E1-6b per-frame value) and R3 (stored M0 ``s_geo``).
2. Oracle cameras of D-A11b (plane3d levels) and the per-frame O2 plane in M0.
3. O3 oracle scale / affine fits (E1 definition), check R2 against E1 ``h2_per_frame.csv``.
4. M2, M2-band, M2-McC from the method run; O2 variants of M2 (oracle height, oracle normal).
5. Metrics (standard_eigen, Garg crop, 1 < gt < 80, clip [1, 80]) per GT, pixel set and group.
Then HA1a / HA1b and descriptive tables with cluster-bootstrap intervals over drives.

Usage:
    python scripts/run_e_a1_eval.py --plane-run outputs/<plane_estimates>

Output: outputs/<YYYYMMDD-HHMMSS>_e_a1_eval/
    manifest.json, config.yaml, run.log, input_sha256.json, per_frame_metrics.csv,
    per_frame_geometry.csv, summary.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr, theilslopes  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.eval.bootstrap import cluster_bootstrap, ols_slope  # noqa: E402
from metric_grounding.eval.protocols import (STANDARD_EIGEN, evaluate_standard_frame,  # noqa: E402
                                             standard_eigen_mask)
from metric_grounding.geometry.alignment import rel_from_raw  # noqa: E402
from metric_grounding.geometry.candidate import compute_frame_candidate_with_anchors  # noqa: E402
from metric_grounding.geometry.depth_plane_fit import solve_ab_given_n  # noqa: E402
from metric_grounding.geometry.robust_fit import FITTERS, depth_from_fit, huber_fit  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

E16_LEVELS = ("fixed", "oracle_global", "oracle_date", "oracle_drive", "oracle_date_lodo")
P3D_LEVELS = ("oracle_date_plane3d", "oracle_drive_plane3d", "oracle_date_lodo_plane3d")
E16_METHODS = ("scale_legacy", "scale_huber", "affine_huber")
METRICS = ("AbsRel", "RMSE", "delta1")
GTS = ("monodepth2", "camz")
SETS = ("road_heldout", "road_heldout_allanchors", "all")
GROUPS = ("scale", "affine")
MIN_POINTS = 8
HA1A_THRESHOLD = 0.0646
HA1B_RHO_MIN = 0.3

# rows of the scale group, in table order; M0 = "m0" (= E1-6b level "fixed")
SCALE_ROWS = ("m0", "m2", "m2_band", "m2_mcc",
              "oracle_global", "oracle_date", "oracle_drive", "oracle_date_lodo",
              "oracle_date_plane3d", "oracle_drive_plane3d", "oracle_date_lodo_plane3d",
              "oracle_frame_plane_m0", "oracle_frame_plane_m2h", "oracle_frame_plane_p5_scale",
              "oracle_frame_scale")
AFFINE_ROWS = SCALE_ROWS + ("oracle_frame_affine", "oracle_frame_plane_p5_affine")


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
    return None if s in ("", None) else float(s)


def anchor_fits(anchors):
    """E1-6b ``anchor_fits`` (scripts/run_e1_oracle_extrinsics.py), unchanged."""
    a = [r for r in anchors if r["ratio_valid"] == 1]
    x = np.array([1.0 / r["z_geo"] for r in a])
    y = np.array([r["raw"] for r in a])
    res = {}
    for name, affine in (("scale_huber", False), ("affine_huber", True)):
        f = huber_fit(x, y, affine=affine, min_points=MIN_POINTS)
        res[name] = f if f is not None and f.a > 0 else None
    return res


def cameras_from_table(rows, levels, drives):
    """{level: {drive: (H, pitch_deg) or None}} from an extrinsics table (E1-6b layout)."""
    out = {lv: {d: None for d in drives} for lv in levels}
    for r in rows:
        lv, g = r["level"], r["group"]
        if lv not in out:
            continue
        cam = None if r.get("status") == "no_fit" or r["H"] == "" else (float(r["H"]),
                                                                       float(r["pitch_deg"]))
        targets = (drives if g == "all" else [d for d in drives if d[:10] == g]
                   if g not in drives else [g])
        for d in targets:
            out[lv][d] = cam
    return out


def check_equal(tag, got, ref_row, keys, failures):
    """Exact comparison of recomputed values with a stored CSV row (floats via repr)."""
    for k in keys:
        rv = ref_row.get(k, "")
        gv = got.get(k, "")
        gv = "" if gv is None else gv
        if rv == "" and gv == "":
            continue
        try:
            same = float(rv) == float(gv)
        except (TypeError, ValueError):
            same = str(rv) == str(gv)
        if not same:
            failures.append(f"{tag} {k}: ref {rv!r} got {gv!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plane-run", required=True)
    ap.add_argument("--config", default="configs/experiments/e_a1_depth_plane.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--name", default="e_a1_eval")
    args = ap.parse_args()

    paths = load_yaml(REPO / args.paths)
    cfg_path = (REPO / args.config).resolve()
    cfg = load_yaml(cfg_path)
    cfg_sha = sha256_file(cfg_path)
    plane_dir = (REPO / args.plane_run).resolve()
    plane_cfg = load_yaml(plane_dir / "config.yaml")
    if plane_cfg["experiment_config_sha256"] != cfg_sha:
        raise RuntimeError("the method run used a different experiment config")
    inp = cfg["inputs"]
    cand_dir = (REPO / inp["candidates_run"]).resolve()
    if Path(plane_cfg["candidates_run"]).resolve() != cand_dir:
        raise RuntimeError("the method run was not made from the configured candidate run")
    plane_inputs = json.loads((plane_dir / "input_sha256.json").read_text(encoding="utf-8"))
    e16_dir = (REPO / inp["e1_oracle_extrinsics_run"]).resolve()
    h2h3_dir = (REPO / inp["e1_h2h3_run"]).resolve()
    p3d_dir = (REPO / inp["plane3d_extrinsics_run"]).resolve()
    o2_dir = (REPO / inp["o2_run"]).resolve()
    gtc_dir = (REPO / inp["gt_cache_run"]).resolve()
    if Path(load_yaml(e16_dir / "config.yaml")["candidates_run"]).resolve() != cand_dir:
        raise RuntimeError("E1-6b run was not made from the configured candidate run")
    cand_cfg = load_yaml(cand_dir / "config.yaml")
    protocol = cand_cfg["protocol"]
    drives = list(cand_cfg["sequences"])
    H0 = float(cfg["camera_prior"]["H_m"])
    clip = float(cfg["camera_prior"]["raw_clip_min"])
    if H0 != protocol["camera"]["cam_height_m"] or protocol["camera"]["pitch_deg"] != 0.0:
        raise RuntimeError("camera prior differs from the candidate protocol")
    bs = cfg["statistics"]["bootstrap"]
    subsets = {k: [d for d in drives if d not in v]
               for k, v in cfg["evaluation"]["subsets"].items()}

    config = {"stage": "e_a1_eval", "experiment": "E-A1", "experiment_config": str(cfg_path),
              "experiment_config_sha256": cfg_sha, "experiment_config_content": cfg,
              "plane_run": str(plane_dir),
              "plane_manifest_sha256": sha256_file(plane_dir / "manifest.json"),
              "input_runs": {}, "paths": paths}
    for key, d in (("candidates", cand_dir), ("e1_oracle_extrinsics", e16_dir),
                   ("e1_h2h3", h2h3_dir), ("plane3d_extrinsics", p3d_dir), ("o2", o2_dir),
                   ("gt_cache", gtc_dir)):
        config["input_runs"][key] = {"dir": str(d),
                                     "manifest_sha256": sha256_file(d / "manifest.json")}
    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    log = logging.getLogger("run_e_a1_eval")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))
    dump_yaml(config, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=config, repo_root=REPO,
                              checkpoints={}, seed=int(bs["seed"]))
    status = "failed"
    consumed = {}

    def use(p: Path):
        consumed[str(p)] = sha256_file(p)
        return p

    try:
        e16_ext = read_csv(use(e16_dir / "extrinsics.csv"))
        e16_pf = {(r["level"], r["drive"], r["frame"]): r
                  for r in read_csv(use(e16_dir / "per_frame.csv"))}
        h2 = {}
        for r in read_csv(use(h2h3_dir / "h2_per_frame.csv")):
            if r["group"] == "oracle" and r["set"] == "road_heldout":
                h2[(r["drive"], r["frame"], r["gt"])] = r
        p3d_ext = read_csv(use(p3d_dir / "extrinsics_plane3d.csv"))
        o2 = {(r["drive"], r["frame"]): r for r in read_csv(use(o2_dir / "per_frame.csv"))}
        plane = {(r["drive"], r["frame"]): r for r in read_csv(use(plane_dir / "per_frame.csv"))}
        cams = cameras_from_table(e16_ext, E16_LEVELS[1:], drives)
        cams["fixed"] = {d: (H0, 0.0) for d in drives}
        cams.update(cameras_from_table(p3d_ext, P3D_LEVELS, drives))
        root = Path(paths["kitti_raw_root"])

        failures = []           # reproduction-check failures (R1, R2, R3)
        r_counts = {"R1_rows": 0, "R2_rows": 0, "R3_rows": 0}
        metric_rows, geo_rows = [], []
        for d in drives:
            date = d[:10]
            intr = load_kitti_calib(root / date).intrinsics()
            gtm = {"monodepth2": load_sparse_maps(use(gtc_dir / d / "monodepth2.npz")),
                   "camz": load_sparse_maps(use(gtc_dir / d / "legacy_v1.npz"))}
            for c in read_csv(use(cand_dir / d / "candidate_per_frame.csv")):
                fr = c["frame"]
                raw_p = cand_dir / d / "depth_rel" / f"{fr}.npy"
                msk_p = cand_dir / d / "masks" / f"{fr}.npz"
                for p in (raw_p, msk_p):
                    if use(p) and consumed[str(p)] != plane_inputs.get(str(p)):
                        raise RuntimeError(f"{p}: hash differs from the method run's input")
                raw = np.load(raw_p)
                m = np.load(msk_p)
                road, lane = m["road"], m["lane"]
                road_b = road > 0
                gts = {g: gtm[g].dense(fr) for g in GTS}
                rel64 = rel_from_raw(raw, clip).astype(np.float64)
                pr = plane[(d, fr)]
                o2r = o2.get((d, fr))
                o2ok = o2r is not None and o2r["status"] == "ok"

                # 1-2: candidate re-runs (M0, O1, plane3d, O2 in M0)
                cand = {}
                for lv in E16_LEVELS + P3D_LEVELS + ("oracle_frame_plane_m0",):
                    if lv == "oracle_frame_plane_m0":
                        cam = (float(o2r["H"]), float(o2r["pitch_deg"])) if o2ok else None
                    else:
                        cam = cams[lv][d]
                    if cam is None:
                        cand[lv] = None
                        continue
                    proto = copy.deepcopy(protocol)
                    proto["camera"]["cam_height_m"] = float(cam[0])
                    proto["camera"]["pitch_deg"] = float(cam[1])
                    row, anchors = compute_frame_candidate_with_anchors(fr, road, lane, raw,
                                                                        intr, proto)
                    cand[lv] = (row, anchors, cam)
                s_fixed = cand["fixed"][0]["s_geo"]
                r_counts["R3_rows"] += 1
                if str(s_fixed if s_fixed is not None else "") != c["s_geo"]:
                    failures.append(f"R3 {d}/{fr}: {s_fixed} vs {c['s_geo']}")
                excl16 = np.zeros(raw.shape, dtype=bool)
                for lv in E16_LEVELS:
                    if cand[lv] is not None:
                        for a in cand[lv][1]:
                            excl16[a["y"], a["x"]] = True
                excl_all = excl16.copy()
                for lv in P3D_LEVELS + ("oracle_frame_plane_m0",):
                    if cand[lv] is not None:
                        for a in cand[lv][1]:
                            excl_all[a["y"], a["x"]] = True
                held = {"road_heldout": road_b & ~excl16,
                        "road_heldout_allanchors": road_b & ~excl_all}

                # R1: E1-6b triple per level on the E1-6b pixel set
                for lv in E16_LEVELS:
                    ref = e16_pf.get((lv, d, fr))
                    if ref is None:
                        failures.append(f"R1 {lv} {d}/{fr}: no E1-6b row")
                        continue
                    r_counts["R1_rows"] += 1
                    v = cand[lv]
                    got = {"candidate_valid": 0 if v is None else v[0]["candidate_valid"]}
                    if v is not None:
                        got["H"], got["pitch_deg"] = v[2]
                    if v is None or not v[0]["candidate_valid"]:
                        got["status"] = "no_candidate"
                        check_equal(f"R1 {lv} {d}/{fr}", got, ref,
                                    ("candidate_valid", "status"), failures)
                        continue
                    got["s_geo"] = v[0]["s_geo"]
                    fits = anchor_fits(v[1])
                    preds = {"scale_legacy": float(v[0]["s_geo"]) * rel64}
                    for name, f in fits.items():
                        got[f"{name}_valid"] = int(f is not None)
                        if f is not None:
                            got[f"{name}_a"], got[f"{name}_b"] = f.a, f.b
                            preds[name] = depth_from_fit(raw, f.a, f.b)
                    if len(preds) == len(E16_METHODS):
                        got["status"] = "ok"
                        for gname in GTS:
                            g = np.where(held["road_heldout"], gts[gname], 0).astype(
                                gts[gname].dtype)
                            try:
                                rr = evaluate_standard_frame(g, preds, STANDARD_EIGEN)
                            except ValueError as exc:
                                got[f"{gname}_status"] = f"skipped: {exc}"
                                continue
                            got[f"{gname}_status"] = "ok"
                            got[f"{gname}_common_pixels"] = rr["common_pixels"]
                            got[f"{gname}_mask_sha256"] = rr["mask_sha256"]
                            for mth in E16_METHODS:
                                got[f"{gname}_{mth}_failed_frac"] = rr[f"{mth}_failed_frac"]
                                for kk in METRICS:
                                    got[f"{gname}_{mth}_{kk}"] = rr[f"{mth}_{kk}"]
                    else:
                        got["status"] = "fit_invalid"
                    keys = [k for k in ref if k not in ("level", "drive", "frame")]
                    check_equal(f"R1 {lv} {d}/{fr}", got, ref, keys, failures)

                # 3: O3 oracle fits (E1 definition) + R2
                o3 = {}
                for gname in GTS:
                    gt = gts[gname]
                    sel = (standard_eigen_mask(gt, STANDARD_EIGEN) & road_b & np.isfinite(raw)
                           & (raw > 0))
                    x = 1.0 / gt[sel].astype(np.float64)
                    y = raw[sel].astype(np.float64)
                    fs = FITTERS["huber"](x, y, affine=False, min_points=MIN_POINTS)
                    fa = FITTERS["huber"](x, y, affine=True, min_points=MIN_POINTS)
                    o3[gname] = {"scale": fs if fs is not None and fs.a > 0 else None,
                                 "affine": fa if fa is not None and fa.a > 0 else None}
                    ref = h2.get((d, fr, gname))
                    if ref is not None:
                        r_counts["R2_rows"] += 1
                        got = {}
                        for k, f in (("oracle_scale_huber", fs), ("oracle_affine_huber", fa)):
                            got[f"{k}_a"] = "" if f is None else f.a
                            got[f"{k}_b"] = "" if f is None else f.b
                            got[f"{k}_n"] = "" if f is None else f.n
                        check_equal(f"R2 {gname} {d}/{fr}", got, ref, list(got), failures)

                # 4: plane estimates and O2 variants
                scales = {}
                for lv in ("fixed",) + E16_LEVELS[1:] + P3D_LEVELS + ("oracle_frame_plane_m0",):
                    v = cand[lv]
                    if v is not None and v[0]["candidate_valid"]:
                        scales["m0" if lv == "fixed" else lv] = float(v[0]["s_geo"])
                if pr["m2_valid"] == "1":
                    scales["m2"] = float(pr["m2_a"])
                if pr["m2band_valid"] == "1":
                    scales["m2_band"] = float(pr["m2band_a"])
                if pr["mcc_valid"] == "1":
                    scales["m2_mcc"] = float(pr["mcc_s"])
                p5 = None
                if pr["m2_valid"] == "1":
                    cvec = np.array([float(pr["m2_fit_cx"]), float(pr["m2_fit_cy"]),
                                     float(pr["m2_fit_c0"])])
                    if abs(H0 * float(np.linalg.norm(cvec)) - float(pr["m2_a"])) > 1e-9 * float(
                            pr["m2_a"]):
                        raise RuntimeError(f"{d}/{fr}: stored M2 a does not match |c| H")
                    if o2ok:
                        H2 = float(o2r["H"])
                        n2 = np.array([float(o2r["nx"]), float(o2r["ny"]), float(o2r["nz"])])
                        scales["oracle_frame_plane_m2h"] = H2 * float(np.linalg.norm(cvec))
                        p5 = solve_ab_given_n(cvec, n2, H2)
                        if p5["a"] > 0:
                            scales["oracle_frame_plane_p5_scale"] = float(p5["a"])
                preds_s = {k: s * rel64 for k, s in scales.items()}
                if o3["monodepth2"]["scale"] is not None:
                    preds_s["oracle_frame_scale"] = depth_from_fit(
                        raw, o3["monodepth2"]["scale"].a, 0.0)
                preds_a = dict(preds_s)
                if o3["monodepth2"]["affine"] is not None:
                    f = o3["monodepth2"]["affine"]
                    preds_a["oracle_frame_affine"] = depth_from_fit(raw, f.a, f.b)
                if p5 is not None and p5["a"] > 0:
                    preds_a["oracle_frame_plane_p5_affine"] = depth_from_fit(raw, p5["a"],
                                                                             p5["b"])

                # 5: metrics. O3 rows are fitted per GT, so camz uses the camz oracle.
                for gname in GTS:
                    ps, pa = dict(preds_s), dict(preds_a)
                    if gname == "camz":
                        for k, grp in (("oracle_frame_scale", "scale"),
                                       ("oracle_frame_affine", "affine")):
                            f = o3["camz"][grp]
                            for dct in ((ps, pa) if grp == "scale" else (pa,)):
                                dct.pop(k, None)
                                if f is not None:
                                    dct[k] = depth_from_fit(raw, f.a, f.b)
                    for set_name in SETS:
                        gt = gts[gname]
                        g = gt if set_name == "all" else np.where(held[set_name], gt, 0).astype(
                            gt.dtype)
                        for group, p in (("scale", ps), ("affine", pa)):
                            out = {"drive": d, "date": date, "frame": fr, "gt": gname,
                                   "set": set_name, "group": group}
                            try:
                                rr = evaluate_standard_frame(g, p, STANDARD_EIGEN)
                            except ValueError as exc:
                                out["status"] = f"skipped: {exc}"
                                metric_rows.append(out)
                                continue
                            out["status"] = "ok"
                            out["gt_pixels"] = rr["gt_pixels"]
                            out["common_pixels"] = rr["common_pixels"]
                            for k in p:
                                out[f"{k}_failed_pixels"] = rr[f"{k}_failed_pixels"]
                                for kk in METRICS:
                                    out[f"{k}_{kk}"] = rr[f"{k}_{kk}"]
                            metric_rows.append(out)

                # geometry row
                geo = {"drive": d, "date": date, "frame": fr, "o2_status": o2r["status"]
                       if o2r else "missing"}
                for k in ("m2", "m2band", "mcc"):
                    geo[f"{k}_valid"] = int(pr[f"{k}_valid"])
                    if pr[f"{k}_valid"] == "1":
                        geo[f"{k}_pitch_rad"] = float(pr[f"{k}_pitch_rad"])
                        geo[f"{k}_roll_rad"] = float(pr[f"{k}_roll_rad"])
                if o2ok:
                    geo["o2_H"] = float(o2r["H"])
                    geo["o2_pitch_rad"] = math.radians(float(o2r["pitch_deg"]))
                    geo["o2_roll_rad"] = math.radians(float(o2r["roll_deg"]))
                for gname in GTS:
                    f = o3[gname]["affine"]
                    if f is not None:
                        geo[f"oracle_affine_{gname}_a"] = f.a
                        geo[f"oracle_affine_{gname}_b"] = f.b
                for k, s in scales.items():
                    geo[f"scale_{k}"] = s
                if p5 is not None:
                    geo["p5_a"], geo["p5_b"] = p5["a"], p5["b"]
                geo_rows.append(geo)
            log.info("%s done (%d frames so far, %d check failures)", d, len(geo_rows),
                     len(failures))

        (run_dir / "input_sha256.json").write_text(json.dumps(consumed, indent=1),
                                                   encoding="utf-8")
        write_csv(run_dir / "per_frame_metrics.csv", metric_rows)
        write_csv(run_dir / "per_frame_geometry.csv", geo_rows)
        checks = {"counts": r_counts, "failures": failures[:200],
                  "n_failures": len(failures), "passed": not failures}
        (run_dir / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
        if failures:
            for f in failures[:20]:
                log.error(f)
            raise RuntimeError(f"{len(failures)} reproduction-check failures; no E-A1 summary "
                               "is written (see checks.json)")
        log.info("reproduction checks passed: %s", r_counts)
        summary = summarize(metric_rows, geo_rows, subsets, bs)
        summary["checks"] = checks
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False),
                                              encoding="utf-8")
        h = summary["HA1a"]
        log.info("HA1a: M2 %.5f (threshold %.4f) -> %s; M0 %.5f, O1-date %.5f, gap fraction %.3f",
                 h["m2_fallback_m0"], HA1A_THRESHOLD, h["holds"], h["m0"], h["oracle_date"],
                 h["gap_fraction_o1_date"])
        hb = summary["HA1b"]
        log.info("HA1b: slope %.3f CI [%.3f, %.3f], rho %.3f, n %d -> %s", hb["slope"],
                 hb["slope_ci"][0], hb["slope_ci"][1], hb["spearman_rho"], hb["frames"],
                 hb["holds"])
        manifest["frame_list"] = {"count": len(geo_rows), "sha256": sha256_lines(
            [f"{r['drive']}/{r['frame']}" for r in geo_rows])}
        status = "completed"
    except Exception:
        log.exception("E-A1 evaluation failed")
        raise
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("run directory: %s (%s)", run_dir, status)
    return 0


# ----------------------------------------------------------------------------- summary

def _rows(metric_rows, gt, set_name, group):
    return {(r["drive"], r["frame"]): r for r in metric_rows if r["gt"] == gt
            and r["set"] == set_name and r["group"] == group and r["status"] == "ok"}


def _has(r, m):
    return f"{m}_AbsRel" in r


def _ci(frames, values, bs):
    v = np.asarray(values, dtype=np.float64)
    cl = [f[0] for f in frames]
    return cluster_bootstrap(cl, lambda i: float(np.mean(v[i])), bs["resamples"], bs["seed"])


def table(metric_rows, gt, set_name, group, rows, drives, bs, with_ci=False):
    """Per row: frames = F_A (M0 and oracle_date present) with the row present; means of the
    row, M0, M2 and oracle_date on those frames; gap fractions."""
    R = _rows(metric_rows, gt, set_name, group)
    fa = [k for k, r in R.items() if k[0] in drives and _has(r, "m0") and _has(r, "oracle_date")]
    out = {"F_A_frames": len(fa)}
    for m in rows:
        fr = [k for k in fa if _has(R[k], m)]
        s = {"frames": len(fr)}
        if fr:
            for kk in METRICS:
                s[kk] = float(np.mean([R[k][f"{m}_{kk}"] for k in fr]))
            for ref in ("m0", "m2", "oracle_date", "oracle_date_plane3d"):
                both = [k for k in fr if _has(R[k], ref)]
                if both:
                    s[f"{ref}_AbsRel_same_frames"] = float(np.mean([R[k][f"{ref}_AbsRel"]
                                                                    for k in both]))
                    s[f"{ref}_same_frames"] = len(both)
            m0 = s.get("m0_AbsRel_same_frames")
            for ref in ("oracle_date", "oracle_date_plane3d"):
                both = [k for k in fr if _has(R[k], ref)]
                if both:
                    a_m = float(np.mean([R[k][f"{m}_AbsRel"] for k in both]))
                    a_0 = float(np.mean([R[k]["m0_AbsRel"] for k in both]))
                    a_o = float(np.mean([R[k][f"{ref}_AbsRel"] for k in both]))
                    s[f"gap_fraction_vs_{ref}"] = (a_0 - a_m) / (a_0 - a_o) if a_0 != a_o \
                        else None
            if m0 is not None:
                s["rel_change_vs_m0"] = (m0 - s["AbsRel"]) / m0
            if with_ci and m in ("m2", "m2_mcc", "m2_band", "m0", "oracle_date"):
                s["AbsRel_ci"] = _ci(fr, [R[k][f"{m}_AbsRel"] for k in fr], bs)
                if m != "m0":
                    s["minus_m0_ci"] = _ci(fr, [R[k][f"{m}_AbsRel"] - R[k]["m0_AbsRel"]
                                                for k in fr], bs)
        out[m] = s
    return out


def summarize(metric_rows, geo_rows, subsets, bs):
    out = {"tables": {}, "per_date": {}, "validity": {}}
    all_drives = subsets["all"]
    G = {(r["drive"], r["frame"]): r for r in geo_rows}
    for k in ("m2", "m2band", "mcc"):
        out["validity"][k] = int(sum(r[f"{k}_valid"] for r in geo_rows))
    out["validity"]["frames"] = len(geo_rows)
    out["validity"]["o2_ok"] = int(sum(r["o2_status"] == "ok" for r in geo_rows))
    for sub, drives in subsets.items():
        for gt in GTS:
            for set_name in SETS:
                for group in GROUPS:
                    rows = SCALE_ROWS if group == "scale" else AFFINE_ROWS
                    primary = (sub == "all" and gt == "monodepth2" and group == "scale"
                               and set_name == "road_heldout")
                    out["tables"][f"{sub}|{gt}|{set_name}|{group}"] = table(
                        metric_rows, gt, set_name, group, rows, drives, bs, with_ci=primary)

    # HA1a (primary table)
    R = _rows(metric_rows, "monodepth2", "road_heldout", "scale")
    fa = sorted(k for k, r in R.items() if _has(r, "m0") and _has(r, "oracle_date"))
    inval = [k for k in fa if not _has(R[k], "m2")]
    m2_fb = [R[k]["m2_AbsRel"] if _has(R[k], "m2") else R[k]["m0_AbsRel"] for k in fa]
    fi = [k for k in fa if _has(R[k], "m2")]
    m0 = float(np.mean([R[k]["m0_AbsRel"] for k in fa]))
    od = float(np.mean([R[k]["oracle_date_AbsRel"] for k in fa]))
    fb = float(np.mean(m2_fb))
    inter = float(np.mean([R[k]["m2_AbsRel"] for k in fi])) if fi else None
    p3 = [k for k in fa if _has(R[k], "oracle_date_plane3d")]
    ha = {"frames": len(fa), "m2_invalid_frames": len(inval),
          "m2_invalid_list": [f"{a}/{b}" for a, b in inval],
          "m0": m0, "oracle_date": od, "m2_fallback_m0": fb, "m2_intersection": inter,
          "m0_intersection": float(np.mean([R[k]["m0_AbsRel"] for k in fi])) if fi else None,
          "threshold": HA1A_THRESHOLD,
          "gap_fraction_o1_date": (m0 - fb) / (m0 - od),
          "plane3d_date_frames": len(p3)}
    if p3:
        a0 = float(np.mean([R[k]["m0_AbsRel"] for k in p3]))
        ap = float(np.mean([R[k]["oracle_date_plane3d_AbsRel"] for k in p3]))
        am = float(np.mean([R[k]["m2_AbsRel"] if _has(R[k], "m2") else R[k]["m0_AbsRel"]
                            for k in p3]))
        ha.update({"plane3d_date": ap, "gap_fraction_plane3d_date": (a0 - am) / (a0 - ap)})
    ha["holds"] = bool(fb <= HA1A_THRESHOLD and (inter is None or inter <= HA1A_THRESHOLD))
    ha["m2_ci"] = _ci(fa, m2_fb, bs)
    ha["m2_minus_m0_ci"] = _ci(fa, [a - R[k]["m0_AbsRel"] for a, k in zip(m2_fb, fa)], bs)
    num_ = [R[k]["m0_AbsRel"] - b for b, k in zip(m2_fb, fa)]
    den_ = [R[k]["m0_AbsRel"] - R[k]["oracle_date_AbsRel"] for k in fa]
    nv, dv = np.asarray(num_), np.asarray(den_)
    ha["gap_fraction_o1_date_ci"] = cluster_bootstrap(
        [k[0] for k in fa], lambda i: float(nv[i].sum() / dv[i].sum()) if dv[i].sum() != 0
        else float("nan"), bs["resamples"], bs["seed"])
    out["HA1a"] = ha

    # per-date table (primary set)
    for date in sorted({k[0][:10] for k in fa}):
        fd = [k for k in fa if k[0][:10] == date]
        s = {"frames": len(fd), "drives": len({k[0] for k in fd})}
        for m in SCALE_ROWS:
            ff = [k for k in fd if _has(R[k], m)]
            if ff:
                s[m] = float(np.mean([R[k][f"{m}_AbsRel"] for k in ff]))
                s[f"{m}_frames"] = len(ff)
        out["per_date"][date] = s

    # HA1b
    out["HA1b"] = ha1b(G, "m2", "camz", "o2", bs)
    out["HA1b_descriptive"] = {
        "monodepth2_oracle_o2_H": ha1b(G, "m2", "monodepth2", "o2", bs),
        "camz_oracle_H_1.65": ha1b(G, "m2", "camz", 1.65, bs),
        "m2_band": ha1b(G, "m2band", "camz", "o2", bs),
        "m2_mcc": ha1b(G, "mcc", "camz", "o2", bs),
    }
    out["pitch_roll_vs_o2"] = {k: angle_errors(G, k) for k in ("m2", "m2band", "mcc")}
    return out


def ha1b(G, method, gt, height, bs):
    keys = sorted(k for k, r in G.items() if r.get(f"{method}_valid") == 1
                  and r["o2_status"] == "ok" and f"oracle_affine_{gt}_a" in r)
    if len(keys) < 3:
        return {"frames": len(keys), "holds": None}
    y = np.array([G[k][f"{method}_pitch_rad"] - G[k]["o2_pitch_rad"] for k in keys])
    Hs = np.array([G[k]["o2_H"] if height == "o2" else float(height) for k in keys])
    x = Hs * np.array([G[k][f"oracle_affine_{gt}_b"] / G[k][f"oracle_affine_{gt}_a"]
                       for k in keys])
    slope = ols_slope(x, y)
    ci = cluster_bootstrap([k[0] for k in keys], lambda i: ols_slope(x[i], y[i]),
                           bs["resamples"], bs["seed"])
    rho = float(spearmanr(x, y).correlation)
    ts = theilslopes(y, x)
    intercept = float(np.mean(y) - slope * np.mean(x))
    res = {"frames": len(keys), "slope": slope, "slope_ci": [ci["lo"], ci["hi"]],
           "slope_ci_dropped": ci["dropped"], "intercept_rad": intercept,
           "spearman_rho": rho, "theil_sen_slope": float(ts[0]),
           "median_y_deg": float(np.degrees(np.median(y))),
           "median_x_deg": float(np.degrees(np.median(x))),
           "r2": float(np.corrcoef(x, y)[0, 1] ** 2)}
    res["holds"] = bool(ci["lo"] <= 1.0 <= ci["hi"] and rho >= HA1B_RHO_MIN)
    res["per_date"] = {}
    for date in sorted({k[0][:10] for k in keys}):
        sel = np.array([k[0][:10] == date for k in keys])
        res["per_date"][date] = {"frames": int(sel.sum()),
                                 "median_y_deg": float(np.degrees(np.median(y[sel]))),
                                 "median_x_deg": float(np.degrees(np.median(x[sel])))}
    return res


def angle_errors(G, method):
    keys = [k for k, r in G.items() if r.get(f"{method}_valid") == 1 and r["o2_status"] == "ok"]
    if not keys:
        return {"frames": 0}
    dp = np.degrees([G[k][f"{method}_pitch_rad"] - G[k]["o2_pitch_rad"] for k in keys])
    dr = np.degrees([G[k][f"{method}_roll_rad"] - G[k]["o2_roll_rad"] for k in keys])
    out = {"frames": len(keys), "pitch_median_err_deg": float(np.median(dp)),
           "pitch_median_abs_err_deg": float(np.median(np.abs(dp))),
           "roll_median_err_deg": float(np.median(dr)),
           "roll_median_abs_err_deg": float(np.median(np.abs(dr))), "per_date": {}}
    for date in sorted({k[0][:10] for k in keys}):
        sel = np.array([k[0][:10] == date for k in keys])
        out["per_date"][date] = {"frames": int(sel.sum()),
                                 "pitch_bias_deg": float(np.median(dp[sel])),
                                 "pitch_median_abs_deg": float(np.median(np.abs(dp[sel]))),
                                 "roll_bias_deg": float(np.median(dr[sel]))}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
