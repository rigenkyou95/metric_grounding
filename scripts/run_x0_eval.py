"""X0 evaluation stage: LiDAR near distance d*, labels, corridor split, gates X0-a / X0-b, X0-c and X0-d (CPU).

Plan ``docs/x0/x0_precheck_plan.md`` v3 Sections 2.3, 3.1, 3.4 and 4-7 (D-A29), config
``configs/experiments/x0_precheck.yaml``, helpers in ``eval/x0_eval.py``. Evaluation side: reads LiDAR
(DDAD point clouds with the scene-JSON datum poses; KITTI Velodyne), the KITTI annotated depth and earlier
evaluation runs. Consumes the method-stage runs of ``scripts/run_x0_signals.py`` (hashes checked).

Usage (mg-repro):
    python scripts/run_x0_eval.py --signals ddad=outputs/<run> --signals kitti=outputs/<run> --workers 4
    smoke: the smoke signal runs, --name x0_eval_dev_smoke

Output: outputs/<YYYYMMDD-HHMMSS>_x0_eval_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    gt_per_frame.csv (d* per frame and corridor), eval_per_frame.csv (signals + d* + labels per frame and variant),
    x0a_rates.csv, x0a_split.csv, x0b_auroc.csv, x0c_conformal.csv, x0c_overlap.csv, x0d_expansion.csv,
    summary.json (gate verdicts and checks)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from metric_grounding.data.ddad import CAMERA, load_calibration, load_lidar, scene_frames, scene_json_path  # noqa: E402
from metric_grounding.data.kitti_annotated import AnnotatedDepth  # noqa: E402
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.kitti_raw import load_velodyne_bin  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.eval.crops import crop_mask  # noqa: E402
from metric_grounding.eval.metrics import compute_metrics, gt_valid_mask, positive_valid_mask  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/x0_precheck.yaml"
NAN = float("nan")
CORRIDORS = ("primary", "h03", "bin1")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def json_safe(x):
    """NaN / inf -> None (manifest.json is strict JSON); recursive over dicts and lists."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(p: Path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with open(p, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def corridors(G: dict):
    base = xc.Corridor(**G["corridor"])
    return {"primary": base, **{k: dataclasses.replace(base, **v) for k, v in G["sensitivity"].items()}}, \
        xc.Support(**G["support"])


# ------------------------------------------------------------------------------------------- per group (worker)

def work(job):
    """d* (three corridors), labels and split for one scene / drive; KITTI: annotated image-space Abs Rel."""
    ds, group, C = job["dataset"], job["group"], job["cfg"]
    E = C["evaluation"]
    cors, sup = corridors(C["geometry"])
    LP = E["lidar_plane"]
    hashes, gt_rows, out_rows = {}, [], []
    seed = int(C["seed"])
    if ds == "ddad":
        sdir = Path(job["ddad_root"]) / "ddad_train_val" / group
        frames = {fr.sample_idx: fr for fr in scene_frames(sdir)}
        hashes[str(scene_json_path(sdir))] = sha256_file(scene_json_path(sdir))
        calibs = {}
    else:
        calib = load_kitti_calib(Path(job["kitti_root"]) / group[:10])
        ann = AnnotatedDepth(job["annotated_zip"]) if job["annotated_zip"] else None
    for fkey, vrows in job["frames"].items():
        r0 = vrows[0]
        Hh, Ww = int(r0["height"]), int(r0["width"])
        if ds == "ddad":
            fr = frames[int(fkey)]
            if fr.calibration_key not in calibs:
                cp = sdir / "calibration" / f"{fr.calibration_key}.json"
                hashes[str(cp)] = sha256_file(cp)
                calibs[fr.calibration_key] = load_calibration(cp)
            intr = dict(calibs[fr.calibration_key].intrinsics[CAMERA])
            lp = sdir / fr.lidar
            hashes[str(lp)] = sha256_file(lp)
            X = xe.ddad_lidar_to_cam(load_lidar(lp), fr.T_world_lidar, fr.T_world_cam)
            fr_csv = job["frame_meta"][fkey]
            calib_plane = xc.plane_from_pitch_roll(math.radians(float(fr_csv["cam_pitch_deg"])),
                                                   math.radians(float(fr_csv["cam_roll_deg"])),
                                                   float(fr_csv["cam_height_m"]))
        else:
            intr = calib.intrinsics()
            vp = Path(job["kitti_root"]) / group[:10] / group / "velodyne_points" / "data" / f"{fkey}.bin"
            if not vp.is_file():
                gt_rows.append({"dataset": ds, "group": group, "frame": fkey, "lidar": "no_scan"})
                for r in vrows:
                    out_rows.append({**r, "gt_status": "no_scan"})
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
        g = {"dataset": ds, "group": group, "frame": fkey, "lidar": "ok", "plane_source": pl["source"],
             "plane_reason": pl["reason"], "plane_n_points": pl["n_points"], "plane_nx": pl["n"][0],
             "plane_ny": pl["n"][1], "plane_nz": pl["n"][2], "plane_c": pl["c"]}
        near = {}
        for name, cor in cors.items():
            near[name] = xe.lidar_near(X, intr, (Hh, Ww), plane, cor, sup)
            g[f"d_star_{name}"] = near[name]["d_star"]
            g[f"n_window_{name}"] = near[name]["n_window"]
        g["n_fov"] = near["primary"]["n_fov"]
        g["n_corridor"] = near["primary"]["n_corridor"]
        gt_rows.append(g)
        ann_gt = None
        if ds == "kitti" and ann is not None:
            ann_gt = ann.depth(group, fkey)
        for r in vrows:
            o = {**r, "gt_status": "ok", "plane_source": pl["source"]}
            for name, col in (("primary", "d_hat"), ("indep", "d_hat_indep"), ("h03", "d_hat_h03"),
                              ("bin1", "d_hat_bin1")):
                ds_name = "primary" if name == "indep" else name
                lab = xe.frame_labels(fnum(r[col]), near[ds_name]["d_star"], float(E["d_star_max_m"]),
                                      float(E["labels"]["log_primary"]), float(E["labels"]["log_secondary"]),
                                      float(E["labels"]["diff_m"]))
                suf = "" if name == "primary" else f"_{name}"
                o.update({f"d_star{suf}": near[ds_name]["d_star"], f"status{suf}": lab["status"],
                          f"danger{suf}": int(lab["danger"]), f"score{suf}": lab["score"],
                          f"phantom{suf}": int(lab["phantom"])})
                if name == "primary":
                    o.update(danger_015=int(lab["danger_015"]), danger_2m=int(lab["danger_2m"]))
            o["split_class"], o["split_f_in"], o["split_n"] = "", "", ""
            split_needed = xe.needs_split(o["status"], o["danger"])
            need_depth = split_needed or ann_gt is not None
            if need_depth:
                dp = Path(job["depth_runs"][r["variant"]]) / group / (f"{int(fkey):04d}.npz" if ds == "ddad"
                                                                     else f"{fkey}.npy")
                hashes[str(dp)] = sha256_file(dp)
                if ds == "ddad":
                    with np.load(dp) as z:
                        depth = z["depth"].astype(np.float32)
                else:
                    depth = np.load(dp).astype(np.float32)
                if split_needed:
                    if r["corridor_plane"] == "f1":
                        cp = (np.array([fnum(r["f1_nx"]), fnum(r["f1_ny"]), fnum(r["f1_nz"])]), fnum(r["f1_c"]))
                    else:
                        cp = (np.array([fnum(r["indep_nx"]), fnum(r["indep_ny"]), fnum(r["indep_nz"])]),
                              fnum(r["indep_c"]))
                    Xf = xe.fm_points_at(depth, near["primary"]["rows"], near["primary"]["cols"], intr,
                                         int(E["split"]["fm_window_px"]))
                    sp = xe.classify_overestimate(Xf, cp, cors["primary"], int(E["split"]["min_points"]))
                    o.update(split_class=sp["class"], split_f_in=sp["f_in"], split_n=sp["n"])
                if ann_gt is not None:
                    if ann_gt.shape != depth.shape:
                        raise RuntimeError(f"{group}/{fkey}: annotated shape differs")
                    m = gt_valid_mask(ann_gt) & positive_valid_mask(depth, 0.0) & crop_mask(*ann_gt.shape, "garg")
                    if m.sum() >= 50:
                        o["abs_rel_annotated"] = compute_metrics(ann_gt[m], depth[m])["AbsRel"]
            out_rows.append(o)
    if ds == "kitti" and ann is not None:
        ann.close()
    return ds, group, gt_rows, out_rows, hashes


# ------------------------------------------------------------------------------------------- aggregation

def rate_rows(rows, ds, variant, key_filter, label, label_col, groups_col, bs, extra=None):
    sel = [r for r in rows if key_filter(r)]
    vals = [float(r[label_col]) for r in sel]
    m, lo, hi = xe.cluster_bootstrap_rate(vals, [r[groups_col] for r in sel], int(bs["resamples"]), int(bs["seed"]))
    return {"dataset": ds, "variant": variant, "row": label, "n": len(sel), "positives": int(sum(vals)),
            "rate": m, "ci_lo": lo, "ci_hi": hi, **(extra or {})}


def x0a(rows_by, C):
    E = C["evaluation"]
    bs = E["bootstrap"]
    out = []
    bins = E["distance_bins_m"]
    yaw_bins = E["kitti_yaw_bins_deg"] + [float("inf")]
    for (ds, v), rows in sorted(rows_by.items()):
        ev = lambda r, s="": r.get(f"status{s}") in ("eval", "missed")  # noqa: E731
        out.append(rate_rows(rows, ds, v, ev, "log>0.10", "danger", "group", bs))
        out.append(rate_rows(rows, ds, v, ev, "log>0.15", "danger_015", "group", bs))
        out.append(rate_rows(rows, ds, v, ev, "diff>2m", "danger_2m", "group", bs))
        out.append(rate_rows(rows, ds, v, ev, "missed", "is_missed", "group", bs))
        out.append(rate_rows(rows, ds, v, lambda r: r.get("status") == "gt_empty", "phantom", "phantom", "group", bs))
        for s, lab in (("_indep", "sens_indep_plane_corridor"), ("_h03", "sens_h03"), ("_bin1", "sens_bin1")):
            out.append(rate_rows(rows, ds, v, lambda r, s=s: ev(r, s), f"{lab}:log>0.10", f"danger{s}", "group", bs))
        for a, b in zip(bins[:-1], bins[1:]):
            out.append(rate_rows(rows, ds, v, lambda r, a=a, b=b: ev(r) and a <= fnum(r["d_star"]) < b
                                 if b < bins[-1] else ev(r) and a <= fnum(r["d_star"]) <= b,
                                 f"d*[{a:g},{b:g}]:log>0.10", "danger", "group", bs))
        if ds == "kitti":
            for a, b in zip(yaw_bins[:-1], yaw_bins[1:]):
                out.append(rate_rows(rows, ds, v, lambda r, a=a, b=b: ev(r) and a <= abs(fnum(r["m4_rot_y_deg"])) < b,
                                     f"yaw[{a:g},{b:g}):log>0.10", "danger", "group", bs))
            out.append(rate_rows(rows, ds, v, lambda r: ev(r) and not math.isfinite(fnum(r["m4_rot_y_deg"])),
                                 "yaw_m4_invalid:log>0.10", "danger", "group", bs))
    return out


def x0a_split(rows_by):
    """Corridor split of the dangerous frames (plan 3.4) in three groups: all dangerous (eval + missed; a missed
    frame is often an obstacle that flew out of the FM corridor), eval only and missed only."""
    split_out = []
    groups = (("all_dangerous", ("eval", "missed")), ("eval_only", ("eval",)), ("missed_only", ("missed",)))
    for (ds, v), rows in sorted(rows_by.items()):
        for gname, st in groups:
            dang = [r for r in rows if r["status"] in st and int(r["danger"])]
            cnt = Counter(r["split_class"] for r in dang)
            for c in xe.SPLIT_CLASSES:
                split_out.append({"dataset": ds, "variant": v, "group": gname, "class": c, "n": cnt.get(c, 0),
                                  "share": cnt.get(c, 0) / len(dang) if dang else NAN, "n_dangerous": len(dang)})
    return split_out


SCORES = {"s_c": lambda r: fnum(r["s_c"]), "b_s1": lambda r: fnum(r["b_s1"]), "b_raw": lambda r: fnum(r["b_raw"]),
          "s_int": lambda r: fnum(r["s_int"]), "s_plane": lambda r: fnum(r["s_plane"]),
          "abs_s_c": lambda r: abs(fnum(r["s_c"])), "s_c_zero": lambda r: fnum(r.get("s_c_zero", "")),
          "s_c_v3": lambda r: fnum(r.get("s_c_v3", ""))}


def x0b(rows_by):
    out = []
    for (ds, v), rows in sorted(rows_by.items()):
        ev = [r for r in rows if r["status"] == "eval"]
        y = [bool(int(r["danger"])) for r in ev]
        grp = [r["group"] for r in ev]
        n_abst = Counter(r["s_c_abstain"] or "scored" for r in ev)
        n_abst3 = Counter(r.get("s_c_v3_abstain", "") or "scored" for r in ev)
        for name, fn in SCORES.items():
            s = [fn(r) for r in ev]
            w = xc.within_group_auroc(s, y, grp)
            pooled = xc.within_group_auroc(s, y, ["all"] * len(s))
            out.append({"dataset": ds, "variant": v, "score": name, "set": "own", "n_scored": int(np.isfinite(s).sum()),
                        "n_eval": len(ev), **w, "auroc_pooled": pooled["auroc"],
                        "abstain_counts": json.dumps(dict(n_abst)) if name == "s_c" else
                        (json.dumps(dict(n_abst3)) if name == "s_c_v3" else "")})
        common = [i for i, r in enumerate(ev) if math.isfinite(fnum(r["s_c"])) and math.isfinite(fnum(r["b_s1"]))]
        for name in ("s_c", "b_s1", "b_raw", "s_int", "s_plane"):
            s = [SCORES[name](ev[i]) for i in common]
            w = xc.within_group_auroc(s, [y[i] for i in common], [grp[i] for i in common])
            out.append({"dataset": ds, "variant": v, "score": name, "set": "common", "n_scored": len(common),
                        "n_eval": len(ev), **w, "auroc_pooled": NAN, "abstain_counts": ""})
    return out


def conformal_summary(recs):
    """Aggregate of test records (q, score, missed): violation over all; over the non-missed frames the share with
    q = +inf (d_safe = 0), the median of q - score with +inf included and over the finite ones only."""
    if not recs:
        return {"n_test": 0, "violation": NAN, "frac_d_safe_zero": NAN, "conservativeness_median": NAN,
                "conservativeness_finite_median": NAN, "n_not_missed": 0}
    viol = [s > q if math.isfinite(q) else math.isinf(s) for q, s, _ in recs]
    nm = [(q, s) for q, s, m in recs if not m]
    cons = [q - s for q, s in nm]
    fin = [c for c in cons if math.isfinite(c)]
    return {"n_test": len(recs), "violation": float(np.mean(viol)),
            "frac_d_safe_zero": float(np.mean([math.isinf(q) for q, _ in nm])) if nm else NAN,
            "conservativeness_median": float(np.median(cons)) if cons else NAN,
            "conservativeness_finite_median": float(np.median(fin)) if fin else NAN, "n_not_missed": len(nm)}


def conformal_rows(rows_by, C):
    """X0-c split conformal (plan 6). ``plain``: one q per fold; ``sc_tertiles``: q per S_c tertile of the
    calibration frames, frames without S_c (abstained or missed) in stratum ``none``; a total row and one row
    per stratum."""
    E = C["evaluation"]["conformal"]
    alpha = float(E["alpha"])
    out = []
    for (ds, v), rows in sorted(rows_by.items()):
        fr = [r for r in rows if r["status"] in ("eval", "missed")]
        groups = sorted({r["group"] for r in fr})
        if ds == "ddad":
            perm = np.random.default_rng(int(E["ddad_halves_seed"])).permutation(groups).tolist()
            half = len(perm) // 2
            A, B = set(perm[:half]), set(perm[half:])
            folds = [(A, B), (B, A)]
        else:
            folds = [(set(groups) - {g}, {g}) for g in groups]
        base = {"dataset": ds, "variant": v, "alpha": alpha, "folds": len(folds),
                "missed_share": float(np.mean([r["status"] == "missed" for r in fr])) if fr else NAN}
        for mode in ("plain", "sc_tertiles"):
            recs, qs = [], []
            for cal_g, test_g in folds:
                cal = [r for r in fr if r["group"] in cal_g]
                test = [r for r in fr if r["group"] in test_g]
                if not cal or not test:
                    continue
                if mode == "plain":
                    q = xe.conformal_q([float(r["score"]) for r in cal], alpha)
                    qs.append(q)
                    stratum = lambda r: "all"  # noqa: E731
                    qd = {"all": q}
                else:
                    sc = np.array([fnum(r["s_c"]) for r in cal])
                    cuts = np.percentile(sc[np.isfinite(sc)], [100 / 3, 200 / 3]) if np.isfinite(sc).sum() >= 3 \
                        else np.array([NAN, NAN])

                    def stratum(r, cuts=cuts):
                        s = fnum(r["s_c"])
                        if not math.isfinite(s) or not np.all(np.isfinite(cuts)):
                            return "none"
                        return "t1" if s <= cuts[0] else ("t2" if s <= cuts[1] else "t3")
                    qd = {st: xe.conformal_q([float(r["score"]) for r in cal if stratum(r) == st], alpha)
                          for st in ("t1", "t2", "t3", "none")}
                    qs.append(qd)
                for r in test:
                    st = stratum(r)
                    recs.append((st, qd[st], float(r["score"]), r["status"] == "missed"))
            out.append({**base, "mode": mode, "stratum": "total",
                        **conformal_summary([(q, s, m) for _, q, s, m in recs]),
                        "q_per_fold": json.dumps(qs, default=float)})
            if mode == "sc_tertiles":
                for st in ("t1", "t2", "t3", "none"):
                    out.append({**base, "mode": mode, "stratum": st,
                                **conformal_summary([(q, s, m) for t, q, s, m in recs if t == st]), "q_per_fold": ""})
    return out


def overlap_rows(rows_by, thr):
    out = []
    for (ds, v), rows in sorted(rows_by.items()):
        for col in ("abs_rel_image", "abs_rel_annotated"):
            sel = [r for r in rows if r["status"] in ("eval", "missed") and math.isfinite(fnum(r.get(col, "")))]
            if not sel:
                continue
            D = np.array([bool(int(r["danger"])) for r in sel])
            F = np.array([fnum(r[col]) > thr for r in sel])
            inter, union = int((D & F).sum()), int((D | F).sum())
            out.append({"dataset": ds, "variant": v, "image_metric": col, "n": len(sel), "n_danger": int(D.sum()),
                        "n_image_fail": int(F.sum()), "n_both": inter, "jaccard": inter / union if union else NAN,
                        "p_fail_given_danger": inter / D.sum() if D.sum() else NAN,
                        "p_danger_given_fail": inter / F.sum() if F.sum() else NAN})
    return out


def x0d_rows(rows_by, C):
    E = C["evaluation"]["expansion"]
    out = []
    for (ds, v), rows in sorted(rows_by.items()):
        if ds != "kitti":
            continue
        idx = {(r["group"], r["frame"]): r for r in rows}
        recs = []
        for r in rows:
            s = fnum(r.get("s_exp", ""))
            p = idx.get((r["group"], r.get("frame_s", "")))
            if not math.isfinite(s) or p is None or r["status"] != "eval" or p["status"] != "eval":
                continue
            dt = math.log(fnum(r["d_hat"]) / fnum(r["d_star"])) - math.log(fnum(p["d_hat"]) / fnum(p["d_star"]))
            recs.append((r, s, dt))
        n_exp = sum(math.isfinite(fnum(r.get("s_exp", ""))) for r in rows)
        le = np.array([abs(fnum(r["log_e_hat"])) for r in rows if math.isfinite(fnum(r.get("log_e_hat", "")))])
        base = {"dataset": ds, "variant": v, "n_s_exp": n_exp,
                "abs_log_e_hat_q": json.dumps([float(x) for x in np.percentile(le, [10, 50, 90])]) if le.size else ""}
        for g in sorted({r["group"] for r, _, _ in recs}):
            a = [(s, dt) for r, s, dt in recs if r["group"] == g]
            rho = spearmanr(*zip(*a)).correlation if len(a) >= 10 else NAN
            out.append({**base, "stratum": f"drive:{g}", "n": len(a), "spearman": rho})
        for fg in sorted({r["foe_group"] for r, _, _ in recs}):
            a = [(s, dt) for r, s, dt in recs if r["foe_group"] == fg]
            rho = spearmanr(*zip(*a)).correlation if len(a) >= 10 else NAN
            out.append({**base, "stratum": f"foe:{fg}", "n": len(a), "spearman": rho})
        s_all = np.array([s for _, s, _ in recs])
        out.append({**base, "stratum": "all_pooled", "n": len(recs),
                    "spearman": spearmanr(s_all, [dt for _, _, dt in recs]).correlation if len(recs) >= 10 else NAN,
                    "s_exp_q": json.dumps([float(x) for x in np.percentile(s_all, [10, 50, 90])]) if s_all.size else ""})
    del E
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signals", action="append", required=True, metavar="DATASET=RUN")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="x0_eval_dev")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    E = C["evaluation"]
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    csha = sha256_file(REPO / CONFIG)
    sig_runs, inputs = {}, {}
    for item in a.signals:
        ds, rd = item.split("=", 1)
        rd = (REPO / rd).resolve()
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        rc = load_yaml(rd / "config.yaml")
        if m["status"] != "completed" or rc["dataset"] != ds or rc["stage"] != "x0_signals":
            raise SystemExit(f"{rd}: not a completed x0_signals run of {ds}")
        if rc["config_sha256"] != csha:
            raise SystemExit(f"{rd}: produced with another version of {CONFIG}")
        if m["extra"]["signals_csv_sha256"] != sha256_file(rd / "signals_per_frame.csv"):
            raise SystemExit(f"{rd}: signals_per_frame.csv changed")
        sig_runs[ds] = (rd, rc)
        inputs[str(rd / "manifest.json")] = sha256_file(rd / "manifest.json")
        inputs[str(rd / "signals_per_frame.csv")] = m["extra"]["signals_csv_sha256"]

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("x0_eval")
    cfg = {"stage": "x0_eval", "config_file": CONFIG, "config_sha256": csha, "geometry": C["geometry"],
           "evaluation": E, "signals_runs": {k: str(v[0]) for k, v in sig_runs.items()},
           "preliminary_inputs": {"ddad": "road masks (Q-c option 1)"} if "ddad" in sig_runs else {}}
    dump_yaml(cfg, run_dir / "config.yaml")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO)
    status, summary = "failed", {}
    try:
        jobs = []
        m4 = {}
        epi = {}
        for ds, (rd, rc) in sig_runs.items():
            sig = read_csv(rd / "signals_per_frame.csv")
            by = defaultdict(lambda: defaultdict(list))
            for r in sig:
                by[r["group"]][r["frame"]].append(r)
            if ds == "ddad":
                fdir = (REPO / C["inputs"]["ddad"]["frames_run"]).resolve()
                inputs[str(fdir / "frames.csv")] = sha256_file(fdir / "frames.csv")
                meta = {(r["scene"], r["sample_idx"]): r for r in read_csv(fdir / "frames.csv")
                        if r["role"] == "development"}
            for g in sorted(by):
                job = {"dataset": ds, "group": g, "frames": dict(by[g]), "cfg": C, "depth_runs": rc["depth_runs"]}
                if ds == "ddad":
                    job.update(ddad_root=paths["e3_ddad"]["ddad_root"],
                               frame_meta={f: meta[(g, f)] for f in by[g]})
                else:
                    job.update(kitti_root=paths["kitti_raw_root"],
                               annotated_zip=paths["e2_0"]["kitti_depth_annotated_zip"]
                               if E["image_space"]["kitti_annotated"] else "")
                jobs.append(job)
            if ds == "kitti":
                if E["image_space"]["kitti_annotated"]:
                    az = Path(paths["e2_0"]["kitti_depth_annotated_zip"])
                    inputs[str(az)] = sha256_file(az)
                m4d = (REPO / C["inputs"]["kitti"]["m4_run"]).resolve()
                inputs[str(m4d / "per_frame.csv")] = sha256_file(m4d / "per_frame.csv")
                m4 = {(r["drive"], r["frame"]): r for r in read_csv(m4d / "per_frame.csv") if r["gap"] == "1"}
                ed = (REPO / E["expansion"]["epipole_run"]).resolve()
                inputs[str(ed / "signals_per_frame.csv")] = sha256_file(ed / "signals_per_frame.csv")
                vals = defaultdict(set)
                for r in read_csv(ed / "signals_per_frame.csv"):
                    if r["gap"] == "1":
                        vals[(r["drive"], r["frame"])].add((r["epipole_u"], r["epipole_v"]))
                bad = [k for k, s in vals.items() if len(s) != 1]
                summary["epipole_identical_across_variants"] = {"frames": len(vals), "mismatched": len(bad)}
                if bad:
                    raise RuntimeError(f"epipole differs across variants at {len(bad)} frames, e.g. {bad[0]}")
                epi = {k: next(iter(s)) for k, s in vals.items()}

        gt_rows, rows = [], []
        with ProcessPoolExecutor(a.workers) as ex:
            for ds, g, gr, orows, hs in ex.map(work, jobs):
                gt_rows += gr
                rows += orows
                inputs.update(hs)
                log.info("%s %s done (%d frames)", ds, g, len(gr))

        # image-space Abs Rel of earlier evaluation runs (X0-c)
        IS = E["image_space"]
        img = {}
        if "ddad" in sig_runs:
            p = (REPO / IS["ddad_run"]).resolve() / "decomp_per_frame.csv"
            inputs[str(p)] = sha256_file(p)
            img.update({("ddad", r["variant"], r["scene"], r["sample_idx"]): r["abs_rel"]
                        for r in read_csv(p) if r["range"] == "r80" and r["frame_valid"] == "1"})
        if "kitti" in sig_runs:
            p = (REPO / IS["kitti_run"]).resolve() / "decomp_per_frame.csv"
            inputs[str(p)] = sha256_file(p)
            img.update({("kitti", r["variant"], r["drive"], r["frame"]): r["abs_rel"]
                        for r in read_csv(p) if r["frame_valid"] == "1"})
        for r in rows:
            r["abs_rel_image"] = img.get((r["dataset"], r["variant"], r["group"], r["frame"]), "")
            r["is_missed"] = int(r.get("status") == "missed")
            if r["dataset"] == "kitti":
                mr = m4.get((r["group"], r["frame"]), {})
                r["m4_rot_y_deg"] = mr.get("m4_rot_y_deg", "") if mr.get("m4_valid") == "1" else ""
                eu, evv = epi.get((r["group"], r["frame"]), ("", ""))
                r["epipole_u"], r["epipole_v"] = eu, evv
                r["foe_group"] = xe.foe_group(fnum(r["win_u_median"]), fnum(r["win_v_median"]), fnum(eu), fnum(evv),
                                              int(r["width"]), int(r["height"]), E["expansion"]["foe_bins_px"],
                                              float(E["expansion"]["far_outside_widths"]))
        rows = [r for r in rows if r["gt_status"] == "ok"]
        rows_by = defaultdict(list)
        for r in rows:
            rows_by[(r["dataset"], r["variant"])].append(r)

        # F1 consistency with the reference runs (descriptive)
        f1chk = {}
        FR = E["f1_reference"]
        if "ddad" in sig_runs:
            p = (REPO / FR["ddad"]).resolve() / "signals_per_frame.csv"
            inputs[str(p)] = sha256_file(p)
            ref = {(r["variant"], r["scene"], r["sample_idx"]): r for r in read_csv(p)}
            f1chk["ddad"] = f1_compare([r for r in rows if r["dataset"] == "ddad"], ref,
                                       lambda r: (r["variant"], r["group"], r["frame"]))
        if "kitti" in sig_runs:
            for v, rd in FR["kitti"].items():
                p = (REPO / rd).resolve() / "per_frame.csv"
                inputs[str(p)] = sha256_file(p)
                ref = {(v, r["drive"], r["frame"]): r for r in read_csv(p)}
                f1chk[f"kitti:{v}"] = f1_compare([r for r in rows if r["dataset"] == "kitti" and r["variant"] == v],
                                                 ref, lambda r: (r["variant"], r["group"], r["frame"]))
        summary["f1_reference_check"] = f1chk

        rates = x0a(rows_by, C)
        split = x0a_split(rows_by)
        auroc = x0b(rows_by)
        conf = conformal_rows(rows_by, C)
        ovl = overlap_rows(rows_by, float(IS["abs_rel"]))
        exp = x0d_rows(rows_by, C)

        GA, GB = E["gates"]["a"], E["gates"]["b"]
        a_rates = {r["dataset"]: r["rate"] for r in rates if r["variant"] == GA["variant"] and r["row"] == "log>0.10"}
        summary["x0a"] = {"variant": GA["variant"], "rates": a_rates,
                          "verdict": xe.a_verdict(a_rates, float(GA["go"]), float(GA["no_go"]))}
        per = {}
        for ds in sig_runs:
            c = {r["score"]: r for r in auroc if r["dataset"] == ds and r["variant"] == GB["variant"]
                 and r["set"] == E["auroc_set"]}
            per[ds] = {"auroc": c["s_c"]["auroc"], "auroc_s1": c["b_s1"]["auroc"], "positives": c["s_c"]["positives"],
                       "groups": c["s_c"]["groups"]}
        summary["x0b"] = {"variant": GB["variant"], "set": E["auroc_set"], "per_dataset": per,
                          "verdict": xe.b_verdict(per, float(GB["auroc_min"]), float(GB["margin_over_s1"]),
                                                  int(GB["min_positives"]), int(GB["min_groups"]))}
        if set(sig_runs) != {"ddad", "kitti"}:
            summary["x0a"]["verdict"] = summary["x0b"]["verdict"] = "not_judged_single_dataset"
        if any(int(rc.get("limit_groups", 0) or 0) > 0 for _, rc in sig_runs.values()):
            summary["x0a"]["verdict"] = summary["x0b"]["verdict"] = "not_judged_smoke"
        summary["lidar"] = {ds: {"plane_source": dict(Counter(g.get("plane_source", "no_scan") for g in gt_rows
                                                              if g["dataset"] == ds)),
                                 "n_window_primary_q": [float(x) for x in np.percentile(
                                     [g["n_window_primary"] for g in gt_rows if g["dataset"] == ds
                                      and g.get("lidar") == "ok" and g["n_window_primary"] > 0] or [0], [5, 25, 50])]}
                            for ds in sig_runs}

        write_csv(run_dir / "gt_per_frame.csv", gt_rows,
                  sorted({k for g in gt_rows for k in g}, key=lambda k: (k not in ("dataset", "group", "frame"), k)))
        fields = list(rows[0]) if rows else ["empty"]
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        write_csv(run_dir / "eval_per_frame.csv", rows, fields)
        for fn, rr in (("x0a_rates.csv", rates), ("x0a_split.csv", split), ("x0b_auroc.csv", auroc),
                       ("x0c_conformal.csv", conf), ("x0c_overlap.csv", ovl), ("x0d_expansion.csv", exp)):
            flds = []
            for r in rr:
                flds += [k for k in r if k not in flds]
            write_csv(run_dir / fn, rr, flds or ["empty"])
        (run_dir / "summary.json").write_text(json.dumps(json_safe(summary), indent=1), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        ids = [f"{g['dataset']}/{g['group']}/{g['frame']}" for g in gt_rows]
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
        log.info("X0-a %s, X0-b %s", summary["x0a"], summary["x0b"])
    finally:
        manifest["extra"] = {"summary": json_safe(summary),
                             **({"eval_csv_sha256": sha256_file(run_dir / "eval_per_frame.csv")}
                                if (run_dir / "eval_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


def f1_compare(rows, ref, key):
    diffs, mism, n = [], 0, 0
    for r in rows:
        q = ref.get(key(r))
        if q is None:
            continue
        n += 1
        if str(q.get("f1_valid")) != str(r["f1_valid"]):
            mism += 1
            continue
        if r["f1_valid"] == "1":
            diffs.append(abs(fnum(q["f1_s"]) - fnum(r["f1_s"])))
    return {"n_compared": n, "validity_mismatch": mism, "max_abs_diff_s": max(diffs) if diffs else NAN}


if __name__ == "__main__":
    raise SystemExit(main())
