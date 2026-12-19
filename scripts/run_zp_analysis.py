"""Zp analysis: Zp-a failure rates, Zp-B anchor certificate, Zp-C cross-view monitors, Z-C3 (CPU, evaluation side).

Plan ``docs/z/zp_plan.md`` v2 Sections 2.4-2.6 (D-A30), config ``configs/experiments/zp_precheck.yaml`` (``analysis``),
probes ``eval/zp_probe.py``. Exploratory, development data only. Consumes, per dataset, one ``run_zp_infer.py`` run
(pooled features), the ``run_zp_signals.py`` and ``run_zp_eval.py`` runs made from it (manifests and CSVs hashed; both
must name the same infer manifest).

- Zp-a: rates of structure, pose and scale failure per dataset (cluster bootstrap over scenes / drives).
- Zp-B: (a) p90 over windows of |log(s_anchor_w / s*) - m_D| <= 0.05 on both datasets (m_D = dataset median);
  (b) |median log(s* c_fm_w / c_lidar_w)| <= 0.015 on both; c_fm_ref rows as the ablation; descriptive rows.
- Zp-C, per primary label (structure, pose): monitors M_probe (main layer = final multi-view layer; DDAD -> KITTI and
  KITTI -> DDAD) and M_cos (both datasets); encoder controls E_probe / E_cos; baselines -mean / -min conf (better one),
  B_raw (better sign), B2 probe; the five pass conditions of plan 2.5; permutation null (200 unstratified scene-block
  permutations of the training labels, lambda reselected) for the probes; length-confound control.
- Z-C3 (negative control, not a gate): main-layer and scale-token probes for the scale failure against
  |log msf - median| and the reference view's median log depth (better sign).

Usage (mg-repro):
    python scripts/run_zp_analysis.py --infer ddad=<run> --infer kitti=<run> --signals ddad=<run> \
        --signals kitti=<run> --eval ddad=<run> --eval kitti=<run>

Output: outputs/<YYYYMMDD-HHMMSS>_zp_analysis_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    windows.csv (joined table), zpa_rates.csv, zpb.csv, zpc_auroc.csv, zpc_checks.csv, zpc_permutation_null.csv,
    zc3.csv, summary.json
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
from pathlib import Path  # noqa: E402
from typing import Sequence  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval import zp_probe as zpp  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, auroc_ci  # noqa: E402
from metric_grounding.eval.x0_eval import cluster_bootstrap_rate  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.x0_corridor import within_group_auroc  # noqa: E402

CONFIG = "configs/experiments/zp_precheck.yaml"
DS = ("ddad", "kitti")
NAN = float("nan")
FEATS = {"main": "f_mv_final", "enc": "f_encoder", "mv_7": "f_mv_7", "mv_11": "f_mv_11"}


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def read_csv(p: Path) -> list:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def checked(run: Path, stage: str, ds: str, csvs: Sequence, inputs: dict) -> dict:
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if (m["status"] != "completed" or m["config"]["stage"] != stage or m["config"]["dataset"] != ds
            or m["config"].get("limit_groups")):
        raise SystemExit(f"{run}: not a completed {stage} {ds} run")
    inputs[str(run / "manifest.json")] = sha256_file(run / "manifest.json")
    for fn in csvs:
        h = sha256_file(run / fn)
        if m["extra"][fn.replace(".", "_") + "_sha256"] != h:
            raise SystemExit(f"{run / fn}: SHA256 differs from its manifest")
        inputs[str(run / fn)] = h
    return m


def load_dataset(ds: str, runs: dict, C: dict, inputs: dict) -> dict:
    inf, sig, ev = runs["infer"][ds], runs["signals"][ds], runs["eval"][ds]
    im = json.loads((inf / "manifest.json").read_text(encoding="utf-8"))
    if im["status"] != "completed" or im["config"]["smoke"] or im["config"]["dataset"] != ds:
        raise SystemExit(f"{inf}: not a completed full {ds} infer run")
    h_inf = sha256_file(inf / "manifest.json")
    inputs[str(inf / "manifest.json")] = h_inf
    sm = checked(sig, "zp_signals", ds, ["signals_per_window.csv", "anchor_per_view.csv"], inputs)
    em = checked(ev, "zp_eval", ds, ["labels_per_window.csv", "lidar_plane_per_frame.csv"], inputs)
    for m, r in ((sm, sig), (em, ev)):
        if m["config"]["infer_manifest_sha256"] != h_inf:
            raise SystemExit(f"{r}: made from another infer run")
    sigs = {(r["group"], r["t"]): r for r in read_csv(sig / "signals_per_window.csv")}
    labs = {(r["group"], r["t"]): r for r in read_csv(ev / "labels_per_window.csv")}
    if set(sigs) != set(labs):
        raise SystemExit(f"{ds}: signal and label windows differ")
    keys = sorted(sigs, key=lambda k: (k[0], int(k[1])))
    T = {"group": np.array([k[0] for k in keys], dtype=object), "t": [k[1] for k in keys]}
    for col in ("c_fm_w", "c_fm_ref", "s_anchor_w", "s_anchor_ref", "H_cal", "conf_mean", "conf_min", "mvconf_mean",
                "mvconf_min", "b_raw", "logdepth_ref", "log_msf", "m_cos", "e_cos", "cos_mv_7", "cos_mv_11",
                "b2_lum_mean", "b2_lap_var", "b2_sat_frac"):
        T[col] = np.array([fnum(sigs[k][col]) for k in keys])
    for col in ("s_star", "log_s_star", "scale_fail", "struct_absrel", "struct_fail", "struct_fail_sens",
                "e_R_max_deg", "e_t_max_deg", "n_t_evaluable", "pose_fail", "pose_fail_sens", "c_lidar_w"):
        T[col] = np.array([fnum(labs[k][col]) for k in keys])
    feats = {n: [] for n in list(FEATS) + ["scale_token"]}
    for g, t in keys:
        p = inf / "windows" / g / f"{t}.npz"
        b = p.read_bytes()
        inputs[str(p)] = sha256_bytes(b)
        with np.load(io.BytesIO(b)) as z:
            for n, k in FEATS.items():
                feats[n].append(z[k].astype(np.float64).mean(axis=0))      # window feature = mean over views
            feats["scale_token"].append(z["f_scale_token"].astype(np.float64))
    T["feat"] = {n: np.stack(v) for n, v in feats.items()}
    T["b2"] = np.column_stack([T["b2_lum_mean"], T["b2_lap_var"], T["b2_sat_frac"]])
    if ds == "ddad":                       # 50-frame scenes (length-confound control); windows per scene from counts
        n_frames = {}
        for r in read_csv(REPO / C["inputs"]["ddad"]["frames_run"] / "frames.csv"):
            if r["role"] == "development":
                n_frames[r["scene"]] = n_frames.get(r["scene"], 0) + 1
        T["is50"] = np.array([n_frames[g] == 50 for g in T["group"]])
    return T


# ------------------------------------------------------------------------------------------------ statistics

def oriented_auroc(score: np.ndarray, y: np.ndarray, both: bool) -> tuple:
    """(AUROC, sign) of +score, or the better of +/-score when ``both``."""
    a = auroc(score, y)
    if both and math.isfinite(a) and 1 - a > a:
        return 1 - a, -1
    return a, 1


def auroc_block(score, y, groups, K: dict, seed_off: int = 0) -> dict:
    ci = auroc_ci(score, y, groups, int(K["bootstrap"]["resamples"]), int(K["bootstrap"]["seed"]) + seed_off)
    wg = within_group_auroc(score, y, groups)
    s, yb, g = np.asarray(score, dtype=np.float64), np.asarray(y, dtype=bool), np.asarray(groups, dtype=object)
    ok = np.isfinite(s)
    # positives of the groups that contribute (positive, negative) pairs (x0_corridor returns all positives)
    pos_in_pairs = sum(int(np.sum(yb[ok & (g == k)])) for k in np.unique(g[ok])
                       if yb[ok & (g == k)].any() and (~yb[ok & (g == k)]).any())
    return {"auroc": float(ci["estimate"]), "ci_lo": float(ci["lo"]), "ci_hi": float(ci["hi"]),
            "within_auroc": wg["auroc"], "within_groups": wg["groups"], "within_positives": pos_in_pairs,
            "n": int(len(y)), "positives": int(np.sum(y))}


def probe_transfer(Xs, ys, gs, Xt, A: dict, src: str) -> tuple:
    K = A["probe"]
    folds = zpp.group_folds(gs, int(K["folds"][src]), int(K["fold_seed"]))
    cv = zpp.ProbeCV(Xs, folds, K["lambdas"], int(K["pca_dim"]))
    m = cv.fit(ys)
    return cv.predict(m, Xt), m, cv


# ------------------------------------------------------------------------------------------------ main parts

def zpa(D: dict, A: dict) -> list:
    rows = []
    for ds, T in D.items():
        for lab in ("struct_fail", "struct_fail_sens", "pose_fail", "pose_fail_sens", "scale_fail"):
            v = T[lab]
            ok = np.isfinite(v)
            m, lo, hi = cluster_bootstrap_rate(v[ok], T["group"][ok], int(A["bootstrap"]["resamples"]),
                                               int(A["bootstrap"]["seed"]))
            rows.append({"dataset": ds, "label": lab, "n": int(ok.sum()), "rate": m, "ci_lo": lo, "ci_hi": hi})
        ev = T["n_t_evaluable"]
        rows.append({"dataset": ds, "label": "e_t_evaluable_window_frac", "n": int(len(ev)),
                     "rate": float(np.mean(ev > 0)), "ci_lo": NAN, "ci_hi": NAN})
        rows.append({"dataset": ds, "label": "e_t_evaluable_views_mean", "n": int(len(ev)),
                     "rate": float(np.mean(ev)), "ci_lo": NAN, "ci_hi": NAN})
    return rows


def zpb(D: dict, A: dict) -> tuple:
    B = A["zp_b"]
    rows, ok_a, ok_b = [], {}, {}
    for ds, T in D.items():
        n = len(T["s_star"])
        for tag, s_anchor, c_fm in (("window", T["s_anchor_w"], T["c_fm_w"]), ("ref", T["s_anchor_ref"],
                                                                              T["c_fm_ref"])):
            m = np.isfinite(s_anchor) & np.isfinite(T["s_star"])
            x = np.log(s_anchor[m] / T["s_star"][m])
            mD = float(np.median(x)) if m.any() else NAN
            p90 = float(np.quantile(np.abs(x - mD), 0.90)) if m.any() else NAN
            mb = m & np.isfinite(c_fm) & np.isfinite(T["c_lidar_w"])
            geo = np.log(T["s_star"][mb] * c_fm[mb] / T["c_lidar_w"][mb])
            const = np.log(T["H_cal"][mb] / T["c_lidar_w"][mb])
            med_geo = float(np.median(geo)) if mb.any() else NAN
            r = {"dataset": ds, "anchor": tag, "windows": n, "anchor_available": int(np.isfinite(s_anchor).sum()),
                 "with_s_star": int(m.sum()), "m_D": mD, "p90_abs_dev": p90,
                 "a_pass": int(p90 <= float(B["p90_max"])) if math.isfinite(p90) else "",
                 "with_c_lidar": int(mb.sum()), "median_log_geom_bias": med_geo,
                 "b_pass": int(abs(med_geo) <= float(B["geom_bias_max"])) if math.isfinite(med_geo) else "",
                 "median_log_dataset_const": float(np.median(const)) if mb.any() else NAN,
                 "p50_abs_log_s_star": float(np.quantile(np.abs(T["log_s_star"][m]), 0.5)) if m.any() else NAN,
                 "p90_abs_log_s_star": float(np.quantile(np.abs(T["log_s_star"][m]), 0.9)) if m.any() else NAN,
                 "p50_abs_dev": float(np.quantile(np.abs(x - mD), 0.5)) if m.any() else NAN}
            rows.append(r)
            if tag == "window":
                ok_a[ds], ok_b[ds] = r["a_pass"] == 1, r["b_pass"] == 1
    return rows, {"a": all(ok_a.values()), "b": all(ok_b.values()),
                  "pass": all(ok_a.values()) and all(ok_b.values())}


def zpc(D: dict, A: dict, log) -> tuple:
    K = A["zp_c"]
    auc_rows, checks, null_rows = [], [], []
    rng = np.random.default_rng(int(A["permutation"]["seed"]))
    passed = []
    for lab in K["labels"]:
        Y = {ds: D[ds][lab] for ds in DS}
        M = {ds: np.isfinite(Y[ds]) for ds in DS}
        res = {}
        for src, tgt in (("ddad", "kitti"), ("kitti", "ddad")):
            S, Tt = D[src], D[tgt]
            ys, yt = Y[src][M[src]] > 0.5, Y[tgt][M[tgt]] > 0.5
            gs, gt = S["group"][M[src]], Tt["group"][M[tgt]]
            out = {}
            for name, X in (("M_probe", "main"), ("E_probe", "enc"), ("probe_mv_7", "mv_7"), ("probe_mv_11", "mv_11")):
                p, m, cv = probe_transfer(S["feat"][X][M[src]], ys, gs, Tt["feat"][X][M[tgt]], A, src)
                out[name] = (p, m["lambda"])
                if name == "M_probe":
                    null = []
                    for i in range(int(A["permutation"]["n"])):
                        perm = zpp.block_permutation(gs, rng)
                        pm = cv.fit(ys[perm])
                        null.append(auroc(cv.predict(pm, Tt["feat"]["main"][M[tgt]]), yt))
                        null_rows.append({"label": lab, "direction": f"{src}->{tgt}", "i": i, "auroc": null[-1]})
                    out["null_q95"] = float(np.quantile(null, 0.95))
                    log.info("%s %s->%s permutation null q95 %.3f", lab, src, tgt, out["null_q95"])
            p, m, _ = probe_transfer(S["b2"][M[src]], ys, gs, Tt["b2"][M[tgt]], A, src)
            out["B2_probe"] = (p, m["lambda"])
            # length confound: DDAD -> KITTI probe on the 50-frame label; KITTI -> DDAD the 50-frame indicator itself
            if src == "ddad":
                p, m, _ = probe_transfer(S["feat"]["main"][M[src]], S["is50"][M[src]], gs, Tt["feat"]["main"][M[tgt]],
                                         A, src)
                out["length_confound"] = oriented_auroc(p, yt, True)[0]      # is50 / is100 sign arbitrary
            else:
                out["length_confound"] = oriented_auroc(Tt["is50"][M[tgt]].astype(float), yt, True)[0]
            res[(src, tgt)] = out
            for name in ("M_probe", "E_probe", "probe_mv_7", "probe_mv_11", "B2_probe"):
                auc_rows.append({"label": lab, "monitor": name, "direction": f"{src}->{tgt}", "dataset": tgt,
                                 "lambda": out[name][1], **auroc_block(out[name][0], yt, gt, A)})
        # training-free monitors and baselines on each dataset
        free = {}
        for ds in DS:
            T, y, g = D[ds], Y[ds][M[ds]] > 0.5, D[ds]["group"][M[ds]]
            f = {}
            for name, col in (("M_cos", "m_cos"), ("E_cos", "e_cos"), ("cos_mv_7", "cos_mv_7"),
                              ("cos_mv_11", "cos_mv_11")):
                f[name] = T[col][M[ds]]
            a_mean, a_min = auroc(-T["conf_mean"][M[ds]], y), auroc(-T["conf_min"][M[ds]], y)
            f["conf"] = -T["conf_mean"][M[ds]] if a_mean >= a_min else -T["conf_min"][M[ds]]
            f["conf_which"] = "-mean" if a_mean >= a_min else "-min"
            b_m, b_n = auroc(-T["mvconf_mean"][M[ds]], y), auroc(-T["mvconf_min"][M[ds]], y)
            f["mv_conf"] = -T["mvconf_mean"][M[ds]] if b_m >= b_n else -T["mvconf_min"][M[ds]]
            f["mv_conf_which"] = "-mean" if b_m >= b_n else "-min"
            braw = T["b_raw"][M[ds]]
            ok = np.isfinite(braw)
            _, sgn = oriented_auroc(braw[ok], y[ok], True)
            f["b_raw"] = np.where(ok, sgn * braw, np.nanmedian(sgn * braw))
            f["b_raw_sign"] = sgn
            free[ds] = f
            for name in ("M_cos", "E_cos", "cos_mv_7", "cos_mv_11", "conf", "mv_conf", "b_raw"):
                auc_rows.append({"label": lab, "monitor": name, "direction": "", "dataset": ds, "lambda": "",
                                 "note": f.get(name + "_which", "") if name != "b_raw" else f"sign {sgn}",
                                 **auroc_block(f[name], y, g, A)})
        # checks
        for mon in ("M_probe", "M_cos"):
            ok_dirs = []
            for src, tgt in (("ddad", "kitti"), ("kitti", "ddad")):
                ds = tgt
                y, g = Y[ds][M[ds]] > 0.5, D[ds]["group"][M[ds]]
                if mon == "M_probe":
                    score, ctrl = res[(src, tgt)]["M_probe"][0], res[(src, tgt)]["E_probe"][0]
                    null_q95, direction = res[(src, tgt)]["null_q95"], f"{src}->{tgt}"
                else:
                    score, ctrl, null_q95, direction = free[ds]["M_cos"], free[ds]["E_cos"], NAN, ds
                b = auroc_block(score, y, g, A)
                base = {"conf": auroc(free[ds]["conf"], y), "b_raw": auroc(free[ds]["b_raw"], y),
                        "B2_probe": auroc(res[(src, tgt)]["B2_probe"][0], y)}
                best = max(base, key=base.get)
                a_ctrl = auroc(ctrl, y)
                lc = res[(src, tgt)]["length_confound"]
                checkable = b["within_groups"] >= int(K["within_min_groups"]) and \
                    b["within_positives"] >= int(K["within_min_positives"])
                c = {"c1": b["auroc"] >= float(K["auroc_min"]) and b["ci_lo"] > 0.5,
                     "c2": (b["within_auroc"] >= float(K["within_min"])) if checkable else None,
                     "c3": b["auroc"] >= base[best] + float(K["margin"]),
                     "c4": b["auroc"] >= a_ctrl + float(K["margin"]),
                     "c5": (b["auroc"] > lc) and (mon == "M_cos" or b["auroc"] > null_q95)}
                ok = all(v for v in c.values() if v is not None)
                ok_dirs.append(ok)
                checks.append({"label": lab, "monitor": mon, "direction": direction, **b,
                               "best_baseline": best, "best_baseline_auroc": base[best],
                               **{f"baseline_{k}": v for k, v in base.items()},
                               "encoder_control_auroc": a_ctrl, "null_q95": null_q95, "length_confound": lc,
                               "within_checkable": int(checkable),
                               **{k: ("" if v is None else int(v)) for k, v in c.items()}, "pass": int(ok)})
            if all(ok_dirs):
                passed.append(f"{lab}:{mon}")
    return auc_rows, checks, null_rows, {"pass": bool(passed), "passing": passed}


def zc3(D: dict, A: dict) -> list:
    rows = []
    lab = "scale_fail"
    Y = {ds: D[ds][lab] for ds in DS}
    M = {ds: np.isfinite(Y[ds]) for ds in DS}
    for src, tgt in (("ddad", "kitti"), ("kitti", "ddad")):
        S, Tt = D[src], D[tgt]
        ys, yt = Y[src][M[src]] > 0.5, Y[tgt][M[tgt]] > 0.5
        gs, gt = S["group"][M[src]], Tt["group"][M[tgt]]
        for name, X in (("probe_main", "main"), ("probe_scale_token", "scale_token")):
            p, m, _ = probe_transfer(S["feat"][X][M[src]], ys, gs, Tt["feat"][X][M[tgt]], A, src)
            rows.append({"direction": f"{src}->{tgt}", "dataset": tgt, "monitor": name, "lambda": m["lambda"],
                         **auroc_block(p, yt, gt, A)})
    for ds in DS:
        T, y, g = D[ds], Y[ds][M[ds]] > 0.5, D[ds]["group"][M[ds]]
        lm = T["log_msf"][M[ds]]
        rows.append({"direction": "", "dataset": ds, "monitor": "abs_log_msf_dev", "lambda": "",
                     **auroc_block(np.abs(lm - np.median(lm)), y, g, A)})
        ld = T["logdepth_ref"][M[ds]]
        _, sgn = oriented_auroc(ld, y, True)
        rows.append({"direction": "", "dataset": ds, "monitor": f"logdepth_ref(sign {sgn})", "lambda": "",
                     **auroc_block(sgn * ld, y, g, A)})
    return rows


def json_safe(x):
    """Strict-JSON copy: NaN / inf -> None, numpy scalars and arrays -> Python values."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return [json_safe(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def write_csv(path: Path, rows: list) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("infer", "signals", "eval"):
        ap.add_argument(f"--{k}", action="append", required=True, help="dataset=run_dir")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    A = C["analysis"]
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    runs = {k: {x.split("=", 1)[0]: (REPO / x.split("=", 1)[1]).resolve() for x in getattr(a, k)}
            for k in ("infer", "signals", "eval")}
    if any(set(v) != set(DS) for v in runs.values()):
        raise SystemExit("give one run per dataset for --infer, --signals and --eval")
    run_dir = make_run_dir(REPO / paths["outputs_root"], "zp_analysis_dev")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("zp_analysis")
    rc = {"stage": "zp_analysis", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "analysis": A,
          "runs": {k: {d: str(p.relative_to(REPO)) for d, p in v.items()} for k, v in runs.items()}}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name="zp_analysis_dev", argv=sys.argv, config=rc, repo_root=REPO,
                              seed=int(A["permutation"]["seed"]))
    inputs, status, summary = {}, "failed", {}
    try:
        D = {ds: load_dataset(ds, runs, C, inputs) for ds in DS}
        log.info("loaded: %s", {ds: len(D[ds]["t"]) for ds in DS})
        joined = []
        for ds, T in D.items():
            for i in range(len(T["t"])):
                joined.append({"dataset": ds, "group": T["group"][i], "t": T["t"][i],
                               **{k: T[k][i] for k in T if isinstance(T[k], np.ndarray) and T[k].ndim == 1
                                  and k not in ("group",)}})
        write_csv(run_dir / "windows.csv", joined)
        ra = zpa(D, A)
        write_csv(run_dir / "zpa_rates.csv", ra)
        rate = {(r["dataset"], r["label"]): r["rate"] for r in ra}
        lo_, hi_ = float(A["zp_a"]["rate_min"]), float(A["zp_a"]["rate_max"])     # plan 2.6, Zp-a rows
        zc_rates = [rate[(ds, lab)] for ds in DS for lab in ("struct_fail", "pose_fail")]
        z_c_stop = all(r < lo_ for r in zc_rates) or all(r > hi_ for r in zc_rates)
        z_b_desc = all(rate[(ds, "scale_fail")] < lo_ for ds in DS)
        rb, vb = zpb(D, A)
        write_csv(run_dir / "zpb.csv", rb)
        rc_auc, rc_chk, rc_null, vc = zpc(D, A, log)
        write_csv(run_dir / "zpc_auroc.csv", rc_auc)
        write_csv(run_dir / "zpc_checks.csv", rc_chk)
        write_csv(run_dir / "zpc_permutation_null.csv", rc_null)
        write_csv(run_dir / "zc3.csv", zc3(D, A))
        summary = {"zp_a": {"rates": {f"{d}:{l}": v for (d, l), v in rate.items()},
                            "z_c_stop": z_c_stop, "z_b_descriptive_only": z_b_desc},
                   "zp_b": vb, "zp_c": vc}
        summary = json_safe(summary)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        log.info("summary %s", json.dumps(summary, allow_nan=False))
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"summary": json_safe(summary), "input_sha256_sha256": sha256_file(run_dir / "input_sha256.json")}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
