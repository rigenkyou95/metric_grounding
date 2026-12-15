"""R2 analysis on KITTI (evaluation side): ``--role dev`` freezes the constants, ``--role test`` applies the
pre-registered rules once.

Plan ``docs/r2/r2_kitti_plan.md`` Sections 2-4, config ``configs/experiments/r2_kitti_v1.yaml``,
hypotheses ``docs/r1/r1_v2_hypotheses.md``. Inputs: a completed ``run_r2_kitti_eval.py`` run and a completed
``run_r2_kitti_signals.py`` run of the same role.

Development role (writes ``constants.json``, to be copied to ``configs/experiments/r2_kitti_v1_constants.json``
and frozen by the pre-registration): per variant the dev mean raw AbsRel and tau_q80 (80th percentile, numpy
linear) and the B2 signs (E3 rule: the direction with dev q80 AUROC >= 0.5); the best model per condition;
the accuracy ratio of the 42 ordered pairs; H3a signs; H4 / H5 preconditions; one logistic combination per
(condition, row, primary label) fitted on all dev frames (frames with a non-finite feature are left out and
counted). Descriptive tables: decomposition, boundary, monitor (leave-one-drive-out combos), pair_law.

Test role (needs the committed pre-registration, a clean tree and the frozen constants): the verdicts of H2a
(kill), H2b, H3b (DDAD-fitted and KITTI-dev-fitted combinations), H4, H5 (``eval/r2_rules.py``), and the
descriptive H1, H6, H7 and monitor tables. AUROC CIs: drive cluster bootstrap, 10,000 resamples, seed 20261208.

Usage (mg-repro):
    python scripts/run_r2_kitti_analysis.py --role dev --eval <run> --signals <run> --ddad-combo <run>
    python scripts/run_r2_kitti_analysis.py --role test --eval <run> --signals <run> --ddad-combo <run>
        --preregistration docs/r2/r2_kitti_preregistration.md
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.bootstrap import cluster_bootstrap  # noqa: E402
from metric_grounding.eval.failure_decomp import dimed_summary  # noqa: E402
from metric_grounding.eval.r1_analysis import (committee_score, committees_for, first_n_table,  # noqa: E402
                                               half_mass_scenes, is_stable, label_and_types, scene_groups,
                                               type_counts)
from metric_grounding.eval.r2_rules import (h2a_verdict, h2b_verdict, h3a_check, h3b_verdict, h4_verdict,  # noqa: E402
                                            h5_verdict, pair_law_statistic)
from metric_grounding.eval.scene_monitor import crossfit_crc  # noqa: E402
from metric_grounding.eval.verifier_stats import (auroc, auroc_ci, fit_logistic, lodo_probabilities,  # noqa: E402
                                                   predict_logistic, spearman)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/r2_kitti_v1.yaml"
CONSTANTS = "configs/experiments/r2_kitti_v1_constants.json"
LADDER = ["raw", "scale", "affine", "affine_inv", "band_scale"]
B2 = ("b2_lum_mean", "b2_lap_var", "b2_sat_frac")
META = ("drive", "frame", "variant", "frame_valid", "n_valid")


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def write_table(path: Path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(clean(rows))


def auc_ci(x, y, clusters, R, seed, sel=None):
    """AUROC with drive-bootstrap CI on the frames where x is finite (and ``sel``)."""
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = np.isfinite(x) if sel is None else (np.isfinite(x) & sel)
    out = {"n": int(ok.sum()), "pos": int(y[ok].sum()), "dropped": int((~ok).sum()),
           "auroc": float("nan"), "lo": float("nan"), "hi": float("nan")}
    if out["pos"] in (0, out["n"]):
        return out
    if R:
        c = auroc_ci(x[ok], y[ok], np.asarray(clusters)[ok], R, seed)
        out.update(auroc=c["estimate"], lo=c["lo"], hi=c["hi"])
    else:
        out["auroc"] = auroc(x[ok], y[ok])
    return out


def time_ordered_groups(keys) -> dict:
    """Frame indices per drive, sorted by frame number (``scene_groups`` keeps the input order)."""
    g = scene_groups([k[0] for k in keys])
    return {d: idx[np.argsort([int(keys[i][1]) for i in idx], kind="stable")] for d, idx in g.items()}


def checked(d: Path, csv_name: str, key: str, role: str, prereg_sha=None):
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed" or m["extra"].get(key) != sha256_file(d / csv_name):
        raise SystemExit(f"{d}: incomplete or changed")
    if m["config"]["frames"] != role:
        raise SystemExit(f"{d}: not a {role} run")
    if prereg_sha and (m["config"].get("preregistration") or {}).get("config_sha256") != prereg_sha:
        raise SystemExit(f"{d}: not gated by this pre-registration")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--role", required=True, choices=["dev", "test"])
    ap.add_argument("--eval", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--ddad-combo", required=True, help="run of scripts/export_r2_ddad_combo.py (official, clean)")
    ap.add_argument("--preregistration", default=None)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    prereg = None
    if a.role == "test":
        from metric_grounding.utils.prereg import check_preregistration, declared_hashes
        if not a.preregistration:
            raise SystemExit("test role needs --preregistration")
        prereg = {"document": a.preregistration, "config": CONFIG,
                  "config_sha256": check_preregistration(REPO, REPO / a.preregistration, REPO / CONFIG)}
        decl = declared_hashes((REPO / a.preregistration).read_text(encoding="utf-8"))
        for p in (CONSTANTS,):
            if decl.get(p) != sha256_file(REPO / p):
                raise SystemExit(f"{p}: SHA256 not declared by the pre-registration or changed")
        K = json.loads((REPO / CONSTANTS).read_text(encoding="utf-8"))
        ddir = (REPO / a.ddad_combo).resolve()
        dm = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
        if dm["status"] != "completed" or dm["extra"]["ddad_combo_sha256"] != sha256_file(ddir / "ddad_combo.json"):
            raise SystemExit("DDAD combo run incomplete or changed")
        if K["ddad_combo_sha256"] != dm["extra"]["ddad_combo_sha256"]:
            raise SystemExit("DDAD combo differs from the one named in the frozen constants")
        DD = json.loads((ddir / "ddad_combo.json").read_text(encoding="utf-8"))
    else:
        if not a.ddad_combo:
            raise SystemExit("dev role needs --ddad-combo (its SHA256 is frozen in the constants)")
        ddir = (REPO / a.ddad_combo).resolve()
        dm = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
        if dm["status"] != "completed" or dm["git"]["dirty"] or \
                dm["extra"]["ddad_combo_sha256"] != sha256_file(ddir / "ddad_combo.json"):
            raise SystemExit("DDAD combo run incomplete, from a dirty tree or changed")
    prereg_sha = prereg["config_sha256"] if prereg else None
    edir, sdir = Path(a.eval).resolve(), Path(a.signals).resolve()
    eman = checked(edir, "decomp_per_frame.csv", "decomp_csv_sha256", a.role, prereg_sha)
    sman = checked(sdir, "signals_per_frame.csv", "signals_per_frame_sha256", a.role, prereg_sha)
    if sman["extra"].get("pairs_per_frame_sha256") != sha256_file(sdir / "pairs_per_frame.csv"):
        raise SystemExit("pairs CSV changed")
    st, lab_cfg, rules = C["stats"], C["labels"], C["rules"]
    R, SEED, L2 = int(st["resamples"]), int(st["seed"]), float(st["l2"])
    variants = list(C["variants"])
    arch = {v: C["variants"][v]["arch"] for v in variants}

    paths = load_yaml(REPO / "configs" / "paths.yaml")
    name = a.name or f"r2_kitti_analysis_{a.role}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("r2_analysis")
    cfg = {"stage": "r2_kitti_analysis", "role": a.role, "config_file": CONFIG,
           "config_sha256": sha256_file(REPO / CONFIG), "eval_run": str(edir), "signals_run": str(sdir),
           "ddad_combo_run": str(ddir),
           **({"preregistration": prereg, "constants": CONSTANTS, "constants_sha256": sha256_file(REPO / CONSTANTS)}
              if prereg else {})}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(p): sha256_file(p) for p in (edir / "manifest.json", edir / "decomp_per_frame.csv",
                                               sdir / "manifest.json", sdir / "signals_per_frame.csv",
                                               sdir / "pairs_per_frame.csv", REPO / CONFIG, ddir / "ddad_combo.json")}
    if prereg:
        inputs[str(REPO / CONSTANTS)] = sha256_file(REPO / CONSTANTS)
    (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED)
    status, summary = "failed", {"role": a.role}
    try:
        # ---------------- frames (pairs CSV order = depth-run order) ----------------
        prows = read_csv(sdir / "pairs_per_frame.csv")
        keys = [(r["drive"], r["frame"]) for r in prows]
        drives = np.array([k[0] for k in keys])
        dmap = {(r["variant"], r["drive"], r["frame"]): r for r in read_csv(edir / "decomp_per_frame.csv")}
        smap = {(r["variant"], r["drive"], r["frame"]): r for r in read_csv(sdir / "signals_per_frame.csv")}
        invalid = sorted({k for v in variants for k in keys if dmap[(v, *k)]["frame_valid"] != "1"})
        if invalid:
            raise RuntimeError(f"{len(invalid)} frames below 50 common pixels; handling not defined")
        M = {}
        for v in variants:
            rr = [dmap[(v, *k)] for k in keys]
            M[v] = {c: np.array([fnum(r[c]) for r in rr]) for c in rr[0] if c not in META}
        P = {c: np.array([fnum(r[c]) for r in prows]) for c in prows[0] if c.startswith("p__")}

        def get(t, m, s):
            return P[f"p__{t}__{m}__{s}"]

        mean_role = {v: float(M[v]["abs_rel_raw"].mean()) for v in variants}
        if a.role == "dev":
            dev_mean = mean_role
            tau = {v: float(np.percentile(M[v]["abs_rel_raw"], 80)) for v in variants}
            best = {c: min(C["conditions"][c]["rows"], key=lambda v: dev_mean[v]) for c in ("cal", "uncal")}
        else:
            dev_mean = {v: K["variants"][v]["dev_mean_abs_rel"] for v in variants}
            tau = {v: K["variants"][v]["tau_q80"] for v in variants}
            best = K["best"]
        summary.update(frames=len(keys), drives=len(set(drives)), mean_abs_rel=mean_role, dev_mean_abs_rel=dev_mean,
                       tau_q80=tau, best=best)
        labels = [k for k in lab_cfg if isinstance(lab_cfg[k], dict)]
        Y, T = {}, {}
        for v in variants:
            for lab in labels:
                Y[(v, lab)], T[(v, lab)] = label_and_types(M[v], lab_cfg[lab], tau[v])

        # ---------------- signals (larger = predicted failure) ----------------
        rep = C["frozen_s3_committee"]
        uncal_rows = C["conditions"]["uncal"]["rows"]
        S, comms, raw_b2 = {}, {}, {}
        for v in variants:
            rr = [smap[(v, *k)] for k in keys]
            sg = {n: np.array([fnum(r.get(n)) for r in rr]) for n in
                  ("s1", "s3", "s6", "s6p", "s2_full_mean", "s2_full_p90", "b1_flip_median", "b1_flip_p90")}
            raw_b2[v] = {b: np.array([fnum(r[b]) for r in rr]) for b in B2}
            comms[v] = committees_for(v, variants, arch, rep, uncal_rows, dev_mean, best["cal"])
            for cname, members in comms[v].items():
                for stt in ("abs", "scale", "struct"):
                    sg[f"cm_{cname}_{stt}"] = committee_score(get, v, members, stt)
            if not np.allclose(sg["cm_frozen_abs"], sg["s3"], rtol=0.0, atol=1e-12, equal_nan=True):
                raise RuntimeError(f"{v}: frozen committee from pairs differs from the signals run s3")
            sg["s3u"] = sg["cm_uncal_abs"]
            if "s7" in comms[v]:
                sg["s7"] = sg["cm_s7_abs"]
            S[v] = {k: x for k, x in sg.items() if np.any(np.isfinite(x))}
        if a.role == "dev":
            b2_sign = {v: {b: (1 if auroc(raw_b2[v][b], Y[(v, "q80")]) >= 0.5 else -1) for b in B2} for v in variants}
        else:
            b2_sign = {v: K["variants"][v]["b2_sign"] for v in variants}
        for v in variants:
            for b in B2:
                S[v][b] = b2_sign[v][b] * raw_b2[v][b]

        # ---------------- 1. decomposition and boundary (descriptive) ----------------
        dec, bnd = [], []
        for v in variants:
            base = {"variant": v, "frames": len(keys), "mean_abs_rel_raw": mean_role[v],
                    "median_frame_log_bias": float(np.median(M[v]["log_bias"])),
                    **{f"mean_abs_rel_{k}": float(M[v][f"abs_rel_{k}"].mean()) for k in LADDER},
                    **{f"band{j}_log_bias_median": float(np.nanmedian(M[v][f"band{j}_log_bias"])) for j in range(4)},
                    **{f"dimed_{k}": x for k, x in dimed_summary(M[v]["delta1_raw"], M[v]["delta1_scale"]).items()}}
            for lab in labels:
                y, t = Y[(v, lab)], T[(v, lab)]
                tc = type_counts(t)
                dec.append(dict(base, label=lab, pos_rate=float(y.mean()), stable=is_stable(y, lab_cfg["unstable_min_frac"]),
                                half_mass_drives=half_mass_scenes(y, drives), **{f"n_{k}": n for k, n in tc.items()},
                                **{f"share_{k}": (n / y.sum() if y.sum() else float("nan")) for k, n in tc.items()}))
        for cond in ("cal", "uncal"):
            for v in C["conditions"][cond]["rows"]:
                bnd.append({"condition": cond, "variant": v, "is_best": v == best[cond], "dev_mean_abs_rel": dev_mean[v],
                            "mean_abs_rel": mean_role[v], **{f"rate_{lab}": float(Y[(v, lab)].mean()) for lab in labels}})
        write_table(run_dir / "decomposition.csv", dec)
        write_table(run_dir / "boundary.csv", bnd)
        shares = {(v, lab): {k: n / Y[(v, lab)].sum() if Y[(v, lab)].sum() else float("nan")
                             for k, n in type_counts(T[(v, lab)]).items()} for v in variants for lab in labels}

        # ---------------- 2. monitorability per condition ----------------
        mon, combos = [], {}
        for cond in ("cal", "uncal"):
            cc = C["conditions"][cond]
            for v in cc["rows"]:
                feats = [s for s in cc["signals"] if s in S[v]]
                for lab in lab_cfg["primary"]:
                    y = Y[(v, lab)]
                    stable = is_stable(y, lab_cfg["unstable_min_frac"])
                    for s in feats:
                        mon.append({"condition": cond, "variant": v, "label": lab, "signal": s, "stable": stable,
                                    **auc_ci(S[v][s], y, drives, R if stable else 0, SEED)})
                    X = np.column_stack([S[v][s] for s in feats])
                    ok = np.all(np.isfinite(X), axis=1)
                    if a.role == "dev":
                        if not stable:
                            continue
                        lodo = np.full(len(y), np.nan)
                        lodo[ok] = lodo_probabilities(X[ok], y[ok], drives[ok], L2)
                        fit = fit_logistic(X[ok], y[ok], L2)
                        combos[f"{cond}|{v}|{lab}"] = {"features": feats, "mean": fit["mean"].tolist(),
                                                        "std": fit["std"].tolist(), "beta": fit["beta"].tolist(),
                                                        "dev_frames_used": int(ok.sum()), "dev_frames_dropped": int((~ok).sum())}
                        x = lodo
                        kind = "combo_lodo"
                    else:
                        key = f"{cond}|{v}|{lab}"
                        if key not in K["combos"]:
                            continue
                        cm = K["combos"][key]
                        if cm["features"] != feats:
                            raise RuntimeError(f"{key}: frozen features {cm['features']} != available {feats}")
                        x = np.full(len(y), np.nan)
                        x[ok] = predict_logistic({k: np.asarray(cm[k]) for k in ("mean", "std", "beta")}, X[ok])
                        combos[key] = x
                        kind = "combo_frozen"
                    mon.append({"condition": cond, "variant": v, "label": lab, "signal": kind, "stable": stable,
                                **auc_ci(x, y, drives, R if stable else 0, SEED)})
        write_table(run_dir / "monitor.csv", mon)
        log.info("2. monitor table done")

        # ---------------- 3. single-reference law (H2) ----------------
        pair_rows, pair_list = [], []
        for m in variants:
            ym = Y[(m, "q80")]
            stable_m = is_stable(ym, lab_cfg["unstable_min_frac"])
            for r in variants:
                if r == m:
                    continue
                ratio = dev_mean[r] / dev_mean[m]
                row = {"target": m, "reference": r, "same_arch": arch[m] == arch[r], "ratio_dev": ratio,
                       "target_stable_q80": stable_m}
                for lab in lab_cfg["primary"]:
                    y = Y[(m, lab)]
                    row[f"auroc_{lab}"] = auroc(get(m, r, "abs"), y) if is_stable(y, lab_cfg["unstable_min_frac"]) else float("nan")
                row["auroc_struct_q80"] = auroc(get(m, r, "struct"), ym) if stable_m else float("nan")
                pair_rows.append(row)
                pair_list.append((m, r, ratio, stable_m))
        write_table(run_dir / "pair_law.csv", pair_rows)
        use = [k for k, p in enumerate(pair_list) if p[3]]
        Sm = np.column_stack([get(pair_list[k][0], pair_list[k][1], "abs") for k in use]) if use else np.zeros((len(keys), 0))
        Ym = np.column_stack([Y[(pair_list[k][0], "q80")] for k in use]) if use else np.zeros((len(keys), 0), bool)
        ratios = [pair_list[k][2] for k in use]
        below = [p for p in pair_rows if p["ratio_dev"] < float(rules["H2b"]["ratio_below"])]
        summary["pairs"] = {"usable_q80": len(use), "excluded_unstable_target": [f"{p[0]}<-{p[1]}" for p in pair_list if not p[3]],
                            "ratio_below_0_5": [f"{p['target']}<-{p['reference']}" for p in below]}

        if a.role == "dev":
            # ---------------- 4. constants ----------------
            sh_cal = shares[(best["cal"], "q80")]
            const = {
                "config": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
                "dev_eval_run": str(edir), "dev_eval_csv_sha256": eman["extra"]["decomp_csv_sha256"],
                "dev_signals_run": str(sdir), "dev_signals_csv_sha256": sman["extra"]["signals_per_frame_sha256"],
                "dev_pairs_csv_sha256": sman["extra"]["pairs_per_frame_sha256"],
                "variants": {v: {"dev_mean_abs_rel": dev_mean[v], "tau_q80": tau[v], "b2_sign": b2_sign[v],
                                 "median_frame_log_bias": float(np.median(M[v]["log_bias"])),
                                 "q80_type_shares": shares[(v, "q80")]} for v in variants},
                "best": best,
                "pair_ratio": {f"{m}<-{r}": rt for m, r, rt, _ in pair_list},
                "h2b_pairs_below_ratio": [f"{p['target']}<-{p['reference']}" for p in below],
                "h2b_decidable": len(below) >= int(rules["H2b"]["min_dev_pairs"]),
                "h3a": h3a_check({v: float(np.median(M[v]["log_bias"])) for v in variants}, rules["H3a"]),
                "h4_precondition": {"model": best["cal"], "structure_share_q80": sh_cal["structure"],
                                    "applicable": sh_cal["structure"] >= float(rules["H4"]["structure_share_min"])},
                "h5_precondition": {v: {"affine_share_q80": shares[(v, "q80")]["affine"],
                                        "applicable": shares[(v, "q80")]["affine"] >= float(rules["H5"]["affine_share_min"])}
                                    for v in variants if v != best["cal"]},
                "combos": combos,
                "ddad_combo_run": str(ddir), "ddad_combo_sha256": dm["extra"]["ddad_combo_sha256"]}
            (run_dir / "constants.json").write_text(json.dumps(clean(const), indent=1, allow_nan=False), encoding="utf-8")
            summary["constants_sha256"] = sha256_file(run_dir / "constants.json")
            summary["h3a"], summary["h4_precondition"] = const["h3a"], const["h4_precondition"]
            summary["h5_precondition"], summary["h2b_decidable"] = const["h5_precondition"], const["h2b_decidable"]
            summary["dev_pair_law_spearman_q80"] = spearman([pair_rows[k]["ratio_dev"] for k in use],
                                                            [pair_rows[k]["auroc_q80"] for k in use]) if use else None
        else:
            # ---------------- 4. verdicts ----------------
            V = {}
            rh = rules["H2a"]
            stat = pair_law_statistic(Sm, Ym, ratios, int(rh["min_pairs"]))
            bs = cluster_bootstrap(list(drives), stat, R, SEED)
            V["H2a"] = h2a_verdict(bs["estimate"], bs["hi"], len(use), rh)
            V["H2a"].update(ci_lo=bs["lo"], bootstrap_dropped=bs["dropped"],
                            cross_arch_spearman=spearman([pair_rows[k]["ratio_dev"] for k in use if not pair_rows[k]["same_arch"]],
                                                         [pair_rows[k]["auroc_q80"] for k in use if not pair_rows[k]["same_arch"]]),
                            abs015_spearman=spearman([p["ratio_dev"] for p in pair_rows if math.isfinite(p["auroc_abs015"])],
                                                     [p["auroc_abs015"] for p in pair_rows if math.isfinite(p["auroc_abs015"])]))
            V["H2b"] = h2b_verdict([{"ratio": p["ratio_dev"], "auroc": p["auroc_q80"]} for p in pair_rows], rules["H2b"])
            V["H3a_dev"] = K["h3a"]
            V["H3a_test_descriptive"] = h3a_check({v: float(np.median(M[v]["log_bias"])) for v in variants}, rules["H3a"])
            r3 = rules["H3b"]
            tgt = r3["target"]
            h3 = {}
            for mname, md in DD["models"].items():
                cols = []
                for f in md["features"]:
                    cols.append(DD["b2_sign"][f] * raw_b2[tgt][f] if f in B2 else S[tgt][f])
                X = np.column_stack(cols)
                ok = np.all(np.isfinite(X), axis=1)
                x = np.full(len(keys), np.nan)
                x[ok] = predict_logistic({k: np.asarray(md[k]) for k in ("mean", "std", "beta")}, X[ok])
                for lab in (r3["label"], r3["secondary_label"]):
                    h3[f"ddad_{mname}|{lab}"] = auc_ci(x, Y[(tgt, lab)], drives, R, SEED)
            for lab in (r3["label"], r3["secondary_label"]):
                key = f"uncal|{tgt}|{lab}"
                if key in combos:
                    h3[f"kitti_dev|{lab}"] = auc_ci(combos[key], Y[(tgt, lab)], drives, R, SEED)
            e = h3[f"ddad_primary|{r3['label']}"]
            V["H3b"] = h3b_verdict(e["auroc"], e["lo"], r3)
            V["H3b"]["rows"] = h3
            V["H3b"]["r2_kill"] = False                   # decision 4A
            r4 = rules["H4"]
            bc = best["cal"]
            sh = {w: spearman(M[bc]["abs_rel_scale"], M[w]["abs_rel_scale"]) for w in variants if w != bc}
            ckey = f"cal|{bc}|q80"
            cauc = auc_ci(combos[ckey], Y[(bc, "q80")], drives, R, SEED)["auroc"] if ckey in combos else float("nan")
            V["H4"] = h4_verdict(K["h4_precondition"]["structure_share_q80"], cauc, sh, r4)
            h5rows = {}
            for w, pc in K["h5_precondition"].items():
                y = Y[(w, "q80")]
                h5rows[w] = {"affine_share_dev": pc["affine_share_q80"],
                             "struct_auroc": auroc(get(w, bc, "struct"), y) if is_stable(y, lab_cfg["unstable_min_frac"]) else float("nan")}
            V["H5"] = h5_verdict(h5rows, rules["H5"])
            # descriptive: H1, H6, H7
            V["H1_descriptive"] = {c: {"model": best[c], "rate_abs015": float(Y[(best[c], "abs015")].mean())}
                                   for c in ("cal", "uncal")}
            h6 = {}
            for v in ("unidepth_v2_vitl_K", "unidepth_v2_vitl_none"):
                rho = M[v].get("sigma_rho_raw")
                h6[v] = {"pixel_spearman_median": float(np.nanmedian(rho)) if rho is not None else None,
                         "frame_sigma_vs_abs_log_s_star": spearman(S[v]["s2_full_mean"], np.abs(np.log(M[v]["s_star"])))}
            V["H6_descriptive"] = h6
            h7 = []
            groups = time_ordered_groups(keys)          # Eigen test frames are not listed in time order
            crcc = st["crc"]
            for c in ("cal", "uncal"):
                key = f"{c}|{best[c]}|q80"
                if key not in combos or not np.all(np.isfinite(combos[key])):
                    continue
                x, y = combos[key], Y[(best[c], "q80")]
                for n in (1, 5):
                    tab = first_n_table(x, y, groups, n, 0.5)
                    sel = [t_[0] for t_ in tab]
                    rest = {t_[0]: t_[2] for t_ in tab}
                    head = {t_[0]: t_[1] for t_ in tab}
                    for rule, scs in (("frame", [x[groups[k]][n:] for k in sel]),
                                      ("drive_first_n", [np.full(rest[k].size, head[k]) for k in sel])):
                        h7.append({"condition": c, "model": best[c], "first_n": n, "rule": rule,
                                   **crossfit_crc(scs, [rest[k] for k in sel], float(crcc["alpha"]), int(crcc["folds"]),
                                                  int(crcc["repeats"]), int(crcc["seed"]))})
            V["H7_descriptive"] = h7
            (run_dir / "verdicts.json").write_text(json.dumps(clean(V), indent=1, allow_nan=False), encoding="utf-8")
            summary["verdicts"] = {k: v.get("verdict") for k, v in V.items() if isinstance(v, dict) and "verdict" in v}
            summary["r2_kill"] = bool(V["H2a"]["r2_kill"])
            log.info("verdicts: %s", summary["verdicts"])
        (run_dir / "summary.json").write_text(json.dumps(clean(summary), indent=1, allow_nan=False), encoding="utf-8")
        status = "completed"
    finally:
        manifest["extra"] = {"outputs": sorted(p.name for p in run_dir.iterdir())}
        for f in ("summary.json", "constants.json", "verdicts.json"):
            if (run_dir / f).exists():
                manifest["extra"][f"{f.split('.')[0]}_sha256"] = sha256_file(run_dir / f)
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raise SystemExit(main())
