"""R1 step C: monitorability and trust-boundary tables on the DDAD frames of one role (evaluation side).

Role development (default) = the R1 analysis; role test = plan step E, a descriptive look at the DDAD test
scenes, refused unless the v2 list (config ``step_e``) is committed and declares this config's SHA256 and the
tracked working tree is clean. Committee membership ("better") and the pair-law accuracy ratio always use
the development means fixed in the config (``dev_mean_abs_rel``).

Plan ``docs/r1/r1_ddad_plan.md`` step C, config ``configs/experiments/r1_ddad_explore.yaml``. Exploratory
(D-A23.4): every number is in-sample on the development scenes unless it says cross-fitted or LOSO.

Inputs: a completed ``run_r1_ddad_decomp.py`` run (T0 passed), a completed ``run_r1_ddad_pairs.py`` run
(T0 passed), the E3 signals run and the frozen E3 constants named in the config. Range r80.

Tables (CSV) and summary.json:
1. decomposition.csv  Q1: per variant x label: positive rate, stability, failure types, DIMED pooled
   numbers, oracle-ladder means, per-band log bias.
2. boundary.csv       Q2: per condition, the rows' gross-failure rates and scene concentration.
3. monitor.csv        Q3: per (condition, row, label, signal incl. LOSO combo, subset all/global/structure)
   AUROC; scene-bootstrap CI for the CI labels.
4. committee.csv      Q4: committee ablation (all variants) and the outlier stratification of S3.
5. scene.csv, crc.csv Q5: between-scene share, within-scene AUROC, first-N scene AUROC, cross-fitted CRC.
6. sigma_check.csv    option O1: UniDepthV2 sigma vs pixel error (per-frame Spearman) and vs frame error.
7. combo_diag.csv     added after the first results (dev log choice 5), descriptive: full-data logistic
   coefficients, LOSO combo without committee signals, bias direction of the row and its committee.
8. pair_law.csv       added after the first results (dev log choice 6), descriptive: AUROC of the
   disagreement with one reference model (42 ordered pairs) vs the accuracy ratio of the pair.
9. shared.csv         added after the first results (dev log choice 7), descriptive: per pair of variants,
   Spearman of frame AbsRel (raw and after oracle scale) and the q80 co-failure rate.
10. kill.json         T1, T1', T2.

Usage (mg-repro):
    python scripts/run_r1_ddad_analysis.py --decomp <run> --pairs <run> [--role test]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.failure_decomp import dimed_summary  # noqa: E402
from metric_grounding.eval.r1_analysis import (auc_entry, committee_score, committees_for, first_n_table,  # noqa: E402
                                               half_mass_scenes, is_stable, label_and_types, scene_groups,
                                               t1_check, t1p_check, t2_check, type_counts, type_subsets)
from metric_grounding.eval.scene_monitor import (between_scene_share, crossfit_crc, cumulative_median,  # noqa: E402
                                                 within_scene_auroc)
from metric_grounding.eval.verifier_stats import (auroc, auroc_ci, fit_logistic, lodo_probabilities,  # noqa: E402
                                                   spearman)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.utils.r1_inputs import gate_test, role_inputs, run_suffix  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "r1_ddad_explore.yaml"
LADDER = ["raw", "scale", "affine", "affine_inv", "band_scale"]
E3_SIGNALS = ["s1", "s3", "s6", "s2_full_mean", "s2_full_p90", "b1_flip_median", "b1_flip_p90"]
B2 = ["b2_lum_mean", "b2_lap_var", "b2_sat_frac"]


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def checked_run(d: Path, csv_name: str, sha_key: str, need_t0: bool):
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed" or m["extra"][sha_key] != sha256_file(d / csv_name):
        raise SystemExit(f"{d}: incomplete or changed")
    if need_t0 and not (m["extra"].get("t0") or {}).get("pass"):
        raise SystemExit(f"{d}: T0 integrity gate not passed")
    return m, read_csv(d / csv_name)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_table(path: Path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(clean(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decomp", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--role", default="development", choices=["development", "test"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    if a.role == "test":
        gate_test(REPO, C, CONFIG)           # plan step E: v2 list committed, config hash declared, clean tree
    a.name = a.name or f"r1_ddad_analysis_{run_suffix(a.role)}"
    inp = role_inputs(C, a.role)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    st, lab_cfg, kill_cfg = C["stats"], C["labels"], C["kill"]
    R, SEED, L2 = int(st["resamples"]), int(st["seed"]), float(st["l2"])
    ddir, pdir = Path(a.decomp).resolve(), Path(a.pairs).resolve()
    sdir = (REPO / inp["signals_run"]).resolve()
    dman, drows = checked_run(ddir, "decomp_per_frame.csv", "decomp_csv_sha256", True)
    pman, prows = checked_run(pdir, "pairs_per_frame.csv", "pairs_csv_sha256", True)
    sman, srows = checked_run(sdir, "signals_per_frame.csv", "signals_csv_sha256", False)
    const_path = REPO / C["inputs"]["e3_constants"]
    const = json.loads(const_path.read_text(encoding="utf-8"))
    dev_sman = json.loads((REPO / C["inputs"]["signals_run"] / "manifest.json").read_text(encoding="utf-8"))
    if const["dev_signals_csv_sha256"] != dev_sman["extra"]["signals_csv_sha256"]:
        raise SystemExit("frozen constants were not derived from the development signals run")
    if dman["config"]["role"] != a.role or pman["config"]["role"] != a.role:
        raise SystemExit(f"decomp / pairs runs are not {a.role} runs")
    if Path(dman["config"]["eval_run"]).resolve() != (REPO / inp["eval_run"]).resolve():
        raise SystemExit("decomp run used another E3 eval run than the config")
    if Path(pman["config"]["signals_run"]).resolve() != sdir:
        raise SystemExit("pairs run used another E3 signals run than the config")

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("r1_analysis")
    cfg = {"stage": "r1_ddad_analysis", "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
           "config": C, "decomp_run": str(ddir), "pairs_run": str(pdir), "signals_run": str(sdir),
           "constants": str(const_path.relative_to(REPO)), "range": "r80", "role": a.role}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(d / "manifest.json"): sha256_file(d / "manifest.json") for d in (ddir, pdir, sdir)}
    inputs.update({str(ddir / "decomp_per_frame.csv"): dman["extra"]["decomp_csv_sha256"],
                   str(pdir / "pairs_per_frame.csv"): pman["extra"]["pairs_csv_sha256"],
                   str(sdir / "signals_per_frame.csv"): sman["extra"]["signals_csv_sha256"],
                   str(const_path): sha256_file(const_path)})
    (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED)
    status = "failed"
    try:
        # ---------------- frame order: pairs CSV is sorted by scene and time rank ----------------
        keys = [(r["scene"], r["sample_idx"]) for r in prows]
        scenes = np.array([k[0] for k in keys])
        groups = scene_groups(scenes.tolist())
        arch = C["architectures"]
        variants = list(arch)
        dmap = {(r["variant"], r["scene"], r["sample_idx"]): r for r in drows if r["range"] == "r80"}
        smap = {(r["variant"], r["scene"], r["sample_idx"]): r for r in srows}
        invalid = sum(dmap[(v, *k)]["frame_valid"] != "1" for v in variants for k in keys)
        if invalid:
            raise RuntimeError(f"{invalid} invalid (variant, frame) rows in r80; handling not defined")
        M = {}       # variant -> metric name -> array
        for v in variants:
            rr = [dmap[(v, *k)] for k in keys]
            M[v] = {c: np.array([fnum(r[c]) for r in rr]) for c in rr[0] if c not in
                    ("range", "variant", "scene", "sample_idx", "frame_valid")}
        role_mean = {v: float(M[v]["abs_rel_raw"].mean()) for v in variants}
        dev_mean = {v: float(C["dev_mean_abs_rel"][v]) for v in variants}     # fixed from the development run
        if a.role == "development" and any(abs(role_mean[v] - dev_mean[v]) > 1e-12 for v in variants):
            raise SystemExit("development means differ from config dev_mean_abs_rel")
        P = {c: np.array([fnum(r[c]) for r in prows]) for c in prows[0] if c.startswith(("p__", "s6p__"))}

        def get(t, m, s):
            return P[f"p__{t}__{m}__{s}"]

        S = {}       # variant -> signal -> array (larger = predicted failure)
        frep = {"unidepth": "unidepth_v2_vitl_K", "depth_pro": "depth_pro_K", "moge": "moge2_vitl_K",
                "dav2": "dav2_metric_vkitti_vits_none"}
        uncal = C["conditions"]["uncal"]["rows"]
        ref = C["conditions"]["cal"]["best"]
        comms = {}
        for v in variants:
            rr = [smap[(v, *k)] for k in keys]
            sg = {n: np.array([fnum(r.get(n)) for r in rr]) for n in E3_SIGNALS}
            sign = const["variants"][v]["b2_sign"]
            for b in B2:
                sg[b] = sign[b] * np.array([fnum(r[b]) for r in rr])
            comms[v] = committees_for(v, variants, arch, frep, uncal, dev_mean, ref)
            for cname, members in comms[v].items():
                for stat in ("abs", "scale", "struct"):
                    sg[f"cm_{cname}_{stat}"] = committee_score(get, v, members, stat)
            sg["s3u"] = sg["cm_uncal_abs"]
            if "s7" in comms[v]:
                sg["s7"] = sg["cm_s7_abs"]
            if f"s6p__{v}" in P:
                sg["s6p"] = P[f"s6p__{v}"]
            if not np.allclose(sg["cm_frozen_abs"], sg["s3"], rtol=0.0, atol=1e-12, equal_nan=True):
                raise RuntimeError(f"{v}: frozen committee differs from E3 s3 (T0 should have caught this)")
            S[v] = sg
        labels = [k for k in lab_cfg if isinstance(lab_cfg[k], dict)]
        Y, T = {}, {}
        for v in variants:
            for lab in labels:
                Y[(v, lab)], T[(v, lab)] = label_and_types(M[v], lab_cfg[lab], const["variants"][v]["tau_q80"])
        summary = {"role": a.role, "frames": len(keys), "scenes": len(groups), "dev_mean_abs_rel": dev_mean,
                   "mean_abs_rel_this_role": role_mean,
                   "committees": comms}

        # ---------------- 1. decomposition (Q1) ----------------
        dec_rows = []
        for v in variants:
            base = {"variant": v, "frames": len(keys)}
            for k in LADDER:
                base[f"mean_abs_rel_{k}"] = float(M[v][f"abs_rel_{k}"].mean())
            for j in range(4):
                base[f"band{j}_log_bias_median"] = float(np.nanmedian(M[v][f"band{j}_log_bias"]))
            base["affine_a_median"] = float(np.median(M[v]["affine_a"]))
            base["affine_b_median"] = float(np.median(M[v]["affine_b"]))
            worst = M[v]["abs_rel_raw"] >= np.percentile(M[v]["abs_rel_raw"], 80)
            base["worst20_abs_rel_raw_median"] = float(np.median(M[v]["abs_rel_raw"][worst]))
            base["worst20_abs_rel_scale_median"] = float(np.median(M[v]["abs_rel_scale"][worst]))
            base["worst20_half_mass_scenes"] = half_mass_scenes(worst, scenes)
            for kk, x in dimed_summary(M[v]["delta1_raw"], M[v]["delta1_scale"]).items():
                base[f"dimed_{kk}"] = x
            for lab in labels:
                y, t = Y[(v, lab)], T[(v, lab)]
                tc = type_counts(t)
                row = dict(base, label=lab, pos_rate=float(y.mean()),
                           stable=is_stable(y, lab_cfg["unstable_min_frac"]),
                           half_mass_scenes=half_mass_scenes(y, scenes), **{f"n_{k}": n for k, n in tc.items()})
                for k, n in tc.items():
                    row[f"share_{k}"] = n / y.sum() if y.sum() else float("nan")
                dec_rows.append(row)
        pooled = dimed_summary(np.concatenate([M[v]["delta1_raw"] for v in variants]),
                               np.concatenate([M[v]["delta1_scale"] for v in variants]))
        summary["dimed_pooled_all_variants"] = pooled
        write_table(run_dir / "decomposition.csv", dec_rows)
        log.info("1. decomposition done; DIMED pooled %s", pooled)

        # ---------------- 2. boundary (Q2) ----------------
        bnd = []
        for cond in ("cal", "uncal"):
            cc = C["conditions"][cond]
            for v in cc["rows"]:
                bnd.append({"condition": cond, "variant": v, "is_best": v == cc["best"], "dev_mean_abs_rel": dev_mean[v],
                            "mean_abs_rel": role_mean[v],
                            **{f"rate_{lab}": float(Y[(v, lab)].mean()) for lab in labels},
                            **{f"half_mass_scenes_{lab}": half_mass_scenes(Y[(v, lab)], scenes) for lab in labels}})
        write_table(run_dir / "boundary.csv", bnd)

        # ---------------- 3. monitorability (Q3) ----------------
        mon, combos, t2_rows, uncal_best, avail_map = [], {}, {}, {}, {}
        for cond in ("cal", "uncal", "e3_style"):
            cc = C["conditions"][cond]
            for v in cc["rows"]:
                avail = [s for s in cc["signals"] if s in S[v] and np.all(np.isfinite(S[v][s]))]
                partial = [s for s in cc["signals"] if s in S[v] and s not in avail and np.any(np.isfinite(S[v][s]))]
                avail_map[(cond, v)] = avail
                for lab in labels:
                    y, t = Y[(v, lab)], T[(v, lab)]
                    stable = is_stable(y, lab_cfg["unstable_min_frac"])
                    ci = lab in lab_cfg["ci_labels"] and stable
                    feats = {s: S[v][s] for s in avail + partial}
                    if stable:
                        try:
                            feats["combo"] = lodo_probabilities(np.column_stack([S[v][s] for s in avail]), y,
                                                                scenes, L2)
                            combos[(cond, v, lab)] = feats["combo"]
                        except (RuntimeError, np.linalg.LinAlgError) as e:
                            log.warning("%s %s %s: combo failed (%s)", cond, v, lab, e)
                    subs = type_subsets(y, t, C["failure_types"]["global_types"])
                    tc = type_counts(t)
                    n_glob = sum(tc[k] for k in C["failure_types"]["global_types"])
                    for s, x in feats.items():
                        e = auc_entry(x, y, scenes, ci, R, SEED)
                        mon.append({"condition": cond, "variant": v, "label": lab, "signal": s, "subset": "all",
                                    "stable": stable, "in_combo": s in avail or s == "combo", **e})
                        if cond == "uncal" and v == cc["best"] and lab in kill_cfg["t1p_labels"]:
                            uncal_best.setdefault(lab, {})[s] = e
                        if lab in lab_cfg["ci_labels"] and stable:
                            for sub, n_type in (("global", n_glob), ("structure", tc["structure"])):
                                if n_type >= C["failure_types"]["min_type_frames"]:
                                    et = auc_entry(x, y, scenes, ci and s == "combo", R, SEED, subs[sub])
                                    mon.append({"condition": cond, "variant": v, "label": lab, "signal": s,
                                                "subset": sub, "stable": stable, "in_combo": s in avail or s == "combo",
                                                **et})
                    if lab == "q80" and cond in ("cal", "uncal") and "combo" in feats:
                        ag = auc_entry(feats["combo"], y, scenes, False, 0, 0, subs["global"])["auroc"]
                        ast = auc_entry(feats["combo"], y, scenes, False, 0, 0, subs["structure"])["auroc"]
                        t2_rows[f"{cond}:{v}"] = {"n_global": n_glob, "n_structure": tc["structure"],
                                                  "auc_global": ag, "auc_structure": ast}
                log.info("3. %s %s: signals %s (partial %s)", cond, v, avail, partial)
        write_table(run_dir / "monitor.csv", mon)

        # ---------------- 4. committee ablation (Q4) ----------------
        com = []
        for v in variants:
            for cname in comms[v]:
                for stat in ("abs", "scale", "struct"):
                    x = S[v][f"cm_{cname}_{stat}"]
                    for lab in ("q80", "abs015"):
                        y = Y[(v, lab)]
                        stable = is_stable(y, lab_cfg["unstable_min_frac"])
                        ci = stable and lab == "q80" and stat == "abs"
                        com.append({"variant": v, "committee": cname, "members": "+".join(comms[v][cname]),
                                    "stat": stat, "label": lab, "stable": stable, **auc_entry(x, y, scenes, ci, R, SEED)})
            # outlier stratification of the frozen S3 (GT-based, descriptive)
            cm_err = np.median(np.column_stack([M[m]["abs_rel_raw"] for m in comms[v]["frozen"]]), axis=1)
            out = M[v]["abs_rel_raw"] > cm_err
            y = Y[(v, "q80")]
            for name, sel in (("outlier", out), ("not_outlier", ~out)):
                com.append({"variant": v, "committee": "frozen", "members": "+".join(comms[v]["frozen"]), "stat": "abs",
                            "label": "q80", "stratum": name, "stratum_frac": float(sel.mean()),
                            **auc_entry(S[v]["s3"], y, scenes, False, 0, 0, sel)})
        write_table(run_dir / "committee.csv", com)
        log.info("4. committee ablation done")

        # ---------------- 5. scene level (Q5) ----------------
        sc_rows, crc_rows = [], []
        sccfg, crcc = C["scene"], st["crc"]
        for cond in ("cal", "uncal"):
            for v in C["conditions"][cond]["rows"]:
                main_sig = "s3" if cond == "cal" else "s3u"
                sc_rows.append({"condition": cond, "variant": v, "quantity": "log_abs_rel_raw",
                                "between_scene_share": between_scene_share(np.log(M[v]["abs_rel_raw"]), scenes)})
                for lab in ("q80", "abs015"):
                    y = Y[(v, lab)]
                    if not is_stable(y, lab_cfg["unstable_min_frac"]):
                        continue
                    sigs = {}
                    for s in sccfg["signals"]:
                        if s == "combo" and (cond, v, lab) in combos:
                            sigs[s] = combos[(cond, v, lab)]
                        elif s in (main_sig, "b1_flip_median") or (s == "s1" and cond == "cal"):
                            if s in S[v] and np.all(np.isfinite(S[v][s])):
                                sigs[s] = S[v][s]
                    for s, x in sigs.items():
                        w = within_scene_auroc(x, y, scenes)
                        base = {"condition": cond, "variant": v, "label": lab, "signal": s}
                        sc_rows.append({**base, "quantity": "frame", "between_scene_share": between_scene_share(x, scenes),
                                        "auroc_pooled": auroc(x, y), "auroc_within_scene": w["auroc"],
                                        "within_pairs": w["pairs"], "within_scenes_used": w["scenes_used"]})
                        cum = np.concatenate([cumulative_median(x[idx]) for idx in groups.values()])
                        order = np.concatenate(list(groups.values()))
                        cum_full = np.empty_like(x)
                        cum_full[order] = cum
                        for n in sccfg["first_n"]:
                            tab = first_n_table(x, y, groups, int(n), float(sccfg["scene_fail_frac"]))
                            ss = np.array([r[1] for r in tab])
                            sy = np.array([r[3] for r in tab])
                            names = np.array([r[0] for r in tab])
                            e = {"auroc": float("nan"), "lo": float("nan"), "hi": float("nan")}
                            if 0 < sy.sum() < sy.size and np.all(np.isfinite(ss)):
                                c = auroc_ci(ss, sy, names, R, SEED)
                                e = {"auroc": c["estimate"], "lo": c["lo"], "hi": c["hi"]}
                            sc_rows.append({**base, "quantity": f"first_{n}", "scenes": int(sy.size),
                                            "pos_scenes": int(sy.sum()), **{f"scene_{k}": x_ for k, x_ in e.items()}})
                            if s not in ("combo", main_sig):
                                continue
                            rest = {r[0]: r[2] for r in tab}
                            head = {r[0]: r[1] for r in tab}
                            sel = [k for k in groups if k in rest]
                            fl = [rest[k] for k in sel]
                            rules = {"frame": [x[groups[k]][int(n):] for k in sel],
                                     "scene_first_n": [np.full(rest[k].size, head[k]) for k in sel],
                                     "cumulative": [cum_full[groups[k]][int(n):] for k in sel]}
                            for rule, scs in rules.items():
                                if not all(np.all(np.isfinite(z)) for z in scs):
                                    continue
                                cr = crossfit_crc(scs, fl, float(crcc["alpha"]), int(crcc["folds"]),
                                                  int(crcc["repeats"]), int(crcc["seed"]))
                                crc_rows.append({**base, "first_n": int(n), "rule": rule, **cr})
                log.info("5. %s %s done", cond, v)
        write_table(run_dir / "scene.csv", sc_rows)
        write_table(run_dir / "crc.csv", crc_rows)

        # ---------------- O1: UniDepthV2 sigma vs error (user decision 2026-12-15) ----------------
        sig_rows = []
        for v in variants:
            if "sigma_rho_raw" not in M[v] or not np.isfinite(M[v]["sigma_rho_raw"]).any():
                continue
            row = {"variant": v, "frames_with_rho": int(np.isfinite(M[v]["sigma_rho_raw"]).sum())}
            for k in ("sigma_rho_raw", "sigma_rho_scaled"):
                x = M[v][k][np.isfinite(M[v][k])]
                row.update({f"{k}_median": float(np.median(x)), f"{k}_p10": float(np.percentile(x, 10)),
                            f"{k}_p90": float(np.percentile(x, 90)), f"{k}_frac_pos": float((x > 0).mean())})
            s2 = S[v]["s2_full_mean"]
            for name, e in (("abs_log_s_star", np.abs(np.log(M[v]["s_star"]))), ("abs_rel_raw", M[v]["abs_rel_raw"]),
                            ("abs_rel_scale", M[v]["abs_rel_scale"])):
                row[f"frame_spearman_s2_mean_vs_{name}"] = spearman(s2, e)
            sig_rows.append(row)
        write_table(run_dir / "sigma_check.csv", sig_rows)
        summary["o1_sigma"] = sig_rows

        # ---------------- 6a. combo diagnostics (dev log choice 5; descriptive) ----------------
        diag = []
        dg = C["diagnostics"]
        for cond in ("cal", "uncal"):
            cname = "frozen" if cond == "cal" else "uncal"
            for v in C["conditions"][cond]["rows"]:
                avail = avail_map[(cond, v)]
                members = comms[v][cname]
                signed = np.nanmedian(np.column_stack([get(v, m, "signed") for m in members]), axis=1)
                own_bias = -np.log(M[v]["s_star"])           # median log(pred / gt), GT-based
                for lab in dg["bias_labels"]:
                    y = Y[(v, lab)]
                    if not is_stable(y, lab_cfg["unstable_min_frac"]):
                        continue
                    base = {"condition": cond, "variant": v, "label": lab}
                    X = np.column_stack([S[v][s] for s in avail])
                    fit = fit_logistic(X, y, L2)
                    for s, b in zip(avail, fit["beta"][1:]):
                        diag.append({**base, "kind": "coef_full_data", "name": s, "value": float(b)})
                    keep = [s for s in avail if s not in dg["committee_signals"]]
                    if keep and len(keep) < len(avail):
                        x = lodo_probabilities(np.column_stack([S[v][s] for s in keep]), y, scenes, L2)
                        e = auc_entry(x, y, scenes, True, R, SEED)
                        diag.append({**base, "kind": "combo_without_committee", "name": "+".join(keep),
                                     "value": e["auroc"], "lo": e["lo"], "hi": e["hi"]})
                    for nm, arr in (("own_log_bias", own_bias), (f"signed_vs_{cname}_committee", signed)):
                        diag.append({**base, "kind": "median_fail", "name": nm, "value": float(np.nanmedian(arr[y]))})
                        diag.append({**base, "kind": "median_ok", "name": nm, "value": float(np.nanmedian(arr[~y]))})
                    for m in members:
                        mb = -np.log(M[m]["s_star"])
                        diag.append({**base, "kind": "median_fail", "name": f"member_log_bias:{m}",
                                     "value": float(np.nanmedian(mb[y]))})
                        diag.append({**base, "kind": "median_ok", "name": f"member_log_bias:{m}",
                                     "value": float(np.nanmedian(mb[~y]))})
        write_table(run_dir / "combo_diag.csv", diag)
        log.info("6a. combo diagnostics done")

        # ---------------- 6b. single-reference law (dev log choice 6; descriptive) ----------------
        pl = []
        for m in variants:
            bm = -np.log(M[m]["s_star"])
            for r in variants:
                if r == m:
                    continue
                br = -np.log(M[r]["s_star"])
                base = {"target": m, "reference": r, "same_arch": arch[m] == arch[r],
                        "ratio": dev_mean[r] / dev_mean[m],
                        "bias_spearman_target_ref": spearman(bm, br)}
                for lab in dg["pair_labels"]:
                    y = Y[(m, lab)]
                    if not is_stable(y, lab_cfg["unstable_min_frac"]):
                        continue
                    row = dict(base, label=lab, ref_bias_median_fail=float(np.median(br[y])),
                               ref_bias_median_ok=float(np.median(br[~y])),
                               target_bias_median_fail=float(np.median(bm[y])))
                    e = auc_entry(get(m, r, "abs"), y, scenes, lab in dg["pair_ci_labels"], R, SEED)
                    row.update(auroc=e["auroc"], lo=e["lo"], hi=e["hi"], n=e["n"], pos=e["pos"])
                    row["auroc_scale"] = auc_entry(np.abs(get(m, r, "signed")), y, scenes, False, 0, 0)["auroc"]
                    row["auroc_struct"] = auc_entry(get(m, r, "struct"), y, scenes, False, 0, 0)["auroc"]
                    pl.append(row)
        write_table(run_dir / "pair_law.csv", pl)
        b1, b2 = (float(x) for x in dg["ratio_bins"])
        law = {}
        for lab in dg["pair_labels"]:
            for name, lo_, hi_ in (("ratio_lt_%g" % b1, -np.inf, b1), ("ratio_%g_%g" % (b1, b2), b1, b2),
                                   ("ratio_ge_%g" % b2, b2, np.inf)):
                a = np.array([q["auroc"] for q in pl if q["label"] == lab and lo_ <= q["ratio"] < hi_])
                law[f"{lab}:{name}"] = {"pairs": int(a.size),
                                        "auroc_ge_good": int((a >= float(dg["auroc_good"])).sum()),
                                        "auroc_le_null": int((a <= float(dg["auroc_null"])).sum()),
                                        "auroc_median": float(np.median(a)) if a.size else float("nan"),
                                        "auroc_min": float(a.min()) if a.size else float("nan"),
                                        "auroc_max": float(a.max()) if a.size else float("nan")}
        for lab in dg["pair_labels"]:
            sel = [q for q in pl if q["label"] == lab and np.isfinite(q["auroc"])]
            law[f"{lab}:spearman_ratio_auroc"] = {
                "pairs": len(sel), "all": spearman([q["ratio"] for q in sel], [q["auroc"] for q in sel]),
                "cross_arch_pairs": sum(not q["same_arch"] for q in sel),
                "cross_arch": spearman([q["ratio"] for q in sel if not q["same_arch"]],
                                       [q["auroc"] for q in sel if not q["same_arch"]])}
        summary["pair_law"] = law
        log.info("6b. pair law done: %s", law)

        # ---------------- 6c. shared difficulty (dev log choice 7; descriptive, GT-based) ----------------
        sh = []
        for a in variants:
            ya = Y[(a, "q80")]
            for b in variants:
                if b == a:
                    continue
                yb = Y[(b, "q80")]
                sh.append({"a": a, "b": b,
                           "spearman_abs_rel_raw": spearman(M[a]["abs_rel_raw"], M[b]["abs_rel_raw"]),
                           "spearman_abs_rel_scale": spearman(M[a]["abs_rel_scale"], M[b]["abs_rel_scale"]),
                           "p_b_fails_given_a_fails_q80": float(yb[ya].mean()),
                           "p_b_fails_q80": float(yb.mean())})
        write_table(run_dir / "shared.csv", sh)
        log.info("6c. shared difficulty done")

        # ---------------- 6. kill checks ----------------
        kill = {"T1": t1_check({v: float(Y[(v, "abs015")].mean()) for v in kill_cfg["t1_rows"]},
                               float(kill_cfg["t1_rate_below"])),
                "T1_prime": t1p_check(float(Y[(C["conditions"]["cal"]["best"], "abs015")].mean()), uncal_best,
                                      float(kill_cfg["t1p_cal_rate_below"]), float(kill_cfg["t1p_auroc"]),
                                      float(kill_cfg["t1p_ci_lo"])),
                "T2": t2_check(t2_rows, int(C["failure_types"]["min_type_frames"]), float(kill_cfg["t2_delta"])),
                "T2_rows": t2_rows}
        (run_dir / "kill.json").write_text(json.dumps(clean(kill), indent=1), encoding="utf-8")
        summary["kill"] = kill
        (run_dir / "summary.json").write_text(json.dumps(clean(summary), indent=1, allow_nan=False), encoding="utf-8")
        log.info("kill: T1' triggered=%s, T2 triggered=%s", kill["T1_prime"]["triggered"], kill["T2"]["triggered"])
        status = "completed"
    finally:
        manifest["extra"] = {"outputs": sorted(p.name for p in run_dir.iterdir())}
        if (run_dir / "summary.json").exists():
            manifest["extra"]["summary_sha256"] = sha256_file(run_dir / "summary.json")
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
