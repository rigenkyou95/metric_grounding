"""motion1 evaluation (reads LiDAR and the true translation): tables of the tuning scenes, or the single final evaluation.

Every ratio is taken on the cells the row covers: against ``A_corr`` (single-image depth x causal 3 s median of f1_s x
alpha) and against the raw ``A`` of motion0. The verdict takes the lower of the two levels. The ``oracle_C_*`` rows are computed here
from the stored lengths, because depth is proportional to the length.

``--scenes tuning`` compares the three length sources and applies the selection and the early-stop rule.
``--scenes evaluation`` needs the committed pre-registration and a clean tree and writes ``decision.json``.

Usage (mg-ff3d):
  python scripts/run_motion1_eval.py --scenes tuning|evaluation --c outputs/<run>_motion1_c_<scenes>
      --b outputs/<run>_motion0_est_<scenes> [--d mapanything=outputs/<run> pi3=outputs/<run>] [--suffix _prelim]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
from run_motion0_eval import covered, load_est, load_labels, offset_from_heading, select_setting  # noqa: E402

from metric_grounding.alpha0.common import consume, fnum, json_safe, read_csv, write_csv  # noqa: E402
from metric_grounding.eval import motion0 as m0  # noqa: E402
from metric_grounding.eval import motion1 as m1  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.geometry.motion_length import causal_median  # noqa: E402
from metric_grounding.geometry.motion_rotation import rotation_angle_deg  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun, tree_digest  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402

CONFIG = "configs/experiments/motion1_v1.yaml"
PREREG = "docs/motion/motion1_preregistration.md"


def check_alpha(C, tuning, inputs) -> float:
    """alpha of the config, recomputed from the LiDAR height check of the tuning scenes."""
    p = REPO / C["height"]["source"] / "per_frame.csv"
    inputs[str(p)] = sha256_file(p)
    if inputs[str(p)] != C["height"]["per_frame_sha256"]:
        raise SystemExit("height check changed")
    by = {}
    for r in read_csv(p):
        if r["scene"] in tuning and r["log_h_ratio"]:
            by.setdefault(r["scene"], []).append(float(r["log_h_ratio"]))
    alpha = float(np.exp(np.median([np.median(v) for v in by.values()])))
    if len(by) != len(tuning) or abs(alpha - float(C["height"]["alpha"])) > 1e-9:
        raise SystemExit(f"alpha {alpha} from {len(by)} scenes differs from the config")
    return alpha


def cell_ratios(L, C0, C, d_runs, inputs):
    """Per label cell: log(prediction / truth) of the raw single-image depth and of every D row; near-LiDAR scales of D."""
    frames = {(r["scene"], r["sample_idx"]): r for r in read_csv(REPO / C0["inputs"]["frames"] / "frames.csv")}
    ddir, near = REPO / C0["inputs"]["depth"][C["road_scale"]["variant"]], C["d"]["near_scale_range_m"]
    names = ["A"] + [f"{m}|{r}" for m in d_runs for r in C["d"]["views"]]
    out, scale = {k: np.full(len(L["key"]), np.nan) for k in names}, {k: np.full(len(L["key"]), np.nan) for k in names[1:]}
    rc = np.array([k.split("/")[2:] for k in L["key"]], dtype=int)
    for ref in np.unique(L["ref"]):
        sc, sid = str(ref).split("/")
        F, name, at = frames[(sc, sid)], f"{sc}/{int(sid):04d}.npz", np.flatnonzero(L["ref"] == ref)
        gp = REPO / C0["inputs"]["gt"] / name
        inputs[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            idx, gt, shape = z["idx"], z["depth"].astype(np.float64), z["shape"]
        with np.load(REPO / C0["inputs"]["road"] / name) as z:
            road = np.unpackbits(z["road_bits"], count=int(np.prod(z["shape"]))).astype(bool).reshape(z["shape"])
        pts = m1.cell_points(idx, gt, shape, road, float(F["fx"]), float(F["cx"]), C0["data"])
        with np.load(ddir / name) as z:
            pred = {"A": z["depth"].reshape(-1)[idx].astype(np.float64)}
        v, u = np.divmod(idx.astype(np.int64), int(shape[1]))
        for m, d in d_runs.items():
            for r in C["d"]["views"]:
                with np.load(d / "depth" / r / f"{sc}_{int(sid):04d}.npz") as z:
                    g = zc.CropGeometry(*(int(x) for x in z["geometry"]))
                    pred[f"{m}|{r}"] = zc.bilinear_nan(z["depth"], *g.to_crop(u, v))
        for k, p in pred.items():
            if k != "A":
                ok = np.isfinite(p)
                scale[k][at] = m0.oracle_near_scale(p[ok], gt[ok], near)
            for i in at:
                q = pts[tuple(rc[i])]
                out[k][i] = m1.median_log_ratio(p[q], gt[q])
    return out, scale


def plot_curve(curve, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"A_corr": ("#666666", "s"), "oracle_t_3s": ("#9AA5B1", "D"), "C_3s": ("#1F6FB4", "o"), "D_3s mapanything": ("#E08A1E", "^"), "D_3s pi3": ("#3B8E5A", "v")}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for r, (c, mk) in style.items():
        v = [k for k in curve if k["row"] == r]
        if v:
            ax.plot([(k["z_lo"] + k["z_hi"]) / 2 for k in v], [k["err_pct"] for k in v], color=c, marker=mk, label=r)
    ax.set(xlabel="distance z (m)", ylabel="mean over scenes of the median error (%)", ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", required=True, choices=("tuning", "evaluation"))
    ap.add_argument("--c", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--d", nargs="*", default=[])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    final = a.scenes == "evaluation"
    if final:
        check_preregistration(REPO, REPO / PREREG, REPO / CONFIG)
        if a.suffix:
            raise SystemExit("the final evaluation takes no suffix")
    C, inputs = load_yaml(REPO / CONFIG), {}
    if sha256_file(REPO / C["motion0"]["config"]) != C["motion0"]["config_sha256"]:
        raise SystemExit("motion0 config changed")
    C0 = load_yaml(REPO / C["motion0"]["config"])
    G, n, tuning = C["gate"], int(C["gate"]["min_cells_per_scene"]), set(C0["data"]["tuning_scenes"])
    thr, alpha = float(C0["selected"]["zncc_min"]), check_alpha(C, tuning, inputs)
    ldir, idir, cdir = REPO / C["motion0"]["labels"], REPO / C["motion0"]["inputs"], Path(a.c).resolve()
    lm = consume(ldir, ["labels.csv"], inputs)
    consume(idir, ["oracle_translation.csv", "oracle_rotation.npz"], inputs)
    L = load_labels(ldir, tuning, not final)
    E, cm = load_est(cdir, L["key"], inputs)
    B, bm = load_est(Path(a.b).resolve(), L["key"], inputs)
    d_runs = {k: Path(v).resolve() for k, v in (x.split("=", 1) for x in a.d)}
    dm = {k: consume(v, ["windows.csv", "views.csv"], inputs) for k, v in d_runs.items()}
    for k, m in dm.items():
        for r in C["d"]["views"]:
            dig, h = tree_digest(d_runs[k] / "depth" / r)
            if dig != m["extra"][f"depth/{r}_digest"]:
                raise SystemExit(f"{d_runs[k]}: files changed")
            inputs.update(h)
        if m["config"]["model"] != k or m["config"]["trial"]:
            raise SystemExit(f"{d_runs[k]}: not the full {k} run")
    sha = sha256_file(REPO / CONFIG)
    for m in (cm, bm, *dm.values()):
        if m["config"]["scenes"] != a.scenes or m["extra"]["gt_guard"]["blocked"]:
            raise SystemExit("an estimate run does not fit")
        if final and (m["git"]["dirty"] is not False or (m is not bm and m["config"]["config_sha256"] != sha)):
            raise SystemExit("a consumed run was made on a dirty tree or with another config")
    if final and not C["selected"]:
        raise SystemExit("no selected setting in the config")
    rc = {"stage": "motion1_eval", "scenes": a.scenes, "config_file": CONFIG, "config_sha256": sha, "c_run": str(cdir), "b_run": a.b, "d_runs": a.d}
    with StageRun(REPO, REPO / "outputs", f"motion1_eval_{a.scenes}{a.suffix}", rc, inputs, int(C["seed"]), sys.argv) as run:
        ratios, near_scale = cell_ratios(L, C0, C, d_runs, inputs)
        # ---- control rows
        rank = {f"{r['scene']}/{r['sample_idx']}": int(r["time_rank"]) for r in read_csv(idir / "refs.csv")}
        sig = REPO / C0["inputs"]["signals"] / "signals_per_frame.csv"
        inputs[str(sig)], f1 = sha256_file(sig), {}
        for r in read_csv(sig):
            if r["variant"] == C["road_scale"]["variant"] and r["f1_valid"] == "1":
                f1.setdefault(r["scene"], {})[int(r["time_rank"])] = float(r["f1_s"])
        refs, inv = np.unique(L["ref"], return_inverse=True)
        single, med3 = np.array([[f1[k.split("/")[0]].get(rank[k], np.nan),
                                  causal_median(list(f1[k.split("/")[0]]), list(f1[k.split("/")[0]].values()), rank[k], 30, C["road_scale"]["min_valid_share"])]
                                 for k in map(str, refs)]).T
        A, A_corr = m1.scaled_error(ratios["A"], single[inv]), m1.scaled_error(ratios["A"], med3[inv] * alpha)
        gap = float(np.nanmax(np.abs(A - L["err_A"])))
        if gap > 1e-6 or (np.isnan(A) != np.isnan(L["err_A"])).any():
            raise SystemExit(f"row A differs from motion0 by {gap}")
        ref_rows, base = {"A_corr": A_corr, "A": A}, np.isfinite(A_corr) & np.isfinite(A)
        # ---- lengths per window
        W = {(f"{r['scene']}/{r['sample_idx']}", r["row"]): r for r in read_csv(cdir / "windows.csv")}
        T = {f"{r['scene']}/{r['sample_idx']}": {o: float(np.linalg.norm([float(r[f"t{x}_{o}"]) for x in "xyz"])) for o in C["rows"]["3s"]}
             for r in read_csv(idir / "oracle_translation.csv")}
        col = lambda f: np.array([f(str(k)) for k in refs])[inv]                                      # noqa: E731
        check = {w: col(lambda k, w=w: fnum(W[(k, w)]["check"])) for w in C["rows"]}
        agree = {w: np.nan_to_num(v, nan=np.inf) <= float(C["check"]["max_abs_log_ratio"]) for w, v in check.items()}
        true30, sources = col(lambda k: T[k][30]), cm["config"]["sources"]
        len30 = {s: col(lambda k, s=s: fnum(W[(k, "3s")][f"{s}_30"])) for s in sources}
        lrows = []
        for k in map(str, refs):
            for w, off in C["rows"].items():
                r, o = W[(k, w)], off[-1]
                q = {"scene": k.split("/")[0], "sample_idx": k.split("/")[1], "row": w, "true_length_m": T[k][o], "check": fnum(r["check"])}
                for s in sources:
                    x = np.array([fnum(r[f"{s}_{j}"]) for j in off])
                    t = np.array([T[k][j] for j in off])
                    q |= {f"{s}_log_err": float(np.log(x[-1] / t[-1])), f"{s}_shape_err": float(np.max(np.abs(np.log(x / x[-1] / (t / t[-1])))))}
                lrows.append(q)
        write_csv(run.dir / "length_errors.csv", lrows)
        # ---- the rotations must be those of motion0 (same images, same code): largest difference to the B run
        Rb = {(r["scene"], r["sample_idx"], r["offset"]): r for r in read_csv(Path(a.b) / "rotations.csv") if r["mode"] == "rot5"}
        mat = lambda r: np.array([[fnum(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])             # noqa: E731
        rd = [rotation_angle_deg(mat(r), mat(Rb[(r["scene"], r["sample_idx"], r["offset"])])) for r in read_csv(cdir / "rotations.csv") if r["r00"] != ""]
        masks = {g: (L["group"] == g) & L["static"] & base for g in ("main", "near", "far_side")}
        rel = lambda z: np.abs(z / L["z"] - 1)                                                            # noqa: E731
        stat = lambda m, e, c: m1.row_stats(L["scene"], m, e, c, ref_rows, n)                             # noqa: E731
        ce = lambda s, w: covered(E, f"{s}|{w}", thr)                                                     # noqa: E731

        def c_rows(s):
            z3, z2, on = E[f"{s}|3s|z"], E[f"{s}|2s|z"], ce(s, "3s") & agree["3s"]
            zb, cb = B["rot5|w24|oracle_t_3s|mean|z"], covered(B, "rot5|w24|oracle_t_3s|mean", thr)
            return {"C_3s": (rel(z3), on), "C_2s": (rel(z2), ce(s, "2s") & agree["2s"]), "C_nobias": (rel(z3 / alpha), on),
                    "C_no_check": (rel(z3), ce(s, "3s")), "C_3s_or_A": (np.where(on, rel(z3), A), np.ones(len(on), bool)),
                    "oracle_C_total": (rel(z3 * true30 / len30[s]), on), "oracle_C_ratio": (rel(zb * len30[s] / true30), cb & agree["3s"]),
                    "oracle_t_3s": (rel(zb), cb)}

        S = C["selected"]
        summ = {"alpha": alpha, "row_A_max_diff_to_motion0": gap, "rotation_max_diff_to_motion0_deg": float(np.max(rd)), "d_models": list(d_runs)}
        if not final:
            table = []
            for s in C["tuning"]["source"]:
                r = c_rows(s)
                table.append({"source": s, **stat(masks["main"], *r["C_3s"]), "near_err_pct": stat(masks["near"], *r["C_3s"])["err_pct"]}
                             | {f"no_check_{k}": v for k, v in stat(masks["main"], *r["C_no_check"]).items() if k in ("err_pct", "ratio_A_corr", "coverage_pct")})
            write_csv(run.dir / "tuning_grid.csv", table)
            pick = select_setting(table, C["tuning"])
            summ["selected"] = None if pick is None else {"source": pick["source"]}
            summ["c_enters_evaluation"] = bool(pick is not None and pick["ratio_A_corr"] <= float(C["tuning"]["max_ratio_to_enter"]))
            S = summ["selected"] or {"source": min(table, key=lambda t: np.nan_to_num(t["err_pct"], nan=np.inf))["source"]}
            for t in table:
                run.log.info("%s", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})
        rows = c_rows(S["source"])
        for m in d_runs:
            sw = {(f"{r['scene']}/{r['sample_idx']}", r["row"]): fnum(r["scale"]) for r in read_csv(d_runs[m] / "windows.csv")}
            for r in C["d"]["views"]:
                e = m1.scaled_error(ratios[f"{m}|{r}"], col(lambda k, r=r: sw[(k, r)]) * alpha)
                rows[f"D_{r} {m}"] = (e, np.isfinite(e))
            if C["d"]["models"][m]["intrinsics"]:                                                         # the metric model
                e = m1.scaled_error(ratios[f"{m}|3s"], 1.0)
                rows[f"D_raw {m}"] = (e, np.isfinite(e))
            e = m1.scaled_error(ratios[f"{m}|3s"], near_scale[f"{m}|3s"])
            rows[f"oracle_D_near {m}"] = (e, np.isfinite(e))
        full = np.ones(len(A), bool)
        rows |= {"A_corr": (A_corr, full), "A": (A, full)}
        write_csv(run.dir / "rows.csv", [{"group": g, "row": r, **stat(m, *v)} for g, m in masks.items() for r, v in rows.items()])
        z, x, t = L["z"], L["lateral"], L["travel_m"]
        h = offset_from_heading(L, idir, REPO / C0["inputs"]["frames"] / "frames.csv")
        strata = {"z 80-120": z < 120, "z 120-200": z >= 120, "lateral <4": x < 4, "lateral 4-30": x >= 4, "travel <20": t < 20,
                  "travel 20-40": (t >= 20) & (t < 40), "travel >=40": t >= 40, "off heading <4": h < 4, "off heading 4-30": (h >= 4) & (h < 30)}
        mains = ["C_3s"] + [f"D_3s {m}" for m in d_runs]
        write_csv(run.dir / "strata.csv", [{"row": r, "stratum": k, **stat(masks["main"] & m, *rows[r])} for r in mains + ["C_2s"] for k, m in strata.items()])
        per = []
        for r in mains:
            k = masks["main"] & rows[r][1] & np.isfinite(rows[r][0])
            for s in np.unique(L["scene"]):
                q, all_ = k & (L["scene"] == s), masks["main"] & (L["scene"] == s)
                v = [100 * float(np.median(e[q])) if q.any() else "" for e in (rows[r][0], A_corr, A)]
                per.append({"row": r, "scene": s, "cells": int(all_.sum()), "covered": int(q.sum()), "err_pct": v[0], "A_corr_pct": v[1], "A_pct": v[2]})
        write_csv(run.dir / "per_scene.csv", per)
        bins = np.arange(80, 201, 15)
        curve = [{"z_lo": lo, "z_hi": hi, "row": r, **stat(masks["main"] & (z >= lo) & (z < hi), *rows[r])}
                 for lo, hi in zip(bins[:-1], bins[1:]) for r in ("A_corr", "oracle_t_3s", *mains)]
        write_csv(run.dir / "error_vs_distance.csv", curve)
        plot_curve(curve, run.dir / "error_vs_distance.png")
        # ---- verdict quantities; on the tuning scenes only a description
        near_err, boot = stat(masks["near"], *rows["C_3s"])["err_pct"] / 100, (n, G["resamples"], G["bootstrap_seed"])
        summ |= {"source": S["source"], "near_error_C": near_err, "near_ok_C": bool(near_err <= G["near_max_error"]), "rows": {}, "pairs": {}}
        for r in mains + ["C_2s"]:
            s = stat(masks["main"], *rows[r])
            ci = m1.ratio_ci(L["scene"], masks["main"], *rows[r], A_corr, *boot)
            ca, ahead = m1.ratio_ci(L["scene"], masks["main"], *rows[r], A, *boot), masks["main"] & (h < 4)
            o = {f"ratio_{k}": m1.ratio_ci(L["scene"], ahead, *rows[r], e, *boot) for k, e in ref_rows.items()}
            summ["rows"][r] = {"coverage": s["coverage_pct"] / 100, "ratio_A_corr": ci, "ratio_A": ca,
                               "off_heading_lt4": o | {"coverage": stat(ahead, *rows[r])["coverage_pct"] / 100}}
            if final and r != "C_2s":
                lev = {f"verdict_{k}": m1.level(summ["rows"][r][f"ratio_{k}"]["estimate"], summ["rows"][r][f"ratio_{k}"]["hi"], s["coverage_pct"] / 100, G)
                       for k in G["denominators"]}
                enough = sum(int((masks["main"] & (L["scene"] == q)).sum()) >= n for q in np.unique(L["scene"])) >= G["min_scenes"]
                rep = all(v["ok"] for v in lm["extra"]["reproduction"].values())
                summ["rows"][r] |= lev
                summ["rows"][r]["verdict"] = m1.lower_level(list(lev.values())) if enough and rep and (r != "C_3s" or summ["near_ok_C"]) else "no_conclusion"
        for name, (p, q) in {"C_2s - C_3s": ("C_2s", "C_3s"), **{f"D_3s {m} - C_3s": (f"D_3s {m}", "C_3s") for m in d_runs},
                             **{f"D_3s {m} - D_1view {m}": (f"D_3s {m}", f"D_1view {m}") for m in d_runs},
                             **{f"D_2s {m} - D_3s {m}": (f"D_2s {m}", f"D_3s {m}") for m in d_runs}}.items():
            summ["pairs"][name] = m1.difference_ci(L["scene"], masks["main"], *rows[p], *rows[q], *boot)
        (run.dir / ("decision.json" if final else "summary.json")).write_text(json.dumps(json_safe(summ), indent=1), encoding="utf-8")
        run.log.info("%s", json.dumps(json_safe({k: v for k, v in summ.items() if k not in ("rows", "pairs")})))
        for r in rows:
            run.log.info("%s %s", r, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stat(masks["main"], *rows[r]).items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
