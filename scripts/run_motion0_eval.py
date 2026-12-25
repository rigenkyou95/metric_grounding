"""motion0 step 3 (evaluation side): tables of the tuning scenes, or the single final evaluation with ``decision.json``.

``--scenes tuning`` compares the settings of the tuning grid, applies the selection rule of the config and writes the
near-control check and the rotation statistics. ``--scenes evaluation`` needs the committed pre-registration and a
clean tree and applies the frozen gate.

Usage (mg-ff3d):
  python scripts/run_motion0_eval.py --labels outputs/<run>_motion0_labels --est outputs/<run>_motion0_est_<scenes>
         [--pose outputs/<run>_motion0_est_<scenes>_pose] --scenes tuning|evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0.common import consume, json_safe, read_csv, write_csv  # noqa: E402
from metric_grounding.eval import motion0 as m0  # noqa: E402
from metric_grounding.eval.bootstrap import cluster_bootstrap  # noqa: E402
from metric_grounding.geometry.motion_rotation import rotation_angle_deg  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun, tree_digest  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402

CONFIG = "configs/experiments/motion0_v1.yaml"
PREREG = "docs/motion/motion0_preregistration.md"
A_ERR = ("err_A", "err_A_near", "err_A_unidepth_K", "err_A_moge2")


def load_labels(d: Path, tuning, want_tuning: bool):
    rows = [r for r in read_csv(d / "labels.csv") if (r["scene"] in tuning) == want_tuning]
    L = {k: np.array([r[k] for r in rows]) for k in ("scene", "group")}
    L["key"] = np.array([f"{r['scene']}/{r['sample_idx']}/{r['row']}/{r['col']}" for r in rows])
    for k in ("z", "lateral", "travel_m", *A_ERR):
        L[k] = np.array([float(r[k]) for r in rows])
    L["u"] = np.array([float(r["u"]) for r in rows])
    L["ref"] = np.array([f"{r['scene']}/{r['sample_idx']}" for r in rows])
    L["static"] = np.array([r["static"] == "1" for r in rows])
    return L


def load_est(d: Path, keys: np.ndarray, inputs: dict):
    """Estimates aligned with the label rows; every labelled cell must have exactly one estimate."""
    m = consume(d, [], inputs)
    dig, h = tree_digest(d / "cells")
    if dig != m["extra"]["cells_digest"]:
        raise SystemExit(f"{d}: files changed")
    inputs.update(h)
    parts = [dict(np.load(p)) for p in sorted((d / "cells").glob("*.npz"))]
    E = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    key = np.array(["/".join(x) for x in zip(E["scene"], E["sample_idx"], E["row"], E["col"])])
    o = np.argsort(key)
    if len(key) != len(keys) or len(np.unique(key)) != len(key):
        raise SystemExit("cells of the estimate and of the labels differ")
    j = o[np.searchsorted(key[o], keys)]
    if (key[j] != keys).any():
        raise SystemExit("cells of the estimate and of the labels differ")
    return {k: v[j] for k, v in E.items()}, m


def offset_from_heading(L, inputs_run: Path, frames_csv: Path):
    """Distance (m) of every cell from the driving direction of the last 0.5 s, at the depth of the cell. Descriptive only:
    the camera looks about 3 deg to the left of the driving direction, so ``lateral`` is not measured from it."""
    c = {f"{r['scene']}/{r['sample_idx']}": float(r["tx_5"]) / float(r["tz_5"]) for r in read_csv(inputs_run / "oracle_translation.csv")}
    K = {f"{r['scene']}/{r['sample_idx']}": (float(r["fx"]), float(r["cx"])) for r in read_csv(frames_csv)}
    fx, cx = np.array([K[k] for k in L["ref"]]).T
    return np.abs((L["u"] - cx) / fx - np.array([c[k] for k in L["ref"]])) * L["z"]


def row_stats(L, sel, err, cov, n):
    """Scene statistic of a row and of row A on the covered cells of ``sel``, with coverage."""
    k = sel & cov
    b, ns = m0.scene_stat(L["scene"][k], err[k], n)
    a, _ = m0.scene_stat(L["scene"][k], L["err_A"][k], n)
    c, _ = m0.scene_coverage(L["scene"][sel], cov[sel], n)
    return {"err_pct": 100 * b, "A_same_cells_pct": 100 * a, "ratio": b / a if a else float("nan"), "coverage_pct": 100 * c,
            "cells": int(sel.sum()), "covered": int(k.sum()), "scenes": ns}


def rel_err(E, key, z):
    with np.errstate(invalid="ignore"):
        return np.abs(E[f"{key}|z"] / z - 1)


def covered(E, key, thr):
    return np.isfinite(E[f"{key}|z"]) & (E[f"{key}|zncc"] >= thr)


def rotation_table(d: Path, inputs_run: Path):
    """Per window: half difference and difference to the dataset rotation (evaluation side)."""
    with np.load(inputs_run / "oracle_rotation.npz") as z:
        G = {(str(s), str(i), int(o)): R for s, i, Rs in zip(z["scene"], z["sample_idx"], z["R_ref_past"]) for o, R in zip(z["offsets"], Rs)}
    out = []
    for r in read_csv(d / "rotations.csv"):
        R = None if r["r00"] == "" else np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
        g = G[(r["scene"], r["sample_idx"], int(r["offset"]))]
        out.append({k: r[k] for k in ("scene", "sample_idx", "time_rank", "mode", "offset", "tracks", "inlier_rate", "half_diff_deg")}
                   | {"dataset_turn_deg": rotation_angle_deg(np.eye(3), g),
                      "dataset_diff_deg": "" if R is None else rotation_angle_deg(R, g)})
    return out


def rotation_summary(rows):
    out = []
    for m in sorted({r["mode"] for r in rows}):
        for o in sorted({int(r["offset"]) for r in rows}):
            v = [r for r in rows if r["mode"] == m and int(r["offset"]) == o]
            f = {"mode": m, "offset": o, "windows": len(v), "failed": sum(r["dataset_diff_deg"] == "" for r in v)}
            ok = [r for r in v if r["dataset_diff_deg"] != ""]
            for k in ("tracks", "inlier_rate", "half_diff_deg", "dataset_diff_deg"):
                x = np.array([float(r[k]) for r in ok])
                f |= {f"{k}_p{p}": float(np.percentile(x, p)) if x.size else float("nan") for p in (10, 50, 90)}
            out.append(f)
    return out


def plot_curve(curve, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for r, c, mk in (("A", "#666666", "s"), ("oracle_t_2s", "#E08A1E", "^"), ("oracle_t_3s", "#1F6FB4", "o")):
        v = [k for k in curve if k["row"] == r]
        ax.plot([(k["z_lo"] + k["z_hi"]) / 2 for k in v], [k["err_pct"] for k in v], color=c, marker=mk, label=r)
    ax.set(xlabel="distance z (m)", ylabel="mean over scenes of the median error (%)", ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def select_setting(table, T):
    """Lowest main-row error among settings with enough coverage; within ``tie_pp`` of it, the first in list order."""
    ok = [r for r in table if r["coverage_pct"] >= 100 * T["min_coverage"] and np.isfinite(r["err_pct"])]
    if not ok:
        return None
    best = min(r["err_pct"] for r in ok)
    return next(r for r in ok if r["err_pct"] < best + T["tie_pp"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--est", required=True)
    ap.add_argument("--pose")
    ap.add_argument("--scenes", required=True, choices=("tuning", "evaluation"))
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    final = a.scenes == "evaluation"
    if final:
        check_preregistration(REPO, REPO / PREREG, REPO / CONFIG)
        if a.suffix or not a.pose:
            raise SystemExit("the final evaluation takes no suffix and needs --pose")
    C, inputs = load_yaml(REPO / CONFIG), {}
    T, G, n = C["tuning"], C["gate"], int(C["gate"]["min_cells_per_scene"])
    ldir, edir = Path(a.labels).resolve(), Path(a.est).resolve()
    lm = consume(ldir, ["labels.csv", "summary.json"], inputs)
    L = load_labels(ldir, set(C["data"]["tuning_scenes"]), not final)
    E, em = load_est(edir, L["key"], inputs)
    if em["config"]["scenes"] != a.scenes or em["extra"]["gt_guard"]["blocked"]:
        raise SystemExit("estimate run does not fit")
    if final:                                                   # official runs only: clean commit, same frozen config, one inputs run
        used = [lm, em, consume(Path(a.pose).resolve(), [], inputs), consume(Path(em["config"]["inputs_run"]), [], inputs)]
        if any(m["git"]["dirty"] is not False or m["config"]["config_sha256"] != sha256_file(REPO / CONFIG) for m in used):
            raise SystemExit("a consumed run was made on a dirty tree or with another config")
        if used[2]["config"]["inputs_run"] != em["config"]["inputs_run"] or lm["extra"]["inputs_run"] != Path(em["config"]["inputs_run"]).name:
            raise SystemExit("the consumed runs do not share one inputs run")
    rc = {"stage": "motion0_eval", "scenes": a.scenes, "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "labels_run": str(ldir), "est_run": str(edir), "pose_run": a.pose}
    main_, near, far = ((L["group"] == g) & L["static"] for g in ("main", "near", "far_side"))
    with StageRun(REPO, REPO / "outputs", f"motion0_eval_{a.scenes}{a.suffix}", rc, inputs, int(C["seed"]), sys.argv) as run:
        rot = rotation_table(edir, Path(em["config"]["inputs_run"]))
        write_csv(run.dir / "rotation_per_window.csv", rot)
        write_csv(run.dir / "rotation_summary.csv", rotation_summary(rot))
        S = C["selected"]
        if not final:
            table = []
            for mode in T["rotation"]:
                for w in T["window_px"]:
                    for mg in T["merge"]:
                        for thr in T["zncc_min"]:
                            k = f"{mode}|w{w}|oracle_t_3s|{mg}"
                            err, cov = rel_err(E, k, L["z"]), covered(E, k, thr)
                            table.append({"rotation": mode, "window_px": w, "merge": mg, "zncc_min": thr, **row_stats(L, main_, err, cov, n),
                                          "near_err_pct": row_stats(L, near, err, cov, n)["err_pct"]})
            write_csv(run.dir / "tuning_grid.csv", table)
            pick = select_setting(table, T)
            S = None if pick is None else {k: pick[k] for k in ("rotation", "window_px", "merge", "zncc_min")}
            (run.dir / "selected.json").write_text(json.dumps(json_safe({"selected": S, "row": pick}), indent=1), encoding="utf-8")
            run.log.info("selected: %s", pick)
            if S is None:
                return 0
        # all rows with the selected setting
        tail = f"{S['merge']}"
        head = f"{S['rotation']}|w{S['window_px']}"
        rows = {r: (rel_err(E, f"{head}|{r}|{tail}", L["z"]), covered(E, f"{head}|{r}|{tail}", S["zncc_min"])) for r in C["rows"]}
        if a.pose:
            P, pm = load_est(Path(a.pose).resolve(), L["key"], inputs)
            if pm["config"]["scenes"] != a.scenes:
                raise SystemExit("pose run does not fit")
            k = f"pose|w{S['window_px']}|oracle_pose_3s|{tail}"
            rows["oracle_pose_3s"] = (rel_err(P, k, L["z"]), covered(P, k, S["zncc_min"]))
        e3, c3 = rows["oracle_t_3s"]
        rows["oracle_t_3s_or_A"] = (np.where(c3, e3, L["err_A"]), np.ones(len(c3), bool))
        for name in A_ERR:
            rows[name[4:]] = (L[name], np.ones(len(c3), bool))
        tab = [{"group": g, "row": r, **row_stats(L, m, *v, n)} for g, m in (("main", main_), ("near", near), ("far_side", far)) for r, v in rows.items()]
        write_csv(run.dir / "rows.csv", tab)
        z, x, t = L["z"], L["lateral"], L["travel_m"]
        strata = {"z 80-120": z < 120, "z 120-200": z >= 120, "lateral <4": x < 4, "lateral 4-30": x >= 4,
                  "travel <20": t < 20, "travel 20-40": (t >= 20) & (t < 40), "travel >=40": t >= 40}
        h = offset_from_heading(L, Path(em["config"]["inputs_run"]), REPO / C["inputs"]["frames"] / "frames.csv")
        strata |= {"off heading <4 (descriptive)": h < 4, "off heading 4-30 (descriptive)": (h >= 4) & (h < 30)}
        write_csv(run.dir / "strata.csv", [{"stratum": k, **row_stats(L, main_ & m, e3, c3, n)} for k, m in strata.items()])
        B = main_ & c3
        per = [{"scene": s, "cells": int((main_ & (L["scene"] == s)).sum()), "covered": int((B & (L["scene"] == s)).sum()),
                "err_B_pct": 100 * float(np.median(e3[B & (L["scene"] == s)])) if (B & (L["scene"] == s)).any() else "",
                "err_A_pct": 100 * float(np.median(L["err_A"][B & (L["scene"] == s)])) if (B & (L["scene"] == s)).any() else ""}
               for s in np.unique(L["scene"])]
        write_csv(run.dir / "per_scene.csv", per)
        bins = np.arange(80, 201, 15)
        curve = [{"z_lo": lo, "z_hi": hi, "row": r, **row_stats(L, main_ & (z >= lo) & (z < hi), *rows[r], n)}
                 for lo, hi in zip(bins[:-1], bins[1:]) for r in ("oracle_t_3s", "oracle_t_2s", "A")]
        write_csv(run.dir / "error_vs_distance.csv", curve)
        plot_curve(curve, run.dir / "error_vs_distance.png")
        counts = {g: {"cells": int((L["group"] == g).sum()), "static": int(((L["group"] == g) & L["static"]).sum())} for g in ("main", "near", "far_side")}
        near_err = next(r for r in tab if r["group"] == "near" and r["row"] == "oracle_t_3s")["err_pct"] / 100
        summ = {"counts": counts, "selected": S, "near_error": near_err, "near_ok": bool(near_err <= G["near_max_error"])}
        for r in tab:
            run.log.info("%s", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
        if final:
            sc = L["scene"][B]
            eb, ea = e3[B], L["err_A"][B]
            # scene medians are fixed, so resampling scenes means averaging the medians of the drawn scenes
            mb, ma = m0.scene_medians(sc, eb, n), m0.scene_medians(sc, ea, n)
            names = sorted(mb)
            vb, va = np.array([mb[s] for s in names]), np.array([ma[s] for s in names])
            ci = cluster_bootstrap(names, lambda i: float(vb[i].mean() / va[i].mean()), int(G["resamples"]), int(G["bootstrap_seed"]))
            covg, _ = m0.scene_coverage(L["scene"][main_], c3[main_], n)
            per_scene_static = [int((main_ & (L["scene"] == s)).sum()) for s in np.unique(L["scene"])]
            scenes_ok = sum(v >= n for v in per_scene_static) >= G["min_scenes"]
            rep_ok = all(v["ok"] for v in lm["extra"]["reproduction"].values())
            crit = {"ratio": {"value": ci["estimate"], "limit": G["max_ratio"], "ok": bool(ci["estimate"] <= G["max_ratio"])},
                    "ratio_upper95": {"value": ci["hi"], "limit": G["max_ratio_upper"], "ok": bool(ci["hi"] < G["max_ratio_upper"])},
                    "coverage": {"value": covg, "limit": G["min_coverage"], "ok": bool(covg >= G["min_coverage"])}}
            checks = {"reproduction": rep_ok, "near_control": summ["near_ok"], "enough_static_scenes": bool(scenes_ok)}
            verdict = "no_conclusion" if not all(checks.values()) else ("pass" if all(c["ok"] for c in crit.values()) else "stop")
            summ |= {"verdict": verdict, "criteria": crit, "bootstrap": ci, "checks": checks,
                     "checks_outside_this_run": ["coordinate direction", "unit tests"]}
            (run.dir / "decision.json").write_text(json.dumps(json_safe(summ), indent=1), encoding="utf-8")
            run.log.info("verdict %s %s", verdict, crit)
        (run.dir / "summary.json").write_text(json.dumps(json_safe(summ), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
