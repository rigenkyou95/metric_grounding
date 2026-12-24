"""Post-hoc attribution of (ii) road's violations and sensitivity to suspicious GT (exploratory; D-A35.5; CPU).

Reads the outputs of diag_alpha0_ceiling.py and diag_alpha0_local.py plus the stored alpha'-0 tables.
1. attribution.csv: every violating frame gets the first matching cause of CAUSES (order fixed below, so shares add
   to 1); nonexclusive.csv gives the share each single change would fix.
2. sensitivity.csv: CRC (200 pre-registered splits) after leaving out
   - "suspect_scenes": the scenes whose GT looked false on the contact sheets (chosen AFTER seeing the residuals);
   - "sparse_near": every obstacle frame with d* < NEAR_M and fewer than SPARSE_N points in the GT window, on all
     rigs (a rule on the label only, it does not look at any method's residual);
   - "top1/2/3/5": the scenes with the largest own lambda (always lowers the cost by construction).
3. persistence.csv: is a missed / violating frame an isolated flicker? Frame-level only: the detection found nearby in
   time is not checked to be the same object (no ego motion is used), so the shares are upper limits.
   Columns *_<w>s use windows in SECONDS from the recorded timestamps; columns *_<w> count FRAMES and must not be read
   as time: 36 of the 75 DDAD development scenes are recorded at 1 Hz, the other scenes and rigs at about 10 Hz.
Nothing here changes the frozen verdict of alpha'-0.

Usage (mg-ff3d): python scripts/diag_alpha0_attribution.py --local outputs/<local run>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import numpy as np  # noqa: E402

import diag_alpha0_ceiling as dc  # noqa: E402
from metric_grounding.alpha0.common import read_csv, write_csv  # noqa: E402
from metric_grounding.eval import alpha0_rows as ar  # noqa: E402
from metric_grounding.eval import scene_cov as sc  # noqa: E402

SUSPECT = {"kitti": (), "ddad": ("000034", "000029"), "av2": ("12071817", "27fba275")}
NEAR_M, SPARSE_N = 15.0, 10
CAUSES = ("gt_suspect", "corridor_edge", "membership_after_scaling", "road_plane", "frame_scale",
          "support_or_height_rule", "fm_depth_at_obstacle")


def is_suspect(rig, scene):
    return str(scene).split("/")[-1].startswith(SUSPECT[rig]) if SUSPECT[rig] else False


def log_bound(d):
    """min(log d_max, log d), an empty corridor (non-finite d) counts as d_max."""
    return min(dc.LD, math.log(d)) if math.isfinite(d) else dc.LD


def fixes(r):
    """Which single changes would stop frame r from violating (r: numeric local-diagnostic row)."""
    y, lam, ld = math.log(r["d_star_10"]), r["lambda"], log_bound
    return {"corridor_edge": ld(r["d_road"]) - ld(r["d_star_08"]) <= lam,
            "membership_after_scaling": ld(r["d_rescaled"]) - y <= lam,
            "road_plane": ld(r["d_oplane"]) - y <= lam,
            "frame_scale": ld(r["d_oscale"]) - y <= lam or ld(r["d_oboth"]) - y <= lam,
            "support_or_height_rule": math.isfinite(r["r_obj"]) and r["r_obj"] <= lam}


def cause(r, suspect):
    if suspect:
        return CAUSES[0]
    fx = fixes(r)
    return next((c for c in CAUSES[1:-1] if fx[c]), CAUSES[-1])


def sens(rig):
    T = dc.load(rig)
    A = [T[k] for k in ("log_road", "y", "obs", "scene")]
    n = np.array([ar.fnum(x["lab_n_window_w10"]) for x in T["rows"]])
    sus = np.array([is_suspect(rig, s) for s in T["scene"]])
    sparse = T["obs"] & (T["d_star"] < NEAR_M) & (n < SPARSE_N)
    own = sorted(dc.build(*A), key=lambda s: -sc.scene_lambda(s, dc.ALPHA, float("inf")))
    drops = {"none": np.zeros(len(n), bool), "suspect_scenes": sus, "sparse_near": sparse}
    drops |= {f"top{q}": np.isin(T["scene"], [s.name for s in own[:q]]) for q in (1, 2, 3, 5)}
    out = []
    for name, drop in drops.items():
        B = [x[~drop] for x in A]
        sh = dc.scene_shift(*B)
        for shift, miss in (("none", "keep"), ("none", "fix"), ("scene_median", "keep"), ("scene_median", "fix")):
            if name.startswith("top") and (shift, miss) != ("none", "keep"):
                continue
            S = dc.build(*B, shift=None if shift == "none" else sh, missed=miss)
            r = sc.summarize(sc.run_splits(S, "crc", dc.K, dc.ALPHA, 0.10, 0.0, dc.SPLITS, dc.SEED, dc.DMAX, [20.0, 10.0]))
            out.append({"rig": rig, "row": "road", "left_out": name, "frames_out": int((drop & T["obs"]).sum()),
                        "missed_out": int((drop & T["obs"] & ~np.isfinite(T["log_road"])).sum()),
                        "scene_shift": shift, "missed": miss, "pool": len(S), "cons": r["conservativeness_median_mean"],
                        "risk": r["risk_mean"], "fa20": r["false_alarm_20_mean"],
                        "pool_lambda_cons": dc.bound_stats(S, dc.pool_lambda(S, dc.ALPHA))["cons"]})
        if name in ("none", "suspect_scenes", "sparse_near"):
            fr = [x for x, d in zip(T["rows"], drop) if not d]
            for row in ("raw_patch", "gbdt", "main"):
                S = ar.scenes_for(fr, row, "eds", dc.DMAX)[0]
                r = sc.summarize(sc.run_splits(S, "crc", dc.K, dc.ALPHA, 0.10, 0.0, dc.SPLITS, dc.SEED, dc.DMAX, [20.0, 10.0]))
                out.append({"rig": rig, "row": row, "left_out": name, "scene_shift": "none", "missed": "keep", "pool": len(S),
                            "cons": r["conservativeness_median_mean"], "risk": r["risk_mean"], "fa20": r["false_alarm_20_mean"]})
    return out


def seconds(stamps):
    """ISO time strings -> float seconds since the first one (KITTI has nanoseconds, cut to microseconds)."""
    v = [datetime.fromisoformat(x.strip().rstrip("Z")[:26]) for x in stamps]
    return np.array([(a - v[0]).total_seconds() for a in v])


def frame_times(rig, rows, hashes=None):
    """Recording time in seconds (scene-relative) of every row; evaluation-side metadata only."""
    from metric_grounding.utils.config import load_yaml
    from metric_grounding.utils.hashing import sha256_file
    if rig == "av2":                                               # the frame name is the camera time in ns
        ns = [int(r["frame"]) for r in rows]
        first = {}
        for r, t in zip(rows, ns):
            first[r["group"]] = min(t, first.get(r["group"], t))
        return np.array([(t - first[r["group"]]) / 1e9 for r, t in zip(rows, ns)])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    table = {}
    for g in dict.fromkeys(r["group"] for r in rows):
        if rig == "kitti":
            f = Path(paths["kitti_raw_root"]) / g[:10] / g / "image_02" / "timestamps.txt"
            table[g] = seconds(f.read_text().split("\n")[:-1])
        else:
            from metric_grounding.data.ddad import scene_frames, scene_json_path
            d = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val" / g
            f, fs = scene_json_path(d), scene_frames(d)
            if [x.sample_idx for x in fs] != list(range(len(fs))):
                raise ValueError(f"{g}: sample indices are not 0..n-1")
            table[g] = seconds([x.timestamp for x in fs])
        if hashes is not None:
            hashes[str(f)] = sha256_file(f)
    return np.array([table[r["group"]][int(r["frame"])] for r in rows])


def persistence_time(bad, good, y, scene, t, windows=(1, 2, 3), tol=0.05):
    """As ``persistence``, with windows in seconds: a frame counts when it is at most w + tol seconds away."""
    c = {f"{k}_{w}s": 0 for k in ("prev", "next", "next_closer") for w in windows}
    slow = 0
    for s in np.unique(scene):
        i = np.flatnonzero(scene == s)
        b, g, ys, ts = bad[i], good[i], y[i], t[i]
        if (np.diff(ts) <= 0).any():
            raise ValueError(f"{s}: time does not increase")
        if len(ts) > 1 and np.median(np.diff(ts)) > 0.5:
            slow += int(b.sum())
        for k in np.flatnonzero(b):
            dt = ts - ts[k]
            for w in windows:
                q = g & (dt > 0) & (dt <= w + tol)
                c[f"prev_{w}s"] += bool((g & (dt < 0) & (dt >= -w - tol)).any())
                c[f"next_{w}s"] += bool(q.any())
                c[f"next_closer_{w}s"] += bool((ys[q] < ys[k]).any())
    return {k: v / max(1, int(bad.sum())) for k, v in c.items()} | {"n_in_1hz_scenes": slow}


def persistence(bad, good, y, scene, windows=(10, 20, 30)):
    """Run lengths of bad frames, and the share with a good frame in the previous / next w frames of the scene
    (closer: that next good frame also has a smaller true distance y)."""
    runs, n = [], int(bad.sum())
    c = {f"{k}_{w}": 0 for k in ("prev", "next", "next_closer") for w in windows}
    for s in np.unique(scene):
        i = np.flatnonzero(scene == s)
        b, g, ys = bad[i], good[i], y[i]
        e = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0]))
        runs += (e[1::2] - e[::2]).tolist()
        for t in np.flatnonzero(b):
            for w in windows:
                q = np.flatnonzero(g[t + 1:t + 1 + w]) + t + 1
                c[f"prev_{w}"] += bool(g[max(0, t - w):t].any())
                c[f"next_{w}"] += q.size > 0
                c[f"next_closer_{w}"] += bool((ys[q] < ys[t]).any())
    r = np.array(runs)
    return {"n": n, "runs": len(runs), "share_in_runs_ge5": float(r[r >= 5].sum() / max(1, n)),
            "share_in_runs_ge10": float(r[r >= 10].sum() / max(1, n))} | {k: v / max(1, n) for k, v in c.items()}


def persist(job):
    rig, lam = job
    T = dc.load(rig)
    det = np.isfinite(T["log_road"])
    res = np.where(det, np.minimum(dc.LD, np.where(det, T["log_road"], 0.0)), dc.LD) - T["y"]
    clean = np.array([not is_suspect(rig, s) for s in T["scene"]])
    good = T["obs"] & det & (res <= lam)
    hashes = {}
    t = frame_times(rig, T["rows"], hashes)
    return [{"rig": rig, "kind": k, "obstacle_frames": int(T["obs"].sum())} | persistence(b & clean, good, T["y"], T["scene"])
            | persistence_time(b & clean, good, T["y"], T["scene"], t)
            for k, b in (("missed", T["obs"] & ~det), ("violating", T["obs"] & (res > lam)))], hashes


def attribute(rows):
    """rows: numeric local rows. Returns (exclusive table, non-exclusive table)."""
    ex, ne = [], []
    for rig in dc.RUNS:
        for det in (1, 0):
            v = [r for r in rows if r["rig"] == rig and r["violating"] == 1 and r["detected"] == det]
            c = [cause(r, is_suspect(rig, r["group"])) for r in v]
            for k in CAUSES:
                ex.append({"rig": rig, "detected": det, "cause": k, "n": c.count(k), "share": c.count(k) / max(1, len(v)),
                           "scenes": len({r["group"] for r, q in zip(v, c) if q == k})})
            w = [r for r in v if not is_suspect(rig, r["group"])]
            fx = [fixes(r) for r in w]
            rec = {"rig": rig, "detected": det, "n": len(w)} | {k: float(np.mean([f[k] for f in fx])) for k in CAUSES[1:-1]}
            d = np.array([r["d_star_10"] for r in w])
            rec |= {f"d_{a}_{b}": int(((d >= a) & (d < b)).sum()) for a, b in ((3, 10), (10, 20), (20, 41))}
            ne.append(rec)
    return ex, ne


def main() -> int:
    from metric_grounding.utils.config import dump_yaml
    from metric_grounding.utils.hashing import sha256_file
    from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest

    ap = argparse.ArgumentParser()
    ap.add_argument("--local", required=True)
    loc = Path(ap.parse_args().local).resolve()
    if not (loc / "manifest.json").is_file():
        raise SystemExit("local diagnostic run is not finished (no manifest.json)")
    raw = read_csv(loc / "per_frame.csv")
    rows = [{k: (v if k in ("rig", "group") else ar.fnum(v)) for k, v in r.items() if k in
             ("rig", "group", "violating", "detected", "d_star_10", "d_star_08", "lambda", "d_road", "d_rescaled",
              "d_oplane", "d_oscale", "d_oboth", "r_obj")} for r in raw]
    rd = make_run_dir(REPO / "outputs", "alpha0_attribution_diag")
    cfg = {"stage": "alpha0 post-hoc attribution (exploratory)", "local": loc.name, "script_sha256": sha256_file(__file__),
           "ceiling_script_sha256": sha256_file(dc.__file__), "suspect": {k: list(v) for k, v in SUSPECT.items()},
           "near_m": NEAR_M, "sparse_n": SPARSE_N, "runs": {k: list(v) for k, v in dc.RUNS.items()}}
    dump_yaml(cfg, rd / "config.yaml")
    man = build_manifest(run_name="alpha0_attribution_diag", argv=sys.argv, config=cfg, repo_root=REPO, seed=dc.SEED)
    o = REPO / "outputs"
    inp = {f"{loc.name}/{x}": sha256_file(loc / x) for x in ("manifest.json", "per_frame.csv")}
    inp |= {f"{d}/{x}": sha256_file(o / d / x) for v in dc.RUNS.values() for d, x in
            ((v[0], "predictions_target.csv"), (v[1], "features_per_frame.csv"), (v[2], "labels_per_frame.csv"))}
    ex, ne = attribute(rows)
    with ProcessPoolExecutor(3) as pool:
        pe = list(pool.map(persist, [(k, next(r["lambda"] for r in rows if r["rig"] == k)) for k in dc.RUNS]))
        se = [r for a in pool.map(sens, dc.RUNS) for r in a]
        for a in pe:
            inp |= a[1]                                            # timestamp files
        pe = [r for a in pe for r in a[0]]
    (rd / "input_sha256.json").write_text(json.dumps(inp, indent=0), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in se for k in r))
    write_csv(rd / "attribution.csv", ex)
    write_csv(rd / "nonexclusive.csv", ne)
    write_csv(rd / "persistence.csv", pe)
    write_csv(rd / "sensitivity.csv", [{k: r.get(k, "") for k in keys} for r in se])
    write_manifest(rd, finalize_manifest(man, "completed"))
    print(rd)
    for t in (ex, ne, pe, se):
        for r in t:
            print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
