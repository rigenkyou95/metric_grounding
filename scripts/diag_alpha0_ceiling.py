"""Post-hoc oracle ceiling of alpha'-0 baseline (ii) road (exploratory; D-A35.5; CPU, stored tables only).

Oracles, applied alone and in every combination, each with a full CRC re-calibration (200 pre-registered splits):
- S  scene scale: subtract the scene's true median residual log(d_hat_road / d*) over its detected obstacle frames
     from every detected frame, before the 40 m clip;
- M  missed frames: fix (a = log d*) or excl (dropped from the scene, including the denominator);
Calibration cost, reported separately:
- pool: one lambda with mean scene loss of the WHOLE pool = alpha (no finite-sample correction, no split);
- scene: each scene gets its own smallest lambda with L_s <= alpha (limit of perfect scene-level adaptation).
All oracle rows use the target rig's labels and are upper limits, never method results.

Usage (mg-ff3d): python scripts/diag_alpha0_ceiling.py
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0.common import read_csv, write_csv  # noqa: E402
from metric_grounding.eval import alpha0_rows as ar  # noqa: E402
from metric_grounding.eval import scene_cov as sc  # noqa: E402

RUNS = {
    "kitti": ("20261222-151737_alpha0_train_kitti", "20261221-195154_alpha0_features_kitti",
              "20261222-022453_alpha0_labels_kitti", "20261223-215256_alpha0_eval_kitti"),
    "ddad": ("20261222-235738_alpha0_train_ddad", "20261221-201226_alpha0_features_ddad",
             "20261222-031356_alpha0_labels_ddad", "20261223-215340_alpha0_eval_ddad"),
    "av2": ("20261223-132351_alpha0_train_av2", "20261221-203757_alpha0_features_av2",
            "20261222-032517_alpha0_labels_av2", "20261223-215417_alpha0_eval_av2")}
ALPHA, K, SPLITS, SEED, DMAX = 0.10, 20, 200, 20261208, 40.0
LD = math.log(DMAX)


def load(rig):
    """Per-frame arrays of one target rig in scene order."""
    tr, fe, la, _ = RUNS[rig]
    o = REPO / "outputs"
    fr = ar.frame_table(read_csv(o / fe / "features_per_frame.csv"), read_csv(o / la / "labels_per_frame.csv"),
                        read_csv(o / tr / "predictions_target.csv"))
    f = lambda k: np.array([ar.fnum(x[k]) for x in fr])  # noqa: E731
    d = f("lab_d_star_w10")
    obs = np.isfinite(d) & (d <= DMAX)
    dr = f("d_hat_road")
    return {"rows": fr, "scene": np.array([ar.scene_key(x) for x in fr]), "obs": obs, "d_star": d,
            "y": np.log(np.where(obs, d, DMAX)), "log_road": np.where(np.isfinite(dr), np.log(np.where(np.isfinite(dr), dr, 1.0)), np.nan)}


def scene_shift(log_road, y, obs, scene):
    """Per frame, the scene median of log_road - y over detected obstacle frames (0 when the scene has none)."""
    out = np.zeros(len(y))
    det = obs & np.isfinite(log_road)
    for s in np.unique(scene):
        m = scene == s
        if (m & det).any():
            out[m] = np.median((log_road - y)[m & det])
    return out


def build(log_road, y, obs, scene, shift=None, missed="keep"):
    """SceneRow list for d_safe = min(40, d) exp(-lambda); missed in {keep, fix, excl}."""
    lr = log_road if shift is None else log_road - shift
    a = np.where(np.isfinite(lr), np.minimum(LD, lr), LD)
    miss = obs & ~np.isfinite(log_road)
    keep = np.ones(len(y), bool)
    if missed == "fix":
        a = np.where(miss, y, a)
    elif missed == "excl":
        keep = ~miss
    elif missed != "keep":
        raise ValueError(missed)
    out = []
    for s in np.unique(scene):
        m = (scene == s) & keep
        if (m & obs).any():
            out.append(sc.SceneRow(str(s), obs[m], y[m], a[m], np.ones(m.sum()), a[m]))
    return out


def pool_lambda(scenes, alpha):
    """Smallest lambda >= 0 with mean scene loss <= alpha over all scenes (no finite-sample term)."""
    lams = np.unique(np.concatenate([np.zeros(1)] + [s.s[s.s > 0] for s in scenes]))
    tot = np.zeros(lams.size)
    for s in scenes:
        v = np.sort(s.s)
        tot += (v.size - np.searchsorted(v, lams, side="right")) / v.size
    return float(lams[int(np.argmax(tot / len(scenes) <= alpha + 1e-12))])


def bound_stats(scenes, lams):
    """Conservativeness and empty-road false alarms with one lambda per scene (scalar broadcast)."""
    lams = np.broadcast_to(np.asarray(lams, float), (len(scenes),))
    c = np.concatenate([(s.y - np.minimum(LD, s.a - l))[s.obstacle] for s, l in zip(scenes, lams)])
    e = np.concatenate([np.minimum(LD, s.a - l)[~s.obstacle] for s, l in zip(scenes, lams)])
    return {"cons": float(np.median(c)), "false_alarm_20": float(np.mean(np.exp(e) < 20)),
            "empty_median": float(np.exp(np.median(e)))}


def run(rig):
    T = load(rig)
    args = (T["log_road"], T["y"], T["obs"], T["scene"])
    sh = scene_shift(*args)
    rows = []
    for s_name, shift in (("none", None), ("scene_median", sh)):
        for miss in ("keep", "fix", "excl"):
            S = build(*args, shift=shift, missed=miss)
            r = sc.summarize(sc.run_splits(S, "crc", K, ALPHA, 0.10, 0.0, SPLITS, SEED, DMAX, [20.0, 10.0]))
            pl = pool_lambda(S, ALPHA)
            ls = [sc.scene_lambda(x, ALPHA, float("inf")) for x in S]
            rec = {"rig": rig, "scene_shift": s_name, "missed": miss, "pool": len(S),
                   "crc_lambda": r["lambda_hat_mean"], "crc_risk": r["risk_mean"],
                   "crc_cons": r["conservativeness_median_mean"], "crc_fa20": r["false_alarm_20_mean"],
                   "crc_empty_median": r["empty_median_d_safe_mean"], "pool_lambda": pl}
            rec |= {f"pool_{k}": v for k, v in bound_stats(S, pl).items()}
            rec |= {f"scene_{k}": v for k, v in bound_stats(S, ls).items()}
            rows.append(rec)
    det = T["obs"] & np.isfinite(T["log_road"])
    per = []
    for s in np.unique(T["scene"]):
        m = (T["scene"] == s) & T["obs"]
        if not m.any():
            continue
        a = np.where(np.isfinite(T["log_road"][m]), np.minimum(LD, T["log_road"][m]), LD)
        res = a - T["y"][m]
        lam = next(x["crc_lambda"] for x in rows if x["scene_shift"] == "none" and x["missed"] == "keep")
        per.append({"rig": rig, "scene": s, "n_obstacle": int(m.sum()), "n_missed": int((m & ~det).sum()),
                    "median_detected": float(sh[T["scene"] == s][0]), "s_p90": float(np.percentile(res, 90)),
                    "violation_rate": float(np.mean(res > lam)), "lambda": lam})
    return rows, per


def main() -> int:
    from metric_grounding.utils.config import dump_yaml
    from metric_grounding.utils.hashing import sha256_file
    from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest

    o = REPO / "outputs"
    rd = make_run_dir(o, "alpha0_ceiling_diag")
    cfg = {"stage": "alpha0 post-hoc oracle ceiling (exploratory)", "runs": {k: list(v) for k, v in RUNS.items()},
           "script_sha256": sha256_file(__file__), "alpha": ALPHA, "k": K, "splits": SPLITS}
    dump_yaml(cfg, rd / "config.yaml")
    man = build_manifest(run_name="alpha0_ceiling_diag", argv=sys.argv, config=cfg, repo_root=REPO, seed=SEED)
    inp = {f"{d}/{x}": sha256_file(o / d / x) for v in RUNS.values() for d, x in
           ((v[0], "predictions_target.csv"), (v[1], "features_per_frame.csv"), (v[2], "labels_per_frame.csv"))}
    inp |= {f"{d}/manifest.json": sha256_file(o / d / "manifest.json") for v in RUNS.values() for d in v[:3]}
    (rd / "input_sha256.json").write_text(json.dumps(inp, indent=0), encoding="utf-8")
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(run, RUNS))
    rows, per = [r for a, _ in res for r in a], [r for _, b in res for r in b]
    write_csv(rd / "oracle_combinations.csv", rows)
    write_csv(rd / "per_scene.csv", per)
    write_manifest(rd, finalize_manifest(man, "completed"))
    print(rd)
    for r in rows:
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
