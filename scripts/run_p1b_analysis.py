"""P1b-lite analysis: alpha dispersion, the crop-route kill rule and the B1 split (evaluation side, CPU).

Plan ``docs/p1/p1bc_plan.md`` 2.3 and 2.4, config ``configs/experiments/p1b_lite.yaml``. Reads the two zoom inference
runs (DDAD, KITTI) and the labels of the development evaluation runs (DDAD: R1 decomposition, range r80; KITTI: R2 dev
evaluation): ``s_star``, ``abs_rel_oracle_s``, ``abs_rel_raw`` and the frozen ``tau_q80`` (q80 label =
abs_rel_raw > tau_q80). Per dataset and variant:
- alpha: frames, median, IQR, 5-95 % range, between-scene variance share, medians of m_s;
- Spearman rho(alpha, log s*), rho(alpha, |log s*|), rho(|alpha|, |log s*|) with scene-bootstrap 95 % CI;
- B1, B1_scale, B1_struct: q80 AUROC (scene-bootstrap CI, within-scene AUROC), Spearman with |log s*| and with
  abs_rel_oracle_s.
Kill (plan 2.3 item 3): on the RGB variant, |rho(alpha, |log s*|)| >= 0.3 on both subsets with the same sign, else
the crop route stops. All other rows are descriptive.

Usage (mg-repro):
    python scripts/run_p1b_analysis.py --ddad outputs/<ts>_p1b_zoom_ddad_dev --kitti outputs/<ts>_p1b_zoom_kitti_dev

Output: outputs/<YYYYMMDD-HHMMSS>_p1b_analysis/ manifest.json, config.yaml, run.log, input_sha256.json,
    alpha_stats.csv, b1_stats.csv, kill.json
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

from metric_grounding.eval.bootstrap import cluster_bootstrap  # noqa: E402
from metric_grounding.eval.scene_monitor import within_scene_auroc  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, spearman  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.zoom import between_scene_share  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "p1b_lite.yaml"


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def rho_ci(x: np.ndarray, y: np.ndarray, scenes: np.ndarray, resamples: int, seed: int) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, s = x[ok], y[ok], scenes[ok]
    c = cluster_bootstrap(list(s), lambda i: spearman(x[i], y[i]), resamples, seed)
    return {"n": int(ok.sum()), "rho": c["estimate"], "lo": c["lo"], "hi": c["hi"]}


def kill_rule(rho_ddad: float, rho_kitti: float, min_abs: float) -> dict:
    ok = [math.isfinite(r) and abs(r) >= min_abs for r in (rho_ddad, rho_kitti)]
    same = math.isfinite(rho_ddad) and math.isfinite(rho_kitti) and np.sign(rho_ddad) == np.sign(rho_kitti)
    survive = bool(all(ok) and same)
    return {"rho_ddad": rho_ddad, "rho_kitti": rho_kitti, "min_abs_rho": min_abs, "abs_ok_ddad": ok[0],
            "abs_ok_kitti": ok[1], "same_sign": bool(same), "crop_route": "survives" if survive else "killed"}


def checked_run(d: Path, dataset: str, subset_run: str | None) -> dict:
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    cfg = load_yaml(d / "config.yaml")
    if man["status"] != "completed" or cfg.get("dataset") != dataset or cfg.get("limit"):
        raise SystemExit(f"{d}: not a completed full {dataset} zoom run")
    if man["extra"]["per_frame_csv_sha256"] != sha256_file(d / "per_frame.csv"):
        raise SystemExit(f"{d}: per_frame.csv changed")
    if subset_run is not None and cfg["subset_run"] != subset_run:
        raise SystemExit("the two zoom runs use different subset runs")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ddad", required=True)
    ap.add_argument("--kitti", required=True)
    a = ap.parse_args()
    C = load_yaml(CONFIG)
    A = C["analysis"]
    variants = list(C["inference"]["variants"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    runs = {"ddad": Path(a.ddad).resolve(), "kitti": Path(a.kitti).resolve()}
    cd = checked_run(runs["ddad"], "ddad", None)
    checked_run(runs["kitti"], "kitti", cd["subset_run"])
    inputs = {}

    def h(p: Path) -> Path:
        inputs[str(p)] = sha256_file(p)
        return p

    run_dir = make_run_dir(REPO / paths["outputs_root"], "p1b_analysis")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("p1b_analysis")
    cfg = {"stage": "p1b_analysis", "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
           "zoom_runs": {k: str(v) for k, v in runs.items()}, "analysis": A}
    dump_yaml(cfg, run_dir / "config.yaml")
    manifest = build_manifest(run_name=run_dir.name, argv=sys.argv, config=cfg, repo_root=REPO, seed=A["seed"])
    status, arows, brows, rgb_rho = "failed", [], [], {}
    try:
        for ds in ("ddad", "kitti"):
            D = A[ds]
            K = json.loads(h(REPO / D["constants"]).read_text(encoding="utf-8"))
            h(runs[ds] / "manifest.json")
            Z = read_csv(h(runs[ds] / "per_frame.csv"))
            if ds == "ddad":
                lab = {(r["variant"], r["scene"], r["sample_idx"]): r
                       for r in read_csv(h(REPO / D["labels_run"] / "decomp_per_frame.csv")) if r["range"] == "r80"}
            else:
                lab = {(r["variant"], r["drive"], r["frame"]): r
                       for r in read_csv(h(REPO / D["labels_run"] / "decomp_per_frame.csv"))}
            for v in variants:
                zv = [r for r in Z if r["variant"] == v]
                missing = [r for r in zv if (v, r["scene"], r["frame"]) not in lab]
                if missing:
                    raise RuntimeError(f"{ds} {v}: {len(missing)} frames without labels")
                L = [lab[(v, r["scene"], r["frame"])] for r in zv]
                scenes = np.array([r["scene"] for r in zv])
                alpha = np.array([fnum(r["alpha"]) for r in zv])
                s_star = np.array([fnum(x["s_star"]) for x in L])
                logs = np.log(s_star)
                oracle = np.array([fnum(x["abs_rel_oracle_s"]) for x in L])
                y = np.array([fnum(x["abs_rel_raw"]) for x in L]) > float(K["variants"][v]["tau_q80"])
                fa = alpha[np.isfinite(alpha)]
                q = np.percentile(fa, [5, 25, 50, 75, 95])
                row = {"dataset": ds, "variant": v, "frames": len(zv), "alpha_frames": int(fa.size),
                       "alpha_median": q[2], "alpha_q25": q[1], "alpha_q75": q[3], "alpha_iqr": q[3] - q[1],
                       "alpha_q05": q[0], "alpha_q95": q[4],
                       "alpha_between_scene_share": between_scene_share(alpha, scenes)}
                for t in ("s15", "s20"):
                    row[f"{t}_m_median"] = float(np.nanmedian([fnum(r[f"{t}_m"]) for r in zv]))
                for nm, xv, yv in (("rho_alpha_logs", alpha, logs), ("rho_alpha_abslogs", alpha, np.abs(logs)),
                                   ("rho_absalpha_abslogs", np.abs(alpha), np.abs(logs))):
                    c = rho_ci(xv, yv, scenes, A["resamples"], A["seed"])
                    row.update({nm: c["rho"], f"{nm}_lo": c["lo"], f"{nm}_hi": c["hi"], f"{nm}_n": c["n"]})
                arows.append(row)
                if v == A["kill"]["variant"]:
                    rgb_rho[ds] = row["rho_alpha_abslogs"]
                log.info("%s %s: alpha median %.4f IQR %.4f rho(alpha,|log s*|) %.3f", ds, v, row["alpha_median"],
                         row["alpha_iqr"], row["rho_alpha_abslogs"])
                for s in A["b1_signals"]:
                    x = np.array([fnum(r[s]) for r in zv])
                    ok = np.isfinite(x)
                    c = cluster_bootstrap(list(scenes[ok]), lambda i: auroc(x[ok][i], y[ok][i]),
                                          A["resamples"], A["seed"])
                    b = {"dataset": ds, "variant": v, "signal": s, "n": int(ok.sum()), "pos": int(y[ok].sum()),
                         "auroc_q80": c["estimate"], "auroc_lo": c["lo"], "auroc_hi": c["hi"],
                         "within_scene_auroc": within_scene_auroc(x[ok], y[ok], scenes[ok])["auroc"]}
                    for nm, yv in (("rho_abslogs", np.abs(logs)), ("rho_oracle_absrel", oracle)):
                        cc = rho_ci(x, yv, scenes, A["resamples"], A["seed"])
                        b.update({nm: cc["rho"], f"{nm}_lo": cc["lo"], f"{nm}_hi": cc["hi"]})
                    brows.append(b)
        for name, rows in (("alpha_stats.csv", arows), ("b1_stats.csv", brows)):
            with open(run_dir / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        kill = kill_rule(rgb_rho["ddad"], rgb_rho["kitti"], float(A["kill"]["min_abs_rho"]))
        kill["variant"] = A["kill"]["variant"]
        (run_dir / "kill.json").write_text(json.dumps(kill, indent=1), encoding="utf-8")
        log.info("kill rule: %s", kill)
        status = "completed"
    except Exception:
        log.exception("P1b analysis failed")
        raise
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s %s", status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
