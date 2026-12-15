"""R2 H3b: fit the D-uncal combination of UniDepthV2 RGB once on the DDAD development frames (evaluation side).

Plan ``docs/r2/r2_kitti_plan.md`` Section 4 (H3b primary row), config ``configs/experiments/r2_kitti_v1.yaml``
key ``ddad_combo``. Inputs are the official R1 development runs (decomposition, pairs) and the E3 inputs
they used (signals run, frozen E3 constants); the features are built exactly as
``scripts/run_r1_ddad_analysis.py`` builds them for the ``uncal`` condition:
s3u = median over the uncalibrated committee (other architectures) of the pair ``abs``; s6p from the pairs
run; sigma and flip statistics from the E3 signals run; B2 multiplied by the frozen E3 ``b2_sign``.
Label q80 = raw AbsRel (r80) above the frozen E3 ``tau_q80``.

Checks: the leave-one-scene-out AUROC of the same features must equal the R1 official ``monitor.csv`` value of
(uncal, unidepth_v2_vitl_none, q80, combo) to 1e-12 (the features are the R1 features).
Output: one logistic model fitted on all 6,350 development frames (l2 = 1): feature order, standardisation
mean / std, coefficients, b2_sign; and the same without the B2 features (descriptive row).

Usage (mg-repro):
    python scripts/export_r2_ddad_combo.py

Output: outputs/<YYYYMMDD-HHMMSS>_r2_ddad_combo/ manifest.json, config.yaml, input_sha256.json, ddad_combo.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.eval.r1_analysis import committee_score  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, fit_logistic, lodo_probabilities  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/r2_kitti_v1.yaml"
TARGET = "unidepth_v2_vitl_none"
B2 = ("b2_lum_mean", "b2_lap_var", "b2_sat_frac")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def checked(d: Path, csv_name: str, key: str) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed" or m["git"]["dirty"] or m["extra"][key] != sha256_file(d / csv_name):
        raise SystemExit(f"{d}: incomplete, dirty or changed")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="r2_ddad_combo")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    dc = C["ddad_combo"]
    R1 = load_yaml(REPO / dc["r1_config"])
    ddir, pdir = (REPO / dc["r1_decomp_run"]).resolve(), (REPO / dc["r1_pairs_run"]).resolve()
    sdir = (REPO / R1["inputs"]["signals_run"]).resolve()
    adir = (REPO / "outputs" / "20261215-025647_r1_ddad_analysis_dev").resolve()   # official R1 dev analysis
    dman = checked(ddir, "decomp_per_frame.csv", "decomp_csv_sha256")
    pman = checked(pdir, "pairs_per_frame.csv", "pairs_csv_sha256")
    sman = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    if sman["status"] != "completed" or sman["extra"]["signals_csv_sha256"] != sha256_file(sdir / "signals_per_frame.csv"):
        raise SystemExit("E3 signals run incomplete or changed")
    if Path(pman["config"]["signals_run"]).resolve() != sdir or dman["config"]["role"] != "development":
        raise SystemExit("R1 runs do not match the R1 config inputs")
    const_path = REPO / R1["inputs"]["e3_constants"]
    const = json.loads(const_path.read_text(encoding="utf-8"))["variants"][TARGET]
    arch = R1["architectures"]
    uncal = R1["conditions"]["uncal"]["rows"]
    if list(dc["features"]) != list(R1["conditions"]["uncal"]["signals"]):
        raise SystemExit("ddad_combo features differ from the R1 uncal signal list")

    prows = read_csv(pdir / "pairs_per_frame.csv")
    keys = [(r["scene"], r["sample_idx"]) for r in prows]
    scenes = np.array([k[0] for k in keys])
    dmap = {(r["scene"], r["sample_idx"]): r for r in read_csv(ddir / "decomp_per_frame.csv")
            if r["range"] == "r80" and r["variant"] == TARGET}
    smap = {(r["scene"], r["sample_idx"]): r for r in read_csv(sdir / "signals_per_frame.csv") if r["variant"] == TARGET}
    P = {c: np.array([fnum(r[c]) for r in prows]) for c in prows[0] if c.startswith(("p__", "s6p__"))}
    members = [u for u in uncal if arch[u] != arch[TARGET]]
    F = {"s3u": committee_score(lambda t, m, s: P[f"p__{t}__{m}__{s}"], TARGET, members, "abs"),
         "s6p": P[f"s6p__{TARGET}"]}
    for k in ("s2_full_mean", "s2_full_p90", "b1_flip_median", "b1_flip_p90"):
        F[k] = np.array([fnum(smap[x][k]) for x in keys])
    for k in B2:
        F[k] = const["b2_sign"][k] * np.array([fnum(smap[x][k]) for x in keys])
    feats = list(dc["features"])
    X = np.column_stack([F[k] for k in feats])
    if not np.all(np.isfinite(X)):
        raise SystemExit("non-finite DDAD development feature")
    y = np.array([fnum(dmap[x]["abs_rel_raw"]) for x in keys]) > float(const["tau_q80"])
    loso = auroc(lodo_probabilities(X, y, scenes, float(C["stats"]["l2"])), y)
    ref = [r for r in read_csv(adir / "monitor.csv") if (r["condition"], r["variant"], r["label"], r["signal"],
                                                           r["subset"]) == ("uncal", TARGET, "q80", "combo", "all")]
    ref_auc = float(ref[0]["auroc"])
    check = {"loso_auroc": loso, "r1_monitor_auroc": ref_auc, "abs_diff": abs(loso - ref_auc),
             "pass": abs(loso - ref_auc) <= 1e-12}
    if not check["pass"]:
        raise SystemExit(f"features do not reproduce the R1 combo: {check}")

    out = {"target": TARGET, "label": "q80", "tau_q80_ddad": float(const["tau_q80"]), "frames": int(y.size),
           "positives": int(y.sum()), "b2_sign": const["b2_sign"], "l2": float(C["stats"]["l2"]),
           "r1_reproduction": check, "models": {}}
    for name, cols in (("primary", feats), ("without_b2", [k for k in feats if k not in B2])):
        Xc = np.column_stack([F[k] for k in cols])
        m = fit_logistic(Xc, y, float(C["stats"]["l2"]))
        p = 1.0 / (1.0 + np.exp(-(m["beta"][0] + ((Xc - m["mean"]) / m["std"]) @ m["beta"][1:])))
        out["models"][name] = {"features": cols, "mean": m["mean"].tolist(), "std": m["std"].tolist(),
                               "beta": m["beta"].tolist(), "in_sample_auroc": auroc(p, y),
                               "loso_auroc": auroc(lodo_probabilities(Xc, y, scenes, float(C["stats"]["l2"])), y)}
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    cfg = {"stage": "r2_ddad_combo", "config_file": CONFIG, "ddad_combo": dc, "r1_signals_run": str(sdir),
           "r1_analysis_run": str(adir), "e3_constants": str(const_path)}
    dump_yaml(cfg, run_dir / "config.yaml")
    (run_dir / "ddad_combo.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    inputs = {str(p): sha256_file(p) for p in (ddir / "manifest.json", ddir / "decomp_per_frame.csv", pdir / "manifest.json",
                                               pdir / "pairs_per_frame.csv", sdir / "manifest.json",
                                               sdir / "signals_per_frame.csv", const_path, adir / "monitor.csv",
                                               REPO / dc["r1_config"])}
    (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO)
    manifest["extra"] = {"ddad_combo_sha256": sha256_file(run_dir / "ddad_combo.json"), "r1_reproduction": check}
    write_manifest(run_dir, finalize_manifest(manifest, "completed"))
    print(run_dir, json.dumps(check))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
