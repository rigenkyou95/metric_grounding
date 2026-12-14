"""E3-DDAD freeze: constants fixed on the development scenes for the test run (decision D-A22).

Evaluation side (reads development metrics). Inputs: the development eval run and signals run used by
the development analysis. Writes ``frozen_constants.json`` with, per variant:
- ``tau_q80``: 80th percentile (numpy linear) of development AbsRel (r80);
- ``b2_sign``: +1 or -1 per B2 statistic, the direction with development AUROC >= 0.5;
- ``combo_s1s3``: logistic regression on (S1, S3) fit on all development frames (l2 = 1, V0 fitter):
  standardisation mean / std and coefficients;
- ``crc``: CRC thresholds (alpha = 0.05, development scenes as units) for the primary score
  (``combo_s1s3`` probability) and for every baseline score (B1 median, B1 p90, signed B2);
- ``c3``: the development ratio r and the predicted side (r >= 1 -> S1 AUROC >= 0.70).

Usage (mg-repro):
    python scripts/freeze_e3_ddad_dev.py --eval <dev eval run> --signals <dev signals run>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from metric_grounding.eval.crc import acceptance, crc_threshold  # noqa: E402
from metric_grounding.eval.verifier_stats import auroc, fit_logistic, predict_logistic  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from run_e3_ddad_dev_analysis import c3_ratio  # noqa: E402

ALPHA, L2 = 0.05, 1.0
B1 = ["b1_flip_median", "b1_flip_p90"]
B2 = ["b2_lum_mean", "b2_lap_var", "b2_sat_frac"]
COMBO = ["s1", "s3"]


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def joined(metrics, signals, variant):
    """Development rows of one variant (r80, frame_valid) joined with their signals, scene-sorted."""
    sig = {(r["scene"], r["sample_idx"]): r for r in signals if r["variant"] == variant}
    rows = [r for r in metrics if r["range"] == "r80" and r["variant"] == variant and r["frame_valid"] == "1"]
    out = [(r, sig[(r["scene"], r["sample_idx"])]) for r in rows]
    out.sort(key=lambda t: (t[0]["scene"], int(t[0]["sample_idx"])))
    return out


def by_scene(scenes, values):
    idx = {}
    for i, s in enumerate(scenes):
        idx.setdefault(s, []).append(i)
    return [np.asarray(values)[i] for i in idx.values()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--name", default="e3_ddad_freeze_dev")
    a = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    ed, sd = Path(a.eval).resolve(), Path(a.signals).resolve()
    em, sm = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (ed, sd))
    if em["status"] != "completed" or em["extra"]["metrics_csv_sha256"] != sha256_file(ed / "metrics_per_frame.csv"):
        raise SystemExit("eval run incomplete or changed")
    if sm["status"] != "completed" or sm["extra"]["signals_csv_sha256"] != sha256_file(sd / "signals_per_frame.csv"):
        raise SystemExit("signals run incomplete or changed")
    if load_yaml(ed / "config.yaml")["role"] != "development":
        raise SystemExit("freeze reads development runs only")
    metrics, signals = read_csv(ed / "metrics_per_frame.csv"), read_csv(sd / "signals_per_frame.csv")
    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    out = {"alpha": ALPHA, "l2": L2, "dev_eval_run": str(ed), "dev_signals_run": str(sd),
           "dev_eval_csv_sha256": em["extra"]["metrics_csv_sha256"],
           "dev_signals_csv_sha256": sm["extra"]["signals_csv_sha256"], "variants": {}}
    for v in sorted({r["variant"] for r in metrics}):
        J = joined(metrics, signals, v)
        err = np.array([fnum(r["abs_rel"]) for r, _ in J])
        tau = float(np.percentile(err, 80))
        y = err > tau
        scenes = [r["scene"] for r, _ in J]
        S = {k: np.array([fnum(s[k]) for _, s in J]) for k in COMBO + B1 + B2}
        for k, x in S.items():
            if not np.all(np.isfinite(x)):
                raise SystemExit(f"{v}: non-finite {k} on development frames")
        sign = {k: (1 if auroc(S[k], y) >= 0.5 else -1) for k in B2}
        X = np.column_stack([S[k] for k in COMBO])
        model = fit_logistic(X, y, L2)
        scores = {"combo_s1s3": predict_logistic(model, X), **{k: S[k] for k in B1},
                  **{f"b2:{k}": sign[k] * S[k] for k in B2}}
        crc = {}
        for k, x in scores.items():
            sc, fl = by_scene(scenes, x), by_scene(scenes, y)
            t = crc_threshold(sc, fl, ALPHA)
            crc[k] = acceptance(t, sc, fl)
        c3 = c3_ratio(np.log([fnum(r["s_star"]) for r, _ in J]), np.log([fnum(s["f1_s"]) for _, s in J]))
        out["variants"][v] = {
            "frames": len(J), "scenes": len(set(scenes)), "tau_q80": tau, "b2_sign": sign,
            "combo_s1s3": {"features": COMBO, "mean": model["mean"].tolist(), "std": model["std"].tolist(),
                           "beta": model["beta"].tolist(), "dev_auroc_in_sample": auroc(scores["combo_s1s3"], y)},
            "crc": crc, "c3": {**c3, "predicted_s1_usable": bool(c3["r"] >= 1.0)}}
    (run_dir / "frozen_constants.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (run_dir / "input_sha256.json").write_text(json.dumps({
        str(ed / "manifest.json"): sha256_file(ed / "manifest.json"),
        str(sd / "manifest.json"): sha256_file(sd / "manifest.json")}, indent=1), encoding="utf-8")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config={"stage": "e3_ddad_freeze_dev", "alpha": ALPHA,
                              "l2": L2, "eval_run": str(ed), "signals_run": str(sd)}, repo_root=REPO)
    manifest["extra"] = {"frozen_constants_sha256": sha256_file(run_dir / "frozen_constants.json")}
    write_manifest(run_dir, finalize_manifest(manifest))
    print(run_dir, manifest["extra"]["frozen_constants_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
