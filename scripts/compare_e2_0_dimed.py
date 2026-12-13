"""E2-0a: compare a ``run_e2_0_dimed.py`` run with arXiv 2611.20518 Table F.2 and with the
authors' released per-image results (pass criteria fixed in ``configs/experiments/e2_0_dimed_repro.yaml``).

Usage:
    python scripts/compare_e2_0_dimed.py --run outputs/<run> [--name e2_0_dimed_compare]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, input_sha256.json,
    summary.json (per evaluation: ours, released, Table F.2, diffs, pass flags), summary.md,
    per_image.csv (evaluation, filename, s*_ours, s*_ref, dlns, ddelta1, drel, n_pix_ours, n_pix_ref)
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

from metric_grounding.eval.dimed_compare import check, load_run, pair_records, read_jsonl, summarize  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", default="e2_0_dimed_compare")
    a = ap.parse_args()
    in_dir = Path(a.run).resolve()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    in_manifest = json.loads((in_dir / "manifest.json").read_text(encoding="utf-8"))
    if in_manifest["status"] != "completed":
        raise SystemExit(f"input run status {in_manifest['status']}")
    cfg = in_manifest["config"]               # the config the run used
    ds = cfg["sources"].get("dataset", "KITTI")   # MoGe benchmark name (E2-0: KITTI; E3D-0: DDAD)
    ref_root = Path(paths["e2_0"]["dimed_results"])
    all_runs = in_manifest["extra"]["evaluations_run"]
    runs = [r for r in all_runs if r in cfg["reference_table_f2"]]          # pass criteria apply
    descriptive = [r for r in all_runs if r not in cfg["reference_table_f2"]]

    # provenance: the consumed files must match the hashes the input run recorded
    consumed = {}
    for r in all_runs:
        rel = f"{r}/samples/{ds}.jsonl"
        h = sha256_file(in_dir / rel)
        if in_manifest["outputs_sha256"].get(rel) != h:
            raise SystemExit(f"hash mismatch for {rel}")
        consumed[f"input_run/{rel}"] = h
        ref_run = r if r in runs else next((x.get("fp32_reference") for x in cfg["evaluations"] if x["run"] == r), None)
        if ref_run:
            consumed[f"dimed_results/{ref_run}/{ds}.jsonl"] = sha256_file(ref_root / ref_run / f"{ds}.jsonl")

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    log = logging.getLogger("e2_0_cmp")
    dump_yaml(cfg, run_dir / "config.yaml")
    (run_dir / "input_sha256.json").write_text(json.dumps(consumed, indent=1), encoding="utf-8")
    manifest = build_manifest(
        run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO,
        extra={"input_run": str(in_dir), "input_manifest_sha256": sha256_file(in_dir / "manifest.json")})

    tol = cfg["tolerance"]
    summary, rows = {}, []
    for r in runs:
        ours, ref = load_run(in_dir, r, ds), read_jsonl(ref_root / r / f"{ds}.jsonl")
        out = check(ours, ref, cfg["reference_table_f2"][r], tol["table_abs_diff_max"], tol["per_image_dlns_p99_max"])
        summary[r] = out
        for o, f in pair_records(ours, ref):
            rows.append([r, o["filename"], o["metric_scale"], f["metric_scale"],
                         math.log(o["metric_scale"]) - math.log(f["metric_scale"]),
                         o["depth_metric"]["delta1"] - f["depth_metric"]["delta1"],
                         o["depth_metric"]["rel"] - f["depth_metric"]["rel"], o["n_pix"], f["n_pix"]])
        log.info("%s: pass=%s table_diff=%s p99|dlns|=%.5f", r, out["pass"],
                 {k: round(v, 4) for k, v in out["diff_vs_table"].items()}, out["per_image"]["abs_dlns_p99"])
    summary["all_pass"] = all(summary[r]["pass"] for r in runs) if runs else None   # None: no pass-criterion row
    fp32_ref = {x["run"]: x.get("fp32_reference") for x in cfg["evaluations"]}
    summary["descriptive"] = {}
    for r in descriptive:
        ours = load_run(in_dir, r, ds)
        summary["descriptive"][r] = summarize(ours)
        ref_run = fp32_ref.get(r)
        if ref_run:   # precision sensitivity: same model, DIMED fp32 per-image results as reference
            out = check(ours, read_jsonl(ref_root / ref_run / f"{ds}.jsonl"), cfg["reference_table_f2"][ref_run],
                        tol["table_abs_diff_max"], tol["per_image_dlns_p99_max"])
            summary["descriptive"][r] = {**out["ours"], "vs_dimed_fp32": ref_run,
                                         "diff_vs_table": out["diff_vs_table"], "per_image": out["per_image"]}

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(run_dir / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["evaluation", "filename", "s_ours", "s_ref", "dlns", "ddelta1", "drel", "n_pix_ours", "n_pix_ref"])
        w.writerows(rows)
    lines = ["| evaluation | delta1 | rel | bias | disp. | abs err | p99 abs dln s* | max abs dln s* | n_pix identical | pass |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        s = summary[r]; o = s["ours"]; t = s["table_f2"]; p = s["per_image"]
        cell = lambda k: f"{o[k]:+.3f} ({t[k]:+.3f})" if k == "bias" else f"{o[k]:.3f} ({t[k]:.3f})"
        lines.append(f"| {r} | {cell('delta1')} | {cell('rel')} | {cell('bias')} | {cell('dispersion')} | "
                     f"{cell('abs_err')} | {p['abs_dlns_p99']:.5f} | {p['abs_dlns_max']:.5f} | "
                     f"{p['n_pix_identical']}/{s['n']} | {'PASS' if s['pass'] else 'FAIL'} |")
    for r, o in summary["descriptive"].items():
        p = o.get("per_image")
        tail = (f"{p['abs_dlns_p99']:.5f} | {p['abs_dlns_max']:.5f} | {p['n_pix_identical']}/{o['n']} | vs {o['vs_dimed_fp32']} |"
                if p else " | | | |")
        lines.append(f"| {r} (descriptive) | {o['delta1']:.3f} | {o['rel']:.3f} | {o['bias']:+.3f} | "
                     f"{o['dispersion']:.3f} | {o['abs_err']:.3f} | {tail}")
    (run_dir / "summary.md").write_text("ours (Table F.2)\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    write_manifest(run_dir, finalize_manifest(manifest))
    log.info("all done, all_pass=%s %s", summary["all_pass"], run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
