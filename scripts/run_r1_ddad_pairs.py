"""R1 step B: pairwise grid disagreement of all variants and S6' on the DDAD development frames (method side).

Plan ``docs/r1/r1_ddad_plan.md`` step B, config ``configs/experiments/r1_ddad_explore.yaml``. No GT:
every worker runs inside ``GroundTruthGuard`` with the E3-DDAD lists (``data/ddad_guard.py``), and the
evaluation package is never imported.

Per frame: the seven depth maps are sampled on the frozen S3 grid exactly as
``scripts/run_e3_ddad_signals.py`` does (float16 -> float32 -> ``verify.signals.sample_grid``); for every
ordered pair (a, b) the statistics of ``verify/pairwise.py`` (signed, abs, struct, n). S6' per
variant without camera input that predicts a focal length: median |log(f_v / f_u)| over the other
focal-predicting variants without camera input (no calibrated focal used).

Integrity gate T0: the frozen E3 S3 (median over the other architectures' camera-input variants of the
pair ``abs``) rebuilt from these pairs must equal the s3 column of the E3 signals run on every row.

Usage (mg-repro):
    python scripts/run_r1_ddad_pairs.py --workers 6

Output: outputs/<YYYYMMDD-HHMMSS>_r1_ddad_pairs_<dev|test>/ manifest.json, config.yaml, run.log,
    input_sha256.json, pairs_per_frame.csv, t0_check.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.ddad_guard import ddad_guard_lists  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.utils.r1_inputs import gate_test, role_inputs, run_suffix  # noqa: E402
from metric_grounding.verify.pairwise import STATS, all_pair_stats, committee_score, focal_disagreement  # noqa: E402
from metric_grounding.verify.signals import sample_grid  # noqa: E402

CONFIG = REPO / "configs" / "experiments" / "r1_ddad_explore.yaml"
S3_REP = {"unidepth": "unidepth_v2_vitl_K", "depth_pro": "depth_pro_K", "moge": "moge2_vitl_K",
          "dav2": "dav2_metric_vkitti_vits_none"}       # frozen E3 committee (run_e3_ddad_signals.py)
_GUARD = None


def pair_col(a: str, b: str, stat: str) -> str:
    return f"p__{a}__{b}__{stat}"


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def work(job):
    scene, frames, runs = job
    rows, hashes = [], {}
    for r in frames:
        sid = f"{int(r['sample_idx']):04d}"
        grids = {}
        for v, rd in runs.items():
            dp = Path(rd) / scene / f"{sid}.npz"
            hashes[str(dp)] = sha256_file(dp)
            with np.load(dp) as z:
                grids[v] = sample_grid(z["depth"].astype(np.float32))
        pairs = all_pair_stats(grids)
        row = {"scene": scene, "sample_idx": r["sample_idx"], "time_rank": r["time_rank"]}
        for (a, b), st in pairs.items():
            for s in (*STATS, "n"):
                row[pair_col(a, b, s)] = st[s]
        rows.append(row)
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return scene, rows, hashes, blocked, ev


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rebuild_frozen_s3(row: dict, variant: str, arch: dict) -> float:
    pairs = {(variant, m): {"abs": row[pair_col(variant, m, "abs")]} for m in S3_REP.values() if m != variant}
    members = [S3_REP[x] for x in S3_REP if x != arch[variant]]
    return committee_score(pairs, variant, members)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--role", default="development", choices=["development", "test"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    cfg_all = load_yaml(CONFIG)
    if a.role == "test":
        gate_test(REPO, cfg_all, CONFIG)     # plan step E: v2 list committed, config hash declared, clean tree
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    inp, arch = role_inputs(cfg_all, a.role), cfg_all["architectures"]
    fdir = (REPO / inp["frames_run"]).resolve()
    sdir = (REPO / inp["signals_run"]).resolve()
    fman = json.loads((fdir / "manifest.json").read_text(encoding="utf-8"))
    fsha = fman["extra"]["frames_csv_sha256"]
    if fman["status"] != "completed" or fsha != sha256_file(fdir / "frames.csv"):
        raise SystemExit("frame list run incomplete or changed")
    sman = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    if sman["status"] != "completed" or sman["extra"]["signals_csv_sha256"] != sha256_file(sdir / "signals_per_frame.csv"):
        raise SystemExit("E3 signals run incomplete or changed")
    runs, inf_rows = {}, {}
    for v, rd in inp["inference_runs"].items():
        rd = (REPO / rd).resolve()
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        c = load_yaml(rd / "config.yaml")
        if m["status"] != "completed" or c["frames_csv_sha256"] != fsha or c["role"] != a.role:
            raise SystemExit(f"{rd}: not a completed {a.role} run of this frame list")
        if f"{c['model']}_{c['camera']}" != v or m["extra"]["per_frame_csv_sha256"] != sha256_file(rd / "per_frame.csv"):
            raise SystemExit(f"{rd}: variant mismatch or per_frame.csv changed")
        runs[v] = str(rd)
        inf_rows[v] = {(r["scene"], r["sample_idx"]): r for r in read_csv(rd / "per_frame.csv")}
    if load_yaml(sdir / "config.yaml")["inference_runs"] != runs:
        raise SystemExit("config inference runs differ from the E3 signals run's inputs")
    frames = [r for r in read_csv(fdir / "frames.csv") if r["role"] == a.role]
    by_scene = {}
    for r in frames:
        by_scene.setdefault(r["scene"], []).append(r)
    focal_vars = [v for v in runs if v.endswith("_none")
                  and all(ir.get("pred_fx") not in ("", None) for ir in inf_rows[v].values())]

    name = a.name or f"r1_ddad_pairs_{run_suffix(a.role)}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("r1_pairs")
    cfg = {"stage": "r1_ddad_pairs", "config_file": str(CONFIG.relative_to(REPO)), "config_sha256": sha256_file(CONFIG),
           "frames_run": str(fdir), "frames_csv_sha256": fsha, "signals_run": str(sdir), "inference_runs": runs,
           "grid": "verify.signals.sample_grid (Garg fractions, stride 8, offset 4, clip [1, 80])",
           "pair_stats": "verify.pairwise.pair_stats: signed, abs, struct, n", "s6p_variants": focal_vars,
           "frozen_s3_committee": S3_REP, "role": a.role}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(Path(d) / "manifest.json"): sha256_file(Path(d) / "manifest.json") for d in [fdir, sdir, *runs.values()]}
    inputs[str(sdir / "signals_per_frame.csv")] = sman["extra"]["signals_csv_sha256"]
    dirs, files = ddad_guard_lists(paths, REPO / paths["outputs_root"])
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO,
                              frame_list=[f"{r['scene']}/{r['sample_idx']}" for r in frames])
    status, rows, blocked, ev_any, t0 = "failed", [], [], False, None
    try:
        jobs = [(sc, fr, runs) for sc, fr in by_scene.items()]
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for i, (sc, rws, hs, bl, ev) in enumerate(ex.map(work, jobs)):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%d / %d scenes (%s)", i + 1, len(jobs), sc)
        for r in rows:
            focals = {v: float(inf_rows[v][(r["scene"], r["sample_idx"])]["pred_fx"]) for v in focal_vars}
            for v in focal_vars:
                r[f"s6p__{v}"] = focal_disagreement(focals, v, focal_vars)
        rows.sort(key=lambda r: (r["scene"], int(r["time_rank"])))
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / "pairs_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        # T0: frozen S3 rebuilt from the pairs vs the E3 signals run (exact equality expected)
        by_key = {(r["scene"], r["sample_idx"]): r for r in rows}
        worst, bad, n = 0.0, 0, 0
        for s in read_csv(sdir / "signals_per_frame.csv"):
            x = rebuild_frozen_s3(by_key[(s["scene"], s["sample_idx"])], s["variant"], arch)
            ref = float(s["s3"]) if s["s3"] not in ("", None) else float("nan")
            d = 0.0 if (math.isnan(x) and math.isnan(ref)) else abs(x - ref)
            worst = max(worst, d if math.isfinite(d) else math.inf)
            bad += int(not d == 0.0)
            n += 1
        t0 = {"rows_compared": n, "violations": bad, "max_abs_diff": worst, "rule": "exact equality", "pass": bad == 0}
        (run_dir / "t0_check.json").write_text(json.dumps(t0, indent=1), encoding="utf-8")
        log.info("T0 (frozen S3): pass=%s violations=%d max_abs_diff=%g", t0["pass"], bad, worst)
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        if not t0["pass"]:
            raise RuntimeError("T0 integrity gate failed: rebuilt S3 differs from the E3 signals run")
        status = "completed"
    finally:
        manifest["extra"] = {"rows": len(rows), "t0": t0,
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             **({"pairs_csv_sha256": sha256_file(run_dir / "pairs_per_frame.csv")}
                                if (run_dir / "pairs_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
