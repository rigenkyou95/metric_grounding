"""R2: frame-level signals and pairwise disagreement of the 7 variants on KITTI (method side, CPU, no GT).

Plan ``docs/r2/r2_kitti_plan.md`` Section 2 (steps 2 and 5), config ``configs/experiments/r2_kitti_v1.yaml``.
Signal definitions are those of E3-DDAD / R1, unchanged:
- pairs: on the frozen S3 grid (``verify.signals.sample_grid``: Garg region, stride 8, offset 4, clip [1, 80])
  the statistics of ``verify.pairwise.pair_stats`` (signed, abs, struct, n) for every ordered pair;
- s3 = median over the frozen committee (other architectures' camera-input variants + DA-V2) of ``abs``;
- s6 = |log(f_pred / f_cal)| for the variants without camera input that predict a focal length;
  s6p (S6') = median |log(f_v / f_u)| over the other such variants (no calibrated focal);
- s1 = |log f1_s| (NaN where F1 is not valid), D-cal rows only;
- s2_full_mean / s2_full_p90 = UniDepthV2 sigma statistics of the inference (V0 / R2) run;
- b1_flip_median / b1_flip_p90 = flip-pass statistics of the R2 inference run;
- b2_* = image statistics (``run_e3_ddad_signals.image_stats``).
T0-e (development only): V0's S3 (median over the other three V0 models) rebuilt from the pairs must equal
the S3 column of the V0 signals run exactly.

Every worker runs inside ``GroundTruthGuard`` (``method_guard_paths``: every earlier run except the inputs
is unreadable). Test frames need ``--preregistration`` and ``--test-inputs`` (a YAML naming the test-role
flip, sigma and F1 runs, each of which must itself have been gated by the same pre-registration).

Usage (mg-repro):
    python scripts/run_r2_kitti_signals.py --frames dev --workers 6 [--dev-f1 dav2_metric_vkitti_vits_none=<run>]
    python scripts/run_r2_kitti_signals.py --frames test --test-inputs <yaml> --preregistration docs/r2/r2_kitti_preregistration.md

Output: outputs/<YYYYMMDD-HHMMSS>_r2_kitti_signals_<frames>/ manifest.json, config.yaml, run.log, input_sha256.json,
    signals_per_frame.csv (one row per frame and variant), pairs_per_frame.csv (one row per frame), t0_check.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.pairwise import STATS, all_pair_stats, committee_score, focal_disagreement  # noqa: E402
from metric_grounding.verify.signals import s1_road_inconsistency, sample_grid  # noqa: E402

_spec = importlib.util.spec_from_file_location("e3sig", REPO / "scripts" / "run_e3_ddad_signals.py")
_e3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e3)
image_stats = _e3.image_stats                  # identical B2 definition to E3-DDAD

CONFIG = "configs/experiments/r2_kitti_v1.yaml"
PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
V0_SIGNALS = "outputs/20261212-184623_clean_v0_signals_dev"
V0_MODELS = {"unidepth_v2_vitl/none": "unidepth_v2_vitl_none", "unidepth_v2_vitl/kitti": "unidepth_v2_vitl_K",
             "depth_pro/kitti": "depth_pro_K", "moge2_vitl/kitti": "moge2_vitl_K"}
CHUNK = 40
_GUARD = None


def pair_col(a: str, b: str, stat: str) -> str:
    return f"p__{a}__{b}__{stat}"


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def focal_from_row(row: dict) -> float:
    """Predicted fx in pixels from an R2 (``pred_fx``) or E1 / D-A16b (``extra`` JSON) per-frame row."""
    if row.get("pred_fx") not in ("", None):
        return float(row["pred_fx"])
    ex = json.loads(row.get("extra") or "{}")
    v = ex.get("pred_fx", ex.get("pred_f_px"))
    return float(v) if v is not None else float("nan")


def v0_s3(row: dict, target: str) -> float:
    """V0's S3 (``verify.signals.s3_per_model``) from the ordered-pair columns: V0 evaluated each unordered pair
    once as log(a / b) with a before b in its sorted model keys, so that orientation is read here."""
    name = {v: k for k, v in V0_MODELS.items()}
    vals = []
    for m in V0_MODELS.values():
        if m == target:
            continue
        a, b = (target, m) if name[target] < name[m] else (m, target)
        vals.append(float(row[pair_col(a, b, "abs")]))
    v = np.asarray(vals)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def flip_matches_depth(flip_cfg: dict, flip_dir: Path, depth_dir: Path) -> bool:
    """The flip statistics belong to the depth: flip_only read it (``source_run``); a full run either is the
    depth run (stored depth) or checked its depth against it byte for byte (``reference_run``)."""
    def same(p) -> bool:
        return p is not None and Path(p).resolve() == Path(depth_dir).resolve()
    if flip_cfg.get("mode") == "flip_only":
        return same(flip_cfg.get("source_run"))
    if flip_cfg.get("mode") == "full":
        return same(flip_cfg.get("reference_run")) or (flip_cfg.get("store_depth") and same(flip_dir))
    return False


def frozen_s3(pairs: dict, target: str, arch: dict, rep: dict) -> float:
    members = [rep[x] for x in rep if x != arch[target]]
    return committee_score(pairs, target, members, "abs")


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def work(job):
    ids, depth_runs, raw_root, arch, rep = job
    rows, hashes = [], {}
    for fid in ids:
        drive, frame = fid.split("/")
        grids = {}
        for v, rd in depth_runs.items():
            dp = Path(rd) / drive / f"{frame}.npy"
            hashes[str(dp)] = sha256_file(dp)
            grids[v] = sample_grid(np.load(dp))
        pairs = all_pair_stats(grids)
        img = Path(raw_root) / drive[:10] / drive / "image_02" / "data" / f"{frame}.png"
        hashes[str(img)] = sha256_file(img)
        bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read {img}")
        row = {"drive": drive, "frame": frame, **image_stats(bgr)}
        for (a, b), st in pairs.items():
            for s in (*STATS, "n"):
                row[pair_col(a, b, s)] = st[s]
        for v in depth_runs:
            row[f"s3__{v}"] = frozen_s3(pairs, v, arch, rep)
        rows.append(row)
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return rows, hashes, blocked, ev


def checked(d: Path, prereg_sha: str | None = None) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    if prereg_sha is not None:
        p = (m.get("config") or {}).get("preregistration") or {}
        if p.get("config_sha256") != prereg_sha:
            raise SystemExit(f"{d}: not gated by this pre-registration")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True, choices=["dev", "test"])
    ap.add_argument("--test-inputs", default=None)
    ap.add_argument("--preregistration", default=None)
    ap.add_argument("--dev-f1", action="append", default=[], metavar="VARIANT=RUN",
                    help="dev only: F1 run for a variant whose config entry is still TBD (recorded in config.yaml)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    prereg = None
    if a.frames == "test":
        from metric_grounding.utils.prereg import check_preregistration
        if not (a.preregistration and a.test_inputs):
            raise SystemExit("test frames need --preregistration and --test-inputs")
        prereg = {"document": a.preregistration, "config": CONFIG,
                  "config_sha256": check_preregistration(REPO, REPO / a.preregistration, REPO / CONFIG)}
        T = load_yaml(REPO / a.test_inputs)
        inp = {"depth": C["test_reference"]["depth"], "flip": T["flip"], "sigma": T["sigma"], "f1": T["f1"]}
    else:
        inp = {k: dict(C["dev_inputs"][k]) for k in ("depth", "flip", "sigma", "f1")}
        for item in a.dev_f1:
            v, run = item.split("=", 1)
            if str(inp["f1"].get(v)) != "TBD":
                raise SystemExit(f"--dev-f1 {v}: the config entry is not TBD")
            inp["f1"][v] = run
    variants = list(C["variants"])
    arch = {v: C["variants"][v]["arch"] for v in variants}
    rep = C["frozen_s3_committee"]
    for k in ("depth", "flip"):
        if sorted(inp[k]) != sorted(variants):
            raise SystemExit(f"{k} runs incomplete in the inputs")
    for k in ("depth", "flip", "sigma", "f1"):
        if any(str(x).startswith("TBD") for x in inp[k].values()):
            raise SystemExit(f"{k}: a run is still TBD")
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    prereg_sha = prereg["config_sha256"] if prereg else None
    run_dirs = {}
    for k in ("depth", "flip", "sigma", "f1"):
        for v, rd in inp[k].items():
            d = (REPO / rd).resolve()
            checked(d, prereg_sha if (prereg_sha and k != "depth") else None)
            run_dirs[(k, v)] = d
    # frame list: the depth runs' frames, identical across variants
    rows_of = {key: {f"{r['drive']}/{r['frame']}": r for r in read_csv(d / "per_frame.csv")}
               for key, d in run_dirs.items()}
    ids = [f"{r['drive']}/{r['frame']}" for r in read_csv(run_dirs[("depth", variants[0])] / "per_frame.csv")]
    if len(ids) != int(C["frames"][a.frames]["count"]):
        raise SystemExit("unexpected number of frames")
    for key, rr in rows_of.items():
        if sorted(rr) != sorted(ids):
            raise SystemExit(f"{key}: frame list differs")
    for v in variants:
        if not flip_matches_depth(load_yaml(run_dirs[("flip", v)] / "config.yaml"), run_dirs[("flip", v)],
                                  run_dirs[("depth", v)]):
            raise SystemExit(f"{v}: flip run does not belong to the depth run")

    name = a.name or f"r2_kitti_signals_{a.frames}"
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("r2_signals")
    cfg = {"stage": "r2_kitti_signals", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
           "frames": a.frames, "inputs": {k: {v: str(run_dirs[(k, v)]) for v in inp[k]} for k in inp},
           "grid": "verify.signals.sample_grid", "pair_stats": "verify.pairwise.pair_stats",
           "b2": "run_e3_ddad_signals.image_stats", "frozen_s3_committee": rep,
           **({"preregistration": prereg} if prereg else {})}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {}
    for d in set(run_dirs.values()):
        inputs[str(d / "manifest.json")] = sha256_file(d / "manifest.json")
        inputs[str(d / "per_frame.csv")] = sha256_file(d / "per_frame.csv")
    keep = [run_dir, *set(run_dirs.values())]
    if a.frames == "dev":
        keep.append((REPO / V0_SIGNALS).resolve())
    dirs, files = method_guard_paths(paths, load_yaml(REPO / PROTOCOL), REPO / paths["outputs_root"], keep=keep)
    dirs, files = [str(x) for x in dirs], [str(x) for x in files]
    manifest = build_manifest(run_name=name, argv=sys.argv, config=cfg, repo_root=REPO)
    status, prow, srows, blocked, ev_any, t0 = "failed", [], [], [], False, None
    try:
        depth_runs = {v: str(run_dirs[("depth", v)]) for v in variants}
        jobs = [(ids[s:s + CHUNK], depth_runs, paths["kitti_raw_root"], arch, rep) for s in range(0, len(ids), CHUNK)]
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for i, (rws, hs, bl, ev) in enumerate(ex.map(work, jobs)):
                prow += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                    log.info("%d / %d chunks", i + 1, len(jobs))
        with GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files) as g:
            calib = {}
            root = Path(paths["kitti_raw_root"])
            focal_vars = [v for v in variants if C["variants"][v]["intrinsics"] == "none"
                          and all(math.isfinite(focal_from_row(r)) for r in rows_of[("depth", v)].values())]
            for r in prow:
                fid = f"{r['drive']}/{r['frame']}"
                date = r["drive"][:10]
                if date not in calib:
                    calib[date] = load_kitti_calib(root / date).intrinsics()["fx"]
                focals = {v: focal_from_row(rows_of[("depth", v)][fid]) for v in focal_vars}
                for v in focal_vars:
                    r[f"s6p__{v}"] = focal_disagreement(focals, v, focal_vars)
                for v in variants:
                    s = {"drive": r["drive"], "frame": r["frame"], "variant": v, "s3": r[f"s3__{v}"],
                         **{k: r[k] for k in ("b2_lum_mean", "b2_lap_var", "b2_sat_frac")}}
                    fr = rows_of[("flip", v)][fid]
                    s["b1_flip_median"], s["b1_flip_p90"] = fnum(fr["flip_absdlog_median"]), fnum(fr["flip_absdlog_p90"])
                    if ("f1", v) in run_dirs:
                        f1 = rows_of[("f1", v)][fid]
                        valid = str(f1["f1_valid"]) in ("1", "True")
                        s["f1_valid"] = int(valid)
                        s["f1_s"] = fnum(f1["f1_s"]) if valid else ""
                        s["s1"] = s1_road_inconsistency(fnum(f1["f1_s"]) if valid else float("nan"), valid)
                    if ("sigma", v) in run_dirs:
                        sr = rows_of[("sigma", v)][fid]
                        s["s2_full_mean"], s["s2_full_p90"] = fnum(sr["sigma_full_mean"]), fnum(sr["sigma_full_p90"])
                    if v in focal_vars:
                        s["pred_fx"] = focals[v]
                        s["s6"] = abs(math.log(focals[v] / calib[date]))
                        s["s6p"] = r[f"s6p__{v}"]
                    srows.append(s)
            blocked += g.blocked
        for name_, rows_ in (("pairs_per_frame.csv", prow), ("signals_per_frame.csv", srows)):
            fields = list(dict.fromkeys(k for x in rows_ for k in x))
            with open(run_dir / name_, "x", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows_)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        if a.frames == "dev":   # T0-e: V0's S3 (median over the other three V0 models) rebuilt from the pairs
            by = {f"{r['drive']}/{r['frame']}": r for r in prow}
            v0m = list(V0_MODELS.values())
            worst, bad, n = 0.0, 0, 0
            for s in read_csv(REPO / V0_SIGNALS / "signals_per_frame.csv"):
                if s["setting"] != "default":
                    continue
                v = V0_MODELS[s["model"]]
                r = by[f"{s['drive']}/{s['frame']}"]
                x = v0_s3(r, v)
                d = abs(x - float(s["S3"]))
                worst, bad, n = max(worst, d), bad + int(d != 0.0), n + 1
            t0 = {"name": "T0-e", "rows_compared": n, "violations": bad, "max_abs_diff": worst,
                  "rule": "exact equality", "pass": bad == 0 and n == 4 * len(ids)}
            (run_dir / "t0_check.json").write_text(json.dumps(t0, indent=1), encoding="utf-8")
            log.info("T0-e: %s", t0)
            if not t0["pass"]:
                raise RuntimeError("T0-e failed: rebuilt V0 S3 differs from the V0 signals run")
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        manifest["frame_list"] = {"count": len(ids), "sha256": sha256_lines(ids)}
        status = "completed"
    finally:
        manifest["extra"] = {"frames": len(prow), "t0": t0,
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             **{f"{n_[:-4]}_sha256": sha256_file(run_dir / n_)
                                for n_ in ("pairs_per_frame.csv", "signals_per_frame.csv") if (run_dir / n_).exists()}}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
