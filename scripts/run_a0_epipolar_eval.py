"""A0-2 evaluation: epipolar structure signals vs ground truth on the KITTI development drives (CPU).

Plan ``docs/a0/a0_precheck_plan.md`` Sections 4.2 and 4.3 (D-A28), config ``configs/experiments/a0_precheck.yaml``
(``epipolar.eval`` and ``epipolar.criteria``), functions in ``eval/a0_precheck.py``.

Inputs: a completed A0-2 signal run (``run_a0_epipolar_signals.py``), the flow run and depth runs it used, the
monodepth2 GT cache (exact hits on the stride-4 grid, 1 < gt < 80, no interpolation), the KITTI annotated depth
zip (E4 contrast only), the R2 KITTI evaluation (``abs_rel_oracle_s`` and the q80 failure type) and the R2
signals (``b1_flip_median``). Only non-abstained frames of the primary gap are evaluated. E1 / E4 / P4 and
``abs_rel_oracle_s_wc`` need |P| >= ``min_paired`` (user 2026-12-16); frames below are counted per variant.

Usage (mg-repro):
    python scripts/run_a0_epipolar_eval.py --signals-run outputs/<..._a0_epipolar_signals_dev> --workers 4

Output: outputs/<YYYYMMDD-HHMMSS>_a0_epipolar_eval_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    eval_per_frame.csv (frame x variant), summary.json (coverage, E1-E4, P1-P4, verdict)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.kitti_annotated import AnnotatedDepth  # noqa: E402
from metric_grounding.eval import a0_precheck as a0  # noqa: E402
from metric_grounding.eval.failure_decomp import TYPE_CODES, failure_types  # noqa: E402
from metric_grounding.geometry.flow_plane import expected_log_b  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify.epipolar import expand_geometry  # noqa: E402

CONFIG = "configs/experiments/a0_precheck.yaml"
BASE_FIELDS = ["drive", "frame", "variant", "n_H", "n_P", "small_P", "e1_rho", "r_fm_med", "r_oracle_med",
               "oracle_ratio", "oracle_ann_ratio", "abs_rel_oracle_s_wc", "share_wc", "share_low_parallax", "share_outlier",
               "share_inconsistent", "frac_top_inconsistent", "rho_cycle", "rho_info"]


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def work(job):
    drive, frames, sig_dir, flow_dir, depth_runs, gt_cache, ann_zip, pair_sha, gap, ev = job
    sig_dir, flow_dir = Path(sig_dir), Path(flow_dir)
    hashes, rows = {}, []
    gtm = load_sparse_maps(Path(gt_cache) / drive / "monodepth2.npz")
    ann = AnnotatedDepth(ann_zip)
    lo, hi = float(ev["gt_range"]["lo"]), float(ev["gt_range"]["hi"])
    for fr in frames:
        gp = sig_dir / "geometry" / drive / f"g{gap}" / f"{fr}.npz"
        hashes[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            arrs = {k: z[k] for k in z.files}
        geom = expand_geometry(arrs)
        fp = flow_dir / drive / f"sparse_g{gap}" / f"{fr}.npz"
        data = fp.read_bytes()
        if sha256_bytes(data) != pair_sha[fr]:
            raise RuntimeError(f"{fp}: SHA256 differs from pairs.csv")
        hashes[str(fp)] = pair_sha[fr]
        with np.load(io.BytesIO(data)) as z:
            rr, cc = z["rows"].astype(np.int64), z["cols"].astype(np.int64)
            cycle = np.linalg.norm(z["cycle"].astype(np.float64), axis=-1).ravel()
            u_info = expected_log_b(z["info"]).ravel()
        if rr.size * cc.size != int(arrs["n_grid"]):
            raise RuntimeError(f"{gp}: grid size differs from the flow file")
        vv, uu = np.meshgrid(rr.astype(np.float64), cc.astype(np.float64), indexing="ij")
        gt = gtm.dense(fr)
        hit, gt_grid = a0.grid_hits(gt, rr, cc, lo, hi)
        a = ann.depth(drive, fr)
        ann_grid = None if a is None else a[np.ix_(rr, cc)].astype(np.float64).ravel()
        if a is not None and a.shape != gt.shape:
            raise RuntimeError(f"{drive}/{fr}: annotated shape {a.shape} != GT {gt.shape}")
        for v, rd in depth_runs.items():
            dp = Path(rd) / drive / f"{fr}.npy"
            hashes[str(dp)] = sha256_file(dp)
            d = np.load(dp)
            if d.shape != gt.shape:
                raise RuntimeError(f"{dp}: shape {d.shape} != GT {gt.shape}")
            d_grid = d[np.ix_(rr, cc)].astype(np.float64).ravel()
            out = a0.epipolar_frame_eval(d_grid, gt_grid, hit, geom, cycle, u_info, uu.ravel(), vv.ravel(),
                                         arrs["epipole"], ev)
            out["oracle_ann_ratio"] = (float("nan") if ann_grid is None else
                                       a0.oracle_ann_ratio(d_grid, ann_grid, geom, lo, hi, int(ev["min_paired"])))
            rows.append({"drive": drive, "frame": fr, "variant": v, **out})
    ann.close()
    return drive, rows, hashes


def med(x) -> float:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=np.float64)
    return float(np.median(x)) if x.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signals-run", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="a0_epipolar_eval_dev")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    E, EV, CR = C["epipolar"], C["epipolar"]["eval"], C["epipolar"]["criteria"]
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    out_root = REPO / paths["outputs_root"]
    variants, main_v = list(C["variants"]["all"]), C["variants"]["main"]
    gap = int(E["primary_gap"])
    sig_dir = (REPO / a.signals_run).resolve()
    sman = completed(sig_dir)
    scfg = load_yaml(sig_dir / "config.yaml")
    flow_dir = (REPO / E["flow_run"]).resolve()
    depth_runs = {v: str((REPO / E["depth_runs"][v]).resolve()) for v in variants}
    if Path(scfg["flow_run"]) != flow_dir or {k: str(Path(p)) for k, p in scfg["depth_runs"].items()} != depth_runs:
        raise SystemExit("signal run used other inputs than the config")
    if gap not in scfg["geometry_gaps"]:
        raise SystemExit("signal run has no geometry for the primary gap")
    sig_csv = sig_dir / "signals_per_frame.csv"
    if sman["extra"]["signals_csv_sha256"] != sha256_file(sig_csv):
        raise SystemExit("signals_per_frame.csv changed since the signal run")
    lab_dir = (REPO / EV["labels_run"]).resolve()
    b1_dir = (REPO / EV["signals_run"]).resolve()
    gt_cache = (REPO / EV["gt_cache"]).resolve()
    for d in (lab_dir, b1_dir, gt_cache, flow_dir):
        completed(d)
    consts = json.loads((REPO / EV["constants"]).read_text(encoding="utf-8"))
    ann_zip = paths["e2_0"]["kitti_depth_annotated_zip"]
    inputs = {str(p): sha256_file(p) for p in [sig_dir / "manifest.json", sig_csv, lab_dir / "manifest.json",
                                               lab_dir / "decomp_per_frame.csv", b1_dir / "manifest.json",
                                               b1_dir / "signals_per_frame.csv", gt_cache / "manifest.json",
                                               flow_dir / "manifest.json", REPO / EV["constants"]]}
    inputs[ann_zip] = sha256_file(ann_zip)

    sig = read_csv(sig_csv)
    S = {(r["drive"], r["frame"], int(r["gap"]), r["variant"]): r for r in sig}
    lab = {(r["drive"], r["frame"], r["variant"]): r for r in read_csv(lab_dir / "decomp_per_frame.csv")}
    b1 = {(r["drive"], r["frame"], r["variant"]): fnum(r["b1_flip_median"])
          for r in read_csv(b1_dir / "signals_per_frame.csv")}
    frames_all = sorted({(r["drive"], r["frame"]) for r in sig})
    drives = sorted({d for d, _ in frames_all})
    # structure-type q80 failure of every variant (R2 frozen tau)
    stype = {}
    for v in variants:
        tau = float(consts["variants"][v]["tau_q80"])
        keys = [(d, f) for d, f in frames_all]
        t = failure_types([fnum(lab[(d, f, v)]["abs_rel_raw"]) > tau for d, f in keys],
                          [fnum(lab[(d, f, v)]["abs_rel_scale"]) > tau for d, f in keys],
                          [fnum(lab[(d, f, v)]["abs_rel_affine"]) > tau for d, f in keys])
        stype[v] = {k: int(x) == TYPE_CODES["structure"] for k, x in zip(keys, t)}

    # coverage per drive and gap (abstention is the same for every variant)
    coverage = {}
    for g in E["gaps"]:
        cg = {}
        for d in drives:
            rs = [S[(d, f, int(g), main_v)] for dd, f in frames_all if dd == d]
            cg[d] = {"frames": len(rs), "valid": sum(r["abstain"] == "0" for r in rs),
                     "reasons": dict(Counter(r["abstain_reason"] for r in rs if r["abstain"] == "1"))}
            cg[d]["valid_fraction"] = cg[d]["valid"] / cg[d]["frames"]
        coverage[f"g{g}"] = cg
    valid = [(d, f) for d, f in frames_all if S[(d, f, gap, main_v)]["abstain"] == "0"]
    for v in variants:      # abstention must not depend on the variant
        if any(S[(d, f, gap, v)]["abstain"] != S[(d, f, gap, main_v)]["abstain"] for d, f in frames_all):
            raise SystemExit(f"abstention differs between variants ({v})")

    run_dir = make_run_dir(out_root, a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("a0_eval")
    rc = {"stage": "a0_epipolar_eval", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "signals_run": str(sig_dir), "flow_run": str(flow_dir), "depth_runs": depth_runs, "gap": gap,
          "labels_run": str(lab_dir), "b1_run": str(b1_dir), "gt_cache": str(gt_cache), "annotated_zip": ann_zip,
          "eval": EV, "criteria": CR, "p2_variant": main_v}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=rc, repo_root=REPO)
    status, rows = "failed", []
    try:
        jobs = []
        for d in drives:
            pair_sha = {r["frame_t"]: r["sparse_sha256"] for r in read_csv(flow_dir / d / "pairs.csv")
                        if int(r["gap"]) == gap}
            frs = [f for dd, f in valid if dd == d]
            if frs:
                jobs.append((d, frs, str(sig_dir), str(flow_dir), depth_runs, str(gt_cache), ann_zip, pair_sha,
                             gap, EV))
        with ProcessPoolExecutor(a.workers) as ex:
            for d, rws, hs in ex.map(work, jobs):
                rows += rws
                inputs.update(hs)
                log.info("%s done (%d rows)", d, len(rws))
        if len(rows) != len(valid) * len(variants):
            raise RuntimeError("row count differs from valid frames x variants")
        for r in rows:
            k = (r["drive"], r["frame"])
            r["A2"] = fnum(S[(k[0], k[1], gap, r["variant"])]["A2"])
            r["abs_rel_oracle_s"] = fnum(lab[(k[0], k[1], r["variant"])]["abs_rel_oracle_s"])
            r["b1_flip_median"] = b1.get((k[0], k[1], r["variant"]), float("nan"))
            r["structure_fail"] = int(stype[r["variant"]][k])
        extra = sorted({k for r in rows for k in r} - set(BASE_FIELDS)
                       - {"A2", "abs_rel_oracle_s", "b1_flip_median", "structure_fail"})
        fields = BASE_FIELDS + ["A2", "abs_rel_oracle_s", "b1_flip_median", "structure_fail"] + extra
        with open(run_dir / "eval_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)

        # ------------------------------------------------------------------ summary
        n_by_drive = {d: coverage[f"g{gap}"][d]["frames"] for d in drives}
        nv_by_drive = {d: coverage[f"g{gap}"][d]["valid"] for d in drives}
        incl = a0.p3_included_drives(nv_by_drive, n_by_drive, int(CR["p3_drive_min_frames"]),
                                     float(CR["p3_drive_min_fraction"]))
        per_v = {}
        for v in variants:
            R = [r for r in rows if r["variant"] == v]
            A2 = np.array([r["A2"] for r in R])
            y = np.array([r["abs_rel_oracle_s"] for r in R])
            yb = np.array([r["b1_flip_median"] for r in R])
            ywc = np.array([r["abs_rel_oracle_s_wc"] for r in R])
            dr = [r["drive"] for r in R]
            w_med, w_per = a0.within_group_median_spearman(A2, y, dr, incl)
            wb_med, wb_per = a0.within_group_median_spearman(yb, y, dr, incl)
            ok = [r for r in R if not r["small_P"]]
            sf = [r for r in ok if r["structure_fail"]]
            per_v[v] = {
                "frames": len(R), "skipped_small_P": int(sum(r["small_P"] for r in R)),
                "E1_frame_median_rho": med([r["e1_rho"] for r in ok]),
                "E1_frames": int(sum(np.isfinite(r["e1_rho"]) for r in ok)),
                "E2_pooled_rho": a0.spearman(A2, y), "E2_b1_pooled_rho": a0.spearman(yb, y),
                "E2_within_drive_median": w_med, "E2_b1_within_drive_median": wb_med,
                "E2_within_drive": w_per, "E2_b1_within_drive": wb_per,
                "E2_diag_rho_wc": a0.spearman(A2, ywc),
                "E3_share_wc_median": med([r["share_wc"] for r in R]),
                "E3_share_low_parallax_median": med([r["share_low_parallax"] for r in R]),
                "E3_share_outlier_median": med([r["share_outlier"] for r in R]),
                "E3_share_inconsistent_median": med([r["share_inconsistent"] for r in R]),
                "E3_frac_top_inconsistent_median": med([r["frac_top_inconsistent"] for r in R]),
                "E3_rho_cycle_median": med([r["rho_cycle"] for r in R]),
                "E3_rho_info_median": med([r["rho_info"] for r in R]),
                "E3_bins": {k: {"frame_median_rho": med([r.get(f"{k}_rho", np.nan) for r in ok]),
                                "frames": int(sum(np.isfinite(r.get(f"{k}_rho", np.nan)) for r in ok))}
                            for k in sorted({kk[:-4] for r in ok for kk in r if kk.startswith("e1_") and
                                             kk.endswith("_rho") and kk != "e1_rho"})},
                "E4_ratio_median_all": med([r["oracle_ratio"] for r in ok]),
                "E4_ratio_median_structure_fail": med([r["oracle_ratio"] for r in sf]),
                "E4_structure_fail_frames": len(sf),
                "E4_ann_ratio_median_all": med([r["oracle_ann_ratio"] for r in ok]),
                "E4_ann_ratio_median_structure_fail": med([r["oracle_ann_ratio"] for r in sf]),
            }
            per_v[v]["E2_other_gaps_pooled_rho"] = {}
            for g in E["gaps"]:
                if int(g) == gap:
                    continue
                ks = [(d, f) for d, f in frames_all if S[(d, f, int(g), v)]["abstain"] == "0"]
                per_v[v]["E2_other_gaps_pooled_rho"][f"g{g}"] = {
                    "frames": len(ks),
                    "rho": a0.spearman([fnum(S[(d, f, int(g), v)]["A2"]) for d, f in ks],
                                       [fnum(lab[(d, f, v)]["abs_rel_oracle_s"]) for d, f in ks])}
        m = per_v[main_v]
        p1_hits = [v for v in variants if per_v[v]["E1_frame_median_rho"] >= float(CR["p1_rho"])]
        P1 = (main_v in p1_hits) and len(p1_hits) >= int(CR["p1_min_variants"])
        P2 = bool(m["E3_share_wc_median"] >= float(CR["p2_share"])) if np.isfinite(m["E3_share_wc_median"]) else None
        pooled_ok = (m["E2_pooled_rho"] >= float(CR["p3_rho"])
                     and m["E2_pooled_rho"] - m["E2_b1_pooled_rho"] >= float(CR["p3_margin"]))
        if len(incl) < int(CR["p3_min_drives"]):
            within_ok = None
        else:
            within_ok = bool(m["E2_within_drive_median"] >= float(CR["p3_rho"])
                             and m["E2_within_drive_median"] - m["E2_b1_within_drive_median"] >= float(CR["p3_margin"]))
        P3 = False if (not pooled_ok or within_ok is False) else (None if within_ok is None else True)
        P4 = (bool(m["E4_ratio_median_structure_fail"] <= float(CR["p4_ratio"]))
              if np.isfinite(m["E4_ratio_median_structure_fail"]) else None)
        crit = {"P1": bool(P1), "P1_variants": p1_hits, "P2": P2, "P3": P3, "P3_pooled_ok": bool(pooled_ok),
                "P3_within_ok": within_ok, "P3_included_drives": incl,
                "P3_excluded_drives": {d: {"valid": nv_by_drive[d], "frames": n_by_drive[d]}
                                       for d in drives if d not in incl},
                "P4": P4}
        crit["verdict"] = a0.a0_2_verdict(crit)
        summary = {"gap": gap, "valid_frames": len(valid), "frames": len(frames_all), "coverage": coverage,
                   "variants": per_v, "criteria": crit, "label": "exploratory (KITTI dev, fourth use)"}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        status = "completed"
        log.info("verdict %s", crit["verdict"])
    finally:
        manifest["extra"] = {"rows": len(rows), **({"eval_csv_sha256": sha256_file(run_dir / "eval_per_frame.csv")}
                                                   if (run_dir / "eval_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
