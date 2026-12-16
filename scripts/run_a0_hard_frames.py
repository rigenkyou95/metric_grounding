"""A0-1: common hard frames, blind coding panels and GT-artefact indicators (evaluation side, CPU).

Plan ``docs/a0/a0_precheck_plan.md`` Sections 2 and 3 (D-A28), config ``configs/experiments/a0_precheck.yaml``
(``hard_frames``), functions in ``eval/a0_precheck.py``.

1. Common hard frames (plan 2) on DDAD dev (R1 decomposition, range r80, E3 frozen tau) and KITTI dev (R2
   evaluation, R2 frozen tau); the run stops if the counts differ from the draft counts in the config.
2. Sampling (plan 3.1, seed from the config): DDAD 1 failure + 1 control frame per scene with hard frames
   (a scene without any non-q80 frame takes its control from its non-hard frames, group ``control_fallback``);
   KITTI 15 hard frames equally spaced in time (largest-remainder allocation over drives) + 15 controls
   (same drive, not a q80 failure). 26 hashes for the user's blind re-coding (13 + 13).
3. Panels (plan 3.2): one PNG per sampled frame, named by a hash; the group is only in ``sealed_groups.csv``.
4. Indicators (plan 3.3): I1-I3 on the sampled frames (UniDepthV2+K, paired pixels of the label run);
   on every KITTI frame with an annotated map, I4, I4-intersection, deletion effect, I4b and its 3 x 3 control;
   the pixel-paired ones on the aligned annotated map ann[y + 1, x + 1] (``i4_family``). T0-ann measures the
   alignment (shifts in [-1, 1]^2, agreement after removing the per-frame median offset, cross-checked with
   the hit count); unless both pick the expected shift, I4b is blanked and I4_inter / delete_effect are flagged
   (``pairing_unverified``) in every output.
   Integrity gate: the recomputed scale-aligned AbsRel and s* of the main variant must match the label run.

Usage (mg-repro):
    python scripts/run_a0_hard_frames.py --workers 4

Output: outputs/<YYYYMMDD-HHMMSS>_a0_hard_frames_dev/ manifest.json, config.yaml, run.log, input_sha256.json,
    hard_frames.csv, sealed_groups.csv, coding_sheet.csv, user_subset.csv, panels/<hash>.png,
    indicators_sample.csv, kitti_i4_per_frame.csv, alignment.json, summary.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.data.gt_cache import load_sparse_maps  # noqa: E402
from metric_grounding.data.kitti_annotated import AnnotatedDepth  # noqa: E402
from metric_grounding.eval import a0_precheck as a0  # noqa: E402
from metric_grounding.eval.crops import crop_mask  # noqa: E402
from metric_grounding.eval.metrics import positive_valid_mask  # noqa: E402
from metric_grounding.eval.protocols import STANDARD_EIGEN, standard_eigen_mask  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/a0_precheck.yaml"
TOL = 1e-9
LABELS = {"unidepth_v2_vitl_K": "UniDepthV2+K", "depth_pro_K": "Depth Pro+f", "moge2_vitl_none": "MoGe-2",
          "dav2_metric_vkitti_vits_none": "DA-V2 Metric"}


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def panel_hash(seed: int, dataset: str, scene: str, frame: str) -> str:
    return hashlib.sha256(f"a0|{seed}|{dataset}|{scene}|{frame}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------- selection

def select(rows, key, tau: float, main: str, cross, H: dict):
    by = {}
    for r in rows:
        by.setdefault(r["variant"], {})[key(r)] = r
    ids = sorted(by[main])
    col = lambda v, c: np.array([float(by[v][i][c]) for i in ids])  # noqa: E731
    s = a0.common_hard_frames(col(main, "abs_rel_raw"), col(main, "abs_rel_scale"), col(main, "abs_rel_affine"),
                              tau, {v: col(v, "abs_rel_scale") for v in cross}, float(H["cross_quantile"]),
                              int(H["min_votes"]))
    s["ids"] = ids
    s["main_scale"] = col(main, "abs_rel_scale")
    s["main_s_star"] = col(main, "s_star")
    return s


def sample_groups(sel_d, sel_k, H: dict, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    ids = sel_d["ids"]
    scenes = sorted({ids[i][0] for i in np.flatnonzero(sel_d["hard"])})
    for sc in scenes:
        hard = [ids[i] for i in np.flatnonzero(sel_d["hard"]) if ids[i][0] == sc]
        ctrl = [ids[i] for i in np.flatnonzero(~sel_d["q80_fail"]) if ids[i][0] == sc]
        group = "control"
        n = int(H["sample"]["ddad_per_scene"])
        for i in sorted(rng.choice(len(hard), size=n, replace=False)):
            out.append(("ddad", hard[i][0], hard[i][1], "failure"))
        if len(ctrl) < n:        # fallback (scene without non-q80 frames): same scene, not a common hard frame
            ctrl = [ids[i] for i in np.flatnonzero(~sel_d["hard"]) if ids[i][0] == sc]
            group = "control_fallback"
            if len(ctrl) < n:
                raise RuntimeError(f"DDAD scene {sc}: no control frame")
        for i in sorted(rng.choice(len(ctrl), size=n, replace=False)):
            out.append(("ddad", ctrl[i][0], ctrl[i][1], group))
    ids = sel_k["ids"]
    hard = [ids[i] for i in np.flatnonzero(sel_k["hard"])]
    alloc = a0.largest_remainder(Counter(d for d, _ in hard), int(H["sample"]["kitti_failure"]))
    for d in sorted(alloc):
        hd = sorted([x for x in hard if x[0] == d], key=lambda x: int(x[1]))
        for x in a0.equally_spaced(hd, alloc[d]):
            out.append(("kitti", x[0], x[1], "failure"))
        ctrl = sorted([ids[i] for i in np.flatnonzero(~sel_k["q80_fail"]) if ids[i][0] == d], key=lambda x: int(x[1]))
        for i in sorted(rng.choice(len(ctrl), size=alloc[d], replace=False)):
            out.append(("kitti", ctrl[i][0], ctrl[i][1], "control"))
    fail = sorted(panel_hash(seed, *x[:3]) for x in out if x[3] == "failure")
    ctl = sorted(panel_hash(seed, *x[:3]) for x in out if x[3].startswith("control"))
    k = int(H["sample"]["user_subset"]) // 2
    user = sorted([fail[i] for i in rng.choice(len(fail), k, replace=False)]
                  + [ctl[i] for i in rng.choice(len(ctl), k, replace=False)])
    return out, user, alloc


# ------------------------------------------------------------------------------------- panels

def residual(pred, gt, valid, lo, hi):
    ars, s = a0.abs_rel_scale(pred[valid], gt[valid], lo, hi)
    r = np.log(np.clip(s * pred[valid].astype(np.float64), lo, hi) / np.clip(gt[valid].astype(np.float64), lo, hi))
    return r, s


def draw_panel(path: Path, title: str, rgb, gt, valid, preds: dict, main: str, cross, lo, hi, clip, top_fraction,
               ann=None, ann_valid=None):
    ys, xs = np.nonzero(valid)
    gray = np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)] * 3)
    h, w = gt.shape
    fig, axes = plt.subplots(3, 3, figsize=(18, 18 * 3 * h / (3 * w) + 1.2), dpi=100)
    pt = max(0.2, 2.0 * 1242 / w)

    def base(ax, img, t):
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
        ax.set_axis_off()

    base(axes[0, 0], rgb, "RGB")
    base(axes[0, 1], gray, "GT depth (m)")
    sc = axes[0, 1].scatter(xs, ys, c=gt[valid], s=pt, cmap="turbo", vmin=lo, vmax=hi, linewidths=0)
    fig.colorbar(sc, ax=axes[0, 1], fraction=0.03)
    im = axes[0, 2].imshow(np.clip(preds[main], lo, hi), cmap="turbo", vmin=lo, vmax=hi)
    axes[0, 2].set_title(f"{LABELS[main]} depth (m)", fontsize=10)
    axes[0, 2].set_axis_off()
    fig.colorbar(im, ax=axes[0, 2], fraction=0.03)
    for ax, v in zip([axes[1, 0], axes[1, 1], axes[1, 2], axes[2, 0]], [main, *cross]):
        r, _ = residual(preds[v], gt, valid, lo, hi)
        base(ax, gray, f"log(s* pred / gt), {LABELS[v]}")
        sc = ax.scatter(xs, ys, c=r, s=pt, cmap="coolwarm", vmin=-clip, vmax=clip, linewidths=0)
    fig.colorbar(sc, ax=axes[1, 2], fraction=0.03)
    r, _ = residual(preds[main], gt, valid, lo, hi)
    top = a0.top_mask(np.abs(r), top_fraction)
    base(axes[2, 1], rgb, f"top {int(round(top_fraction * 100))} % |r|, {LABELS[main]} (red: pred farther, cyan: nearer)")
    axes[2, 1].scatter(xs[top], ys[top], c=np.where(r[top] > 0, "red", "cyan"), s=pt * 2, linewidths=0)
    if ann is not None:
        ya, xa = np.nonzero(ann_valid)
        ra, _ = residual(preds[main], ann, ann_valid, lo, hi)
        base(axes[2, 2], gray, f"log(s* pred / annotated gt), {LABELS[main]}")
        axes[2, 2].scatter(xa, ya, c=ra, s=pt, cmap="coolwarm", vmin=-clip, vmax=clip, linewidths=0)
    else:
        axes[2, 2].set_axis_off()
        axes[2, 2].text(0.5, 0.5, "no annotated GT", ha="center", va="center", fontsize=12)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    with open(path, "xb") as f:
        fig.savefig(f, format="png")
    plt.close(fig)


# ------------------------------------------------------------------------------------- workers

def work_ddad(job):
    items, gt_dir, runs, frames_csv_rows, ddad_root, rng_cfg, ind, pan, main, cross, run_dir, seed = job
    lo, hi = float(rng_cfg["lo"]), float(rng_cfg["hi"])
    out, hashes = [], {}
    for scene, sid, group in items:
        gp = Path(gt_dir) / scene / f"{int(sid):04d}.npz"
        hashes[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            idx, gv, shape = z["idx"], z["depth"].astype(np.float64), tuple(int(s) for s in z["shape"])
        gt = np.zeros(shape)
        gt.flat[idx] = gv
        preds = {}
        for v, rd in runs.items():
            dp = Path(rd) / scene / f"{int(sid):04d}.npz"
            hashes[str(dp)] = sha256_file(dp)
            with np.load(dp) as z:
                preds[v] = z["depth"].astype(np.float64)
        valid = np.zeros(shape, dtype=bool)
        ok = (gv > lo) & ((gv <= hi) if rng_cfg["hi_inclusive"] else (gv < hi))
        for p in preds.values():
            pv = p.flat[idx]
            ok &= np.isfinite(pv) & (pv > 0)
        valid.flat[idx[ok]] = True
        fr = frames_csv_rows[(scene, int(sid))]
        ip = Path(ddad_root) / fr["image"]
        hashes[str(ip)] = sha256_file(ip)
        rgb = cv2.cvtColor(cv2.imread(str(ip), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h = panel_hash(seed, "ddad", scene, sid)
        draw_panel(Path(run_dir) / "panels" / f"{h}.png", h, rgb, gt, valid, preds, main, cross, lo, hi,
                   float(pan["residual_clip"]), float(ind["top_fraction"]))
        i123 = a0.indicators_i123(preds[main], gt, valid, lo, hi, float(ind["top_fraction"]), int(ind["disc_window"]),
                                  float(ind["disc_ratio"]), float(ind["bleed_ratio"]), float(ind["far_m"]))
        out.append({"dataset": "ddad", "scene": scene, "frame": sid, "group": group, "hash": h, **i123})
    return out, hashes, None


def kitti_paired(gt, preds):
    m = standard_eigen_mask(gt, STANDARD_EIGEN)
    for p in preds.values():
        m &= positive_valid_mask(p, STANDARD_EIGEN.pred_min_exclusive)
    return m


def work_kitti(job):
    drive, frames, sample, gt_cache, runs, ann_zip, raw_root, ind, pan, main, cross, run_dir, seed = job
    lo, hi = 1.0, 80.0
    gtm = load_sparse_maps(Path(gt_cache) / drive / "monodepth2.npz")
    ann_r = AnnotatedDepth(ann_zip)
    out_s, out_i4, hashes = [], [], {}
    shifts, meddiff = {}, {}
    ann_shift = tuple(int(x) for x in ind["ann_shift"])
    for fr in frames:
        a = ann_r.depth(drive, fr)
        if a is None and fr not in sample:
            continue
        gt = gtm.dense(fr).astype(np.float64)
        preds = {}
        for v, rd in runs.items():
            dp = Path(rd) / drive / f"{fr}.npy"
            hashes[str(dp)] = sha256_file(dp)
            preds[v] = np.load(dp).astype(np.float64)
        valid = kitti_paired(gt, preds)
        base = crop_mask(*gt.shape, "garg")
        for p in preds.values():
            base &= positive_valid_mask(p, 0.0)
        if a is not None:
            a = a.astype(np.float64)
            if a.shape != gt.shape:
                raise RuntimeError(f"{drive}/{fr}: annotated shape differs")
            i4 = a0.i4_family(preds[main], gt, a, base, lo, hi, float(ind["top_fraction"]), int(ind["min_pixels"]),
                              ann_shift)
            out_i4.append({"drive": drive, "frame": fr, **i4})
            vr = (gt > lo) & (gt < hi) & base
            for k, st in a0.alignment_stats(gt, a, vr, int(ind["align_shift"]), float(ind["align_tol_m"])).items():
                key = f"{k[0]},{k[1]}"
                s = shifts.setdefault(key, {"n_hit": 0, "n_agree": 0})
                s["n_hit"] += st["n_hit"]
                s["n_agree"] += st["n_agree"]
                if np.isfinite(st["med_diff"]):
                    meddiff.setdefault(key, []).append(st["med_diff"])
        if fr in sample:
            group = sample[fr]
            ip = Path(raw_root) / drive[:10] / drive / "image_02" / "data" / f"{fr}.png"
            hashes[str(ip)] = sha256_file(ip)
            rgb = cv2.cvtColor(cv2.imread(str(ip), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h = panel_hash(seed, "kitti", drive, fr)
            av = None if a is None else ((a > lo) & (a < hi) & base)
            draw_panel(Path(run_dir) / "panels" / f"{h}.png", h, rgb, gt, valid, preds, main, cross, lo, hi,
                       float(pan["residual_clip"]), float(ind["top_fraction"]), ann=a, ann_valid=av)
            i123 = a0.indicators_i123(preds[main], gt, valid, lo, hi, float(ind["top_fraction"]),
                                      int(ind["disc_window"]), float(ind["disc_ratio"]), float(ind["bleed_ratio"]),
                                      float(ind["far_m"]))
            row = {"dataset": "kitti", "scene": drive, "frame": fr, "group": group, "hash": h, **i123}
            if a is not None:
                row.update({f"i4_{k}": v for k, v in a0.i4_family(preds[main], gt, a, base, lo, hi,
                                                                  float(ind["top_fraction"]),
                                                                  int(ind["min_pixels"]), ann_shift).items()})
            out_s.append(row)
    ann_r.close()
    return out_s, hashes, {"drive": drive, "i4": out_i4, "shifts": shifts, "med_diff": meddiff}


def med(x) -> float:
    x = np.asarray([v for v in x if v not in ("", None) and np.isfinite(float(v))], dtype=np.float64)
    return float(np.median(x)) if x.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="a0_hard_frames_dev")
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    H, ind, pan = C["hard_frames"], C["hard_frames"]["indicators"], C["hard_frames"]["panels"]
    seed = int(C["seed"])
    main_v, cross, allv = C["variants"]["main"], list(C["variants"]["cross"]), list(C["variants"]["all"])
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    out_root = REPO / paths["outputs_root"]
    D, Kc = H["ddad"], H["kitti"]
    d_lab, k_lab = (REPO / D["labels_run"]).resolve(), (REPO / Kc["labels_run"]).resolve()
    d_gt, d_frames = (REPO / D["gt_run"]).resolve(), (REPO / D["frames_run"]).resolve()
    k_gt = (REPO / Kc["gt_cache"]).resolve()
    d_runs = {v: str((REPO / D["depth_runs"][v]).resolve()) for v in allv}
    k_runs = {v: str((REPO / C["epipolar"]["depth_runs"][v]).resolve()) for v in allv}
    for dd in [d_lab, k_lab, d_gt, d_frames, k_gt, *[Path(p) for p in d_runs.values()], *[Path(p) for p in k_runs.values()]]:
        completed(dd)
    if load_yaml(d_lab / "config.yaml")["inference_runs"] != d_runs:
        raise SystemExit("DDAD depth runs differ from the R1 decomposition inputs")
    ann_zip = paths["e2_0"]["kitti_depth_annotated_zip"]
    inputs = {str(p): sha256_file(p) for p in [d_lab / "manifest.json", d_lab / "decomp_per_frame.csv",
                                               k_lab / "manifest.json", k_lab / "decomp_per_frame.csv",
                                               d_gt / "manifest.json", d_frames / "manifest.json",
                                               d_frames / "frames.csv", k_gt / "manifest.json",
                                               REPO / D["constants"], REPO / Kc["constants"]]}
    inputs[ann_zip] = sha256_file(ann_zip)
    tau_d = float(json.loads((REPO / D["constants"]).read_text(encoding="utf-8"))["variants"][main_v]["tau_q80"])
    tau_k = float(json.loads((REPO / Kc["constants"]).read_text(encoding="utf-8"))["variants"][main_v]["tau_q80"])
    d_rows = [r for r in read_csv(d_lab / "decomp_per_frame.csv") if r["range"] == "r80"]
    if any(r["frame_valid"] != "1" for r in d_rows):
        raise SystemExit("DDAD r80 has invalid frames")
    k_rows = read_csv(k_lab / "decomp_per_frame.csv")
    sel_d = select(d_rows, lambda r: (r["scene"], f"{int(r['sample_idx']):04d}"), tau_d, main_v, cross, H)
    sel_k = select(k_rows, lambda r: (r["drive"], r["frame"]), tau_k, main_v, cross, H)
    counts = {"ddad": {"structure": int(sel_d["structure"].sum()), "hard": int(sel_d["hard"].sum()),
                       "scenes": len({sel_d["ids"][i][0] for i in np.flatnonzero(sel_d["hard"])})},
              "kitti": {"structure": int(sel_k["structure"].sum()), "hard": int(sel_k["hard"].sum()),
                        "drives": len({sel_k["ids"][i][0] for i in np.flatnonzero(sel_k["hard"])})}}
    if counts != H["expected"]:
        raise SystemExit(f"common-hard-frame counts {counts} differ from the draft counts {H['expected']}")
    sample, user, alloc = sample_groups(sel_d, sel_k, H, seed)

    run_dir = make_run_dir(out_root, a.name)
    (run_dir / "panels").mkdir()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("a0_hard")
    rc = {"stage": "a0_hard_frames", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "seed": seed, "tau": {"ddad": tau_d, "kitti": tau_k}, "cross_q": {"ddad": sel_d["cross_q"],
                                                                           "kitti": sel_k["cross_q"]},
          "ddad_depth_runs": d_runs, "kitti_depth_runs": k_runs, "kitti_allocation": alloc, "hard_frames": H}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=a.name, argv=sys.argv, config=rc, repo_root=REPO)
    status = "failed"
    try:
        # 1. per-frame selection table and sampling files
        hf = []
        for ds, s in (("ddad", sel_d), ("kitti", sel_k)):
            for i, (sc, fr) in enumerate(s["ids"]):
                hf.append({"dataset": ds, "scene": sc, "frame": fr, "q80_fail": int(s["q80_fail"][i]),
                           "structure": int(s["structure"][i]), "votes": int(s["votes"][i]), "hard": int(s["hard"][i]),
                           "abs_rel_scale": s["main_scale"][i]})
        write_csv(run_dir / "hard_frames.csv", hf)
        write_csv(run_dir / "sealed_groups.csv",
                  sorted(({"hash": panel_hash(seed, *x[:3]), "dataset": x[0], "scene": x[1], "frame": x[2],
                           "group": x[3]} for x in sample), key=lambda r: r["hash"]))
        write_csv(run_dir / "coding_sheet.csv",
                  sorted(({"hash": panel_hash(seed, *x[:3]), "dataset": x[0], "primary": "", "dominant": "",
                           "sub": "", "notes": ""} for x in sample), key=lambda r: r["hash"]))
        write_csv(run_dir / "user_subset.csv", [{"hash": h} for h in user])

        # 2. workers
        frows = {(r["scene"], int(r["sample_idx"])): r for r in read_csv(d_frames / "frames.csv")
                 if r["role"] == "development"}
        dd_items = {}
        for ds, sc, fr, g in sample:
            if ds == "ddad":
                dd_items.setdefault(sc, []).append((sc, fr, g))
        ddad_root = paths["e3_ddad"]["ddad_root"]
        jobs_d = [(it, str(d_gt), d_runs, {k: frows[k] for k in frows if k[0] == sc}, ddad_root, D["range"], ind, pan,
                   main_v, cross, str(run_dir), seed) for sc, it in sorted(dd_items.items())]
        k_by = {}
        for sc, fr in sel_k["ids"]:
            k_by.setdefault(sc, []).append(fr)
        jobs_k = [(d, sorted(frs, key=int), {fr: g for ds, sc, fr, g in sample if ds == "kitti" and sc == d},
                   str(k_gt), k_runs, ann_zip, paths["kitti_raw_root"], ind, pan, main_v, cross, str(run_dir), seed)
                  for d, frs in sorted(k_by.items())]
        samp_rows, kres = [], []
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(work_kitti, j) for j in jobs_k] + [ex.submit(work_ddad, j) for j in jobs_d]
            for fu in futs:
                rws, hs, kr = fu.result()
                samp_rows += rws
                inputs.update(hs)
                if kr is not None:
                    kres.append(kr)
                    log.info("KITTI %s done", kr["drive"])
        if len(samp_rows) != len(sample):
            raise RuntimeError("sampled-frame rows missing")

        # 3. integrity gate: recomputed scale-aligned AbsRel / s* of the main variant vs the label runs
        lab = {}
        for ds, s in (("ddad", sel_d), ("kitti", sel_k)):
            for i, k in enumerate(s["ids"]):
                lab[(ds, *k)] = (s["main_scale"][i], s["main_s_star"][i])
        i4_rows = [r for kr in kres for r in kr["i4"]]
        diffs = [max(abs(r["abs_rel_scale"] - lab[(r["dataset"], r["scene"], r["frame"])][0]),
                     abs(r["s_star"] - lab[(r["dataset"], r["scene"], r["frame"])][1])) for r in samp_rows]
        diffs += [abs(r["ars_raw"] - lab[("kitti", r["drive"], r["frame"])][0]) for r in i4_rows]
        t0 = {"max_abs_diff": float(max(diffs)), "compared": len(diffs), "tolerance": TOL}
        if not t0["max_abs_diff"] <= TOL:
            raise RuntimeError(f"T0: recomputed AbsRel differs from the label runs ({t0['max_abs_diff']:.3g})")

        # 4. T0-ann alignment (pooled over every annotated frame), per drive and pooled
        expected = tuple(int(x) for x in ind["ann_shift"])
        tot, per_drive = {}, {}
        for kr in kres:
            per_drive[kr["drive"]] = {k: dict(v, med_diff_median=med(kr["med_diff"].get(k, [])))
                                      for k, v in kr["shifts"].items()}
            for k, v in kr["shifts"].items():
                s = tot.setdefault(k, {"n_hit": 0, "n_agree": 0})
                s["n_hit"] += v["n_hit"]
                s["n_agree"] += v["n_agree"]
        align = a0.best_alignment(tot, expected)
        align.update({"pooled": tot, "med_diff_frame_median": {k: med([m for kr in kres for m in kr["med_diff"].get(k, [])])
                                                                for k in tot},
                      "per_drive": per_drive, "drive_hit_argmax": {d: max(v, key=lambda k: v[k]["n_hit"])
                                                                   for d, v in per_drive.items()},
                      "frames": len(i4_rows), "tol_m": float(ind["align_tol_m"])})
        (run_dir / "alignment.json").write_text(json.dumps(align, indent=1, default=float), encoding="utf-8")
        blocked = bool(align["blocked"])
        PAIRED_B = ("I4b", "I4b_top_deleted", "I4b_all_deleted", "I4b_nb", "I4b_nb_top_deleted", "I4b_nb_all_deleted")
        for r in i4_rows:
            r["pairing_unverified"] = int(blocked)
            if blocked:
                for k in PAIRED_B:
                    r[k] = ""
        for r in samp_rows:
            if r["dataset"] == "kitti":
                r["i4_pairing_unverified"] = int(blocked)
                if blocked:
                    for k in PAIRED_B:
                        if f"i4_{k}" in r:
                            r[f"i4_{k}"] = ""

        samp_rows.sort(key=lambda r: (r["dataset"], r["scene"], r["frame"]))
        write_csv(run_dir / "indicators_sample.csv", samp_rows)

        # 5. KITTI I4 groups
        thr_b = float(np.percentile(sel_k["main_scale"], 100 * (1 - float(Kc["peer_top_fraction"]))))
        sens = float(Kc["sensitivity_abs_rel_scale"])
        kidx = {k: i for i, k in enumerate(sel_k["ids"])}
        for r in i4_rows:
            i = kidx[(r["drive"], r["frame"])]
            r["group_a"] = int(sel_k["hard"][i])
            r["group_b"] = int(sel_k["main_scale"][i] > thr_b)
            r["group_sens"] = int(sel_k["main_scale"][i] > sens)
        i4_rows.sort(key=lambda r: (r["drive"], r["frame"]))
        write_csv(run_dir / "kitti_i4_per_frame.csv", i4_rows)

        # 6. summary
        def group_stats(rows, flag):
            drives = {r["drive"] for r in rows if r[flag]}
            g = [r for r in rows if r[flag]]
            c = [r for r in rows if not r[flag] and r["drive"] in drives]
            keys = ["I4", "I4_inter", "delete_effect", "I4b", "I4b_top_deleted", "I4b_all_deleted", "I4b_nb",
                    "I4b_nb_top_deleted", "I4b_nb_all_deleted"]
            return {"frames": len(g), "control_frames": len(c), "drives": sorted(drives),
                    "group_median": {k: med([r[k] for r in g]) for k in keys},
                    "control_median": {k: med([r[k] for r in c]) for k in keys}}

        ind_sum = {}
        for ds in ("ddad", "kitti"):
            for g in ("failure", "control", "control_with_fallback"):
                gs = ("control", "control_fallback") if g == "control_with_fallback" else (g,)
                rs = [r for r in samp_rows if r["dataset"] == ds and r["group"] in gs]
                ind_sum[f"{ds}_{g}"] = {"frames": len(rs), **{k: med([r.get(k, "") for r in rs])
                                                              for k in ("I1", "I2", "I3", "disc_frac_all",
                                                                        "far_frac_all", "i4_I4", "i4_I4b",
                                                                        "i4_I4b_nb")
                                                              if any(k in r for r in rs)}}
        i4 = {"group_b_threshold": thr_b, "sensitivity_threshold": sens,
              "group_b": group_stats(i4_rows, "group_b"), "group_a": group_stats(i4_rows, "group_a"),
              "sensitivity": group_stats(i4_rows, "group_sens")}
        i4b_note = (f"T0-ann did not confirm shift {align['expected_shift']}: I4b blanked, I4_inter / delete_effect "
                    "pixel pairing unverified" if blocked else "")
        summary = {"counts": counts, "tau": rc["tau"], "cross_q": rc["cross_q"], "kitti_allocation": alloc,
                   "sample_sizes": dict(Counter(f"{x[0]}_{x[3]}" for x in sample)), "t0": t0,
                   "indicators_sample": ind_sum, "kitti_i4": i4, "alignment": {k: align[k] for k in
                                                                              ("best_shift", "hit_argmax",
                                                                               "expected_shift", "blocked")},
                   "i4b_note": i4b_note,
                   "a0_1_automatic": {"kitti_peer_group_I4_median": i4["group_b"]["group_median"]["I4"],
                                      "coding": "pending (plan 3.4)"},
                   "label": "exploratory"}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        status = "completed"
    finally:
        manifest["extra"] = {"panels": len(list((run_dir / "panels").glob("*.png")))}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
