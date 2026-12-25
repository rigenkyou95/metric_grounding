"""motion0 step 1 (evaluation side, reads LiDAR and poses): inputs of the estimation stage and the labels (D-A38).

Writes two run directories: ``*_motion0_inputs`` (reference frames, cells without depth or group, true translation;
the dataset rotation in a separate file that only the diagnostic row may open) and ``*_motion0_labels`` (truth, groups,
static labels, errors of the control rows, reproduction check).

Usage (mg-ff3d): python scripts/run_motion0_export.py [--workers 4] [--suffix _prelim]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from metric_grounding.alpha0.common import consume, json_safe, read_csv, write_csv  # noqa: E402
from metric_grounding.data.ddad import load_lidar, scene_frames  # noqa: E402
from metric_grounding.eval import motion0 as m0  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun  # noqa: E402

CONFIG = "configs/experiments/motion0_v1.yaml"
A_ROWS = {"A": ("unidepth_v2_vitl_none", "f1"), "A_near": ("unidepth_v2_vitl_none", "near"),
          "A_unidepth_K": ("unidepth_v2_vitl_K", "f1"), "A_moge2": ("moge2_vitl_none", "f1")}


def seconds(ts: str) -> float:
    return dt.datetime.fromisoformat(re.sub(r"(\.\d{6})\d*Z$", r"\1+00:00", ts)).timestamp()


def ten_hz_scenes(rows, interval: float):
    by = defaultdict(list)
    for r in rows:
        if r["role"] == "development":
            by[r["scene"]].append(r)
    out = {}
    for s, v in by.items():
        v.sort(key=lambda r: int(r["time_rank"]))
        if abs(np.median(np.diff([seconds(r["timestamp"]) for r in v])) - interval) < 0.01:
            out[s] = v
    return out


def scene_job(job):
    C, sc, rows = job["cfg"], job["scene"], job["rows"]
    D, S = C["data"], C["static"]
    root = Path(job["ddad_root"]) / "ddad_train_val" / sc
    rec = {f.sample_idx: f for f in scene_frames(root)}
    by_rank = {int(r["time_rank"]): r for r in rows}
    fr = {k: rec[int(r["sample_idx"])] for k, r in by_rank.items()}
    trees, refs, cells, labels, hashes = {}, [], [], [], {}
    cand = 0
    for rank in range(int(D["ref_first_rank"]), max(by_rank) + 1, int(D["ref_step"])):
        cand += 1
        r, f = by_rank[rank], fr[rank]
        travel = float(np.linalg.norm(f.T_world_cam[:3, 3] - fr[rank - 30].T_world_cam[:3, 3]))
        if travel < float(D["min_travel_m"]):
            continue
        intr = {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}
        ref = {"scene": sc, "time_rank": rank, "sample_idx": int(r["sample_idx"]), "travel_m": travel, "trans": {}, "rot": {}}
        for o in D["past_offsets"]:
            T = np.linalg.inv(f.T_world_cam) @ fr[rank - o].T_world_cam      # past camera -> reference camera
            ref["trans"][o], ref["rot"][o] = T[:3, 3], T[:3, :3]
        name = f"{sc}/{int(r['sample_idx']):04d}.npz"
        gp = Path(job["gt"]) / name
        hashes[str(gp)] = sha256_file(gp)
        with np.load(gp) as z:
            idx, depth, shape = z["idx"], z["depth"].astype(np.float64), z["shape"]
        with np.load(Path(job["road"]) / name) as z:
            road = np.unpackbits(z["road_bits"], count=int(np.prod(z["shape"]))).astype(bool).reshape(z["shape"])
        rows_c, members = m0.cells_from_sparse(idx, depth, shape, road, intr["fx"], intr["cx"], int(D["cell_px"]),
                                               int(D["min_points"]), float(D["max_spread"]))
        keep = [(c, p, g) for c, p in zip(rows_c, members) if (g := m0.cell_group(c["z"], c["lateral"], D["groups"]))]
        pred, near = {}, {}
        for v, d in job["depth"].items():
            with np.load(Path(d) / name) as z:
                pred[v] = z["depth"].reshape(-1)[idx].astype(np.float64)
            near[v] = m0.oracle_near_scale(pred[v], depth, D["near_scale_range_m"])
        f1 = {v: job["f1"].get((v, int(r["sample_idx"])), float("nan")) for v in pred}
        # static labels: the cell's points in the reference LiDAR frame (z up) against four other sweeps
        W2L = np.linalg.inv(f.T_world_lidar)
        C2L = W2L @ f.T_world_cam
        hits = [{} for _ in keep]
        if keep:
            sel = np.concatenate([p for _, p, _ in keep])
            owner = np.repeat(np.arange(len(keep)), [len(p) for _, p, _ in keep])
            v_, u_ = np.divmod(idx[sel].astype(np.int64), int(shape[1]))
            P = m0.backproject(u_, v_, depth[sel], intr) @ C2L[:3, :3].T + C2L[:3, 3]
            for o in S["offsets"]:
                k = rank + o
                if k not in fr:
                    continue
                if k not in trees:
                    X = load_lidar(root / fr[k].lidar)
                    trees[k] = X @ fr[k].T_world_lidar[:3, :3].T + fr[k].T_world_lidar[:3, 3]
                L = trees[k] @ W2L[:3, :3].T + W2L[:3, 3]
                lo, hi = P.min(axis=0) - 2, P.max(axis=0) + 2
                L = L[((L >= lo) & (L <= hi)).all(axis=1)]
                h = m0.points_have_return(P, C2L[:3, 3], cKDTree(L), S["box_m"]) if len(L) else np.zeros(len(P), bool)
                share = np.bincount(owner, weights=h, minlength=len(keep)) / np.bincount(owner, minlength=len(keep))
                for i, s in enumerate(share):
                    hits[i][o] = bool(s > float(S["min_point_share"]))
        trees = {k: t for k, t in trees.items() if k >= rank - 20}
        for i, (c, p, g) in enumerate(keep):
            cells.append({"scene": sc, "sample_idx": ref["sample_idx"], "row": c["row"], "col": c["col"]})
            lab = {**cells[-1], "time_rank": rank, "group": g, "z": c["z"], "u": c["u"], "lateral": c["lateral"], "n": c["n"],
                   "travel_m": travel, "static": int(m0.is_static(hits[i], S["long_offsets"], int(S["min_hits"]))),
                   **{f"hit_{o}": ("" if o not in hits[i] else int(hits[i][o])) for o in S["offsets"]}}
            for n_, (v, k) in A_ROWS.items():
                lab[f"err_{n_}"] = m0.cell_error(pred[v][p], depth[p], f1[v] if k == "f1" else near[v])
            labels.append(lab)
        refs.append(ref)
    return sc, cand, refs, cells, labels, hashes


def reproduction(labels, C, tuning):
    """Compare the control row with the numbers of the task file (no static filter)."""
    sc = np.array([x["scene"] for x in labels])
    z, g = np.array([x["z"] for x in labels]), np.array([x["group"] for x in labels])
    tun = np.isin(sc, tuning)
    R, n = C["reproduction"], int(C["gate"]["min_cells_per_scene"])
    masks = {"all_80_200": (g == "main") | (g == "far_side"), "eval_main": (g == "main") & ~tun, "tuning_main": (g == "main") & tun}
    out = {}
    for k, m in masks.items():
        ea, en = (np.array([x[f] for x in labels])[m] for f in ("err_A", "err_A_near"))
        a, ns = m0.scene_stat(sc[m], ea, n)
        b, _ = m0.scene_stat(sc[m], en, n)
        t = R[k]
        out[k] = {"cells": int(m.sum()), "scenes": ns, "a_pct": 100 * a, "a_near_pct": 100 * b, "expected": t, "nan_a": int(np.isnan(ea).sum()),
                  "ok": bool(abs(m.sum() / t["cells"] - 1) < R["max_count_rel_diff"] and abs(100 * a - t["a"]) < R["max_error_diff_pp"]
                             and abs(100 * b - t["a_near"]) < R["max_error_diff_pp"])}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    C, paths = load_yaml(REPO / CONFIG), load_yaml(REPO / "configs" / "paths.yaml")
    I, out_root, inputs = {k: (v if isinstance(v, dict) else REPO / v) for k, v in C["inputs"].items()}, REPO / paths["outputs_root"], {}
    consume(I["frames"], ["frames.csv"], inputs)
    consume(I["signals"], ["signals_per_frame.csv"], inputs)
    for d in (I["gt"], I["road"], *(REPO / x for x in I["depth"].values())):
        consume(d, [], inputs)
    scenes = ten_hz_scenes(read_csv(I["frames"] / "frames.csv"), float(C["data"]["interval_s"]))
    E = C["data"]["expected"]
    n_frames = sum(len(v) for v in scenes.values())
    if (len(scenes), n_frames) != (E["scenes"], E["frames"]):
        raise SystemExit(f"{len(scenes)} scenes, {n_frames} frames; expected {E}")
    f1 = defaultdict(dict)
    for r in read_csv(I["signals"] / "signals_per_frame.csv"):
        if r["variant"] in I["depth"] and r["f1_s"] not in ("", "nan"):
            f1[r["scene"]][(r["variant"], int(r["sample_idx"]))] = float(r["f1_s"])
    jobs = [{"cfg": C, "scene": s, "rows": v, "ddad_root": paths["e3_ddad"]["ddad_root"], "gt": str(I["gt"]), "road": str(I["road"]),
             "depth": {k: str(REPO / x) for k, x in I["depth"].items()}, "f1": f1[s]} for s, v in scenes.items()]
    rc = {"stage": "motion0_export", "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG)}
    with StageRun(REPO, out_root, f"motion0_labels{a.suffix}", rc, inputs, int(C["seed"]), sys.argv) as run:
        refs, cells, labels, cand = [], [], [], 0
        with ProcessPoolExecutor(a.workers) as ex:
            for sc, n, rf, ce, la, h in ex.map(scene_job, jobs):
                refs, cells, labels, cand = refs + rf, cells + ce, labels + la, cand + n
                inputs.update(h)
                run.log.info("%s: %d refs, %d cells", sc, len(rf), len(ce))
        write_csv(run.dir / "labels.csv", labels)
        rep = reproduction(labels, C, C["data"]["tuning_scenes"])
        summ = {"candidates": cand, "refs": len(refs), "ref_scenes": len({r["scene"] for r in refs}), "reproduction": rep}
        (run.dir / "summary.json").write_text(json.dumps(json_safe(summ), indent=1), encoding="utf-8")
        run.log.info("%s", json.dumps(json_safe(summ), indent=1))
        run.extra |= summ
        with StageRun(REPO, out_root, f"motion0_inputs{a.suffix}", rc, {}, int(C["seed"]), sys.argv) as ir:
            fields = [c for o in C["data"]["past_offsets"] for c in (f"tx_{o}", f"ty_{o}", f"tz_{o}")]
            write_csv(ir.dir / "refs.csv", [{k: r[k] for k in ("scene", "time_rank", "sample_idx")} for r in refs])
            write_csv(ir.dir / "cells.csv", sorted(cells, key=lambda c: (c["scene"], c["sample_idx"], c["row"], c["col"])))
            write_csv(ir.dir / "oracle_translation.csv", [
                {"scene": r["scene"], "sample_idx": r["sample_idx"],
                 **dict(zip(fields, [repr(float(x)) for o in C["data"]["past_offsets"] for x in r["trans"][o]]))} for r in refs])
            np.savez(ir.dir / "oracle_rotation.npz", scene=np.array([r["scene"] for r in refs]),
                     sample_idx=np.array([r["sample_idx"] for r in refs]), offsets=np.array(C["data"]["past_offsets"]),
                     R_ref_past=np.stack([np.stack([r["rot"][o] for o in C["data"]["past_offsets"]]) for r in refs]))
            ir.extra["files_sha256"] = {f: sha256_file(ir.dir / f) for f in ("refs.csv", "cells.csv", "oracle_translation.csv",
                                                                             "oracle_rotation.npz")}
        run.extra["inputs_run"] = ir.dir.name
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
