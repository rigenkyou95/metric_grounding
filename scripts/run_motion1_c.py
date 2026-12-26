"""motion1 row C (estimation, under the GT guard): travelled distance from the images, then the motion0 plane sweep.

Tracks, rotations, directions and the sweep are those of motion0 (``rot5``, 24 px, mean); only the lengths differ: S1
(near depth x road scale) and S2 (road plane), see ``geometry/motion_length.py``. The true translation and rotation of
the motion0 inputs run are on the forbidden list. Lengths use h_eff = alpha * h_calib.

Every window is swept whether or not S1 and S2 agree; the 10 % rule is applied from ``windows.csv`` in the evaluation, so
that ``C_no_check`` needs no second sweep.

Usage (mg-ff3d): python scripts/run_motion1_c.py --scenes tuning|evaluation [--only 000080] [--max-refs 2] [--suffix _prelim]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from run_motion0_estimate import as_u8, read_gray, sweep_window, track_window, window_rotations  # noqa: E402

from metric_grounding.alpha0.common import consume, eval_imported, read_csv, write_csv  # noqa: E402
from metric_grounding.data.zp_guard import zp_guard_lists  # noqa: E402
from metric_grounding.geometry import motion_length as ml  # noqa: E402
from metric_grounding.geometry import motion_rotation as mr  # noqa: E402
from metric_grounding.geometry import motion_sweep as ms  # noqa: E402
from metric_grounding.geometry.plane import normal_from_pitch_roll  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402

CONFIG = "configs/experiments/motion1_v1.yaml"
PREREG = "docs/motion/motion1_preregistration.md"


def load_configs():
    C = load_yaml(REPO / CONFIG)
    if sha256_file(REPO / C["motion0"]["config"]) != C["motion0"]["config_sha256"]:
        raise SystemExit("motion0 config changed")
    return C, load_yaml(REPO / C["motion0"]["config"])


def load_road(run: Path, sc: str, sid: str) -> np.ndarray:
    with np.load(run / sc / f"{int(sid):04d}.npz") as z:
        h, w = (int(x) for x in z["shape"])
        return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def road_tracks(get, rank: int, road: np.ndarray, F: dict, intr: dict, C: dict, K: dict, device: str):
    """Tracks of road corners (selected on the calibrated plane) over one segment, aligned directly with frame ``rank``."""
    S = C["s2"]
    ref = as_u8(get(rank))
    p0 = mr.detect_corners(ref, S["grid"], int(S["per_bucket"]), float(S["quality"]), int(K["block"]))
    z = ml.plane_depth(p0, intr, F["pitch"], F["roll"], F["h"])
    p0 = p0[road[p0[:, 1].astype(int), p0[:, 0].astype(int)] & (z >= S["z_range_m"][0]) & (z <= S["z_range_m"][1])]
    q, prev = p0.copy(), ref
    for o in range(1, int(S["segment"]) + 1):
        cur = as_u8(get(rank - o))
        q, ok = mr.lk_step(prev, cur, q, int(K["lk_window"]), int(K["lk_levels"]), float(K["fb_max_px"]))
        p0, q, prev = p0[ok], q[ok], cur
    if len(p0) < 3:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pos, good, _ = mr.align_to_reference(ref, prev, p0.astype(np.float64), q, int(K["align_half"]), int(K["align_iters"]),
                                         float(K["align_min_zncc"]), float(K["align_max_shift_px"]), mr.local_scale(p0, q), device)
    return p0[good].astype(np.float64), pos[good]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", required=True, choices=("tuning", "evaluation"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-refs", type=int)
    ap.add_argument("--no-sweep", action="store_true", help="lengths only (smoke)")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    final = a.scenes == "evaluation"
    if final:
        check_preregistration(REPO, REPO / PREREG, REPO / CONFIG)
        if a.only or a.max_refs or a.suffix or a.no_sweep:
            raise SystemExit("the evaluation run takes no subset")
    (C, C0), paths, inputs = load_configs(), load_yaml(REPO / "configs" / "paths.yaml"), {}
    sel, K, L_, alpha = C["selected"], C0["tracks"], C0["rotation"], float(C["height"]["alpha"])
    if final and not sel:
        raise SystemExit("no selected setting in the config")
    sources = [sel["source"]] if final else list(C["tuning"]["source"])
    out_root, I0 = REPO / paths["outputs_root"], C0["inputs"]
    idir, fdir, sdir, mdir = REPO / C["motion0"]["inputs"], REPO / I0["frames"], REPO / I0["signals"], REPO / I0["road"]
    ddir = REPO / I0["depth"][C["road_scale"]["variant"]]
    im = consume(idir, ["refs.csv", "cells.csv"], inputs)
    if any(im["extra"]["files_sha256"][f] != inputs[str(idir / f)] for f in ("refs.csv", "cells.csv")):
        raise SystemExit("inputs run changed")
    consume(fdir, ["frames.csv"], inputs)
    consume(sdir, ["signals_per_frame.csv"], inputs)
    for d in (mdir, ddir):
        consume(d, [], inputs)
    rows = {k: [int(o) for o in v] for k, v in C["rows"].items()}
    seg, tuning, win = int(C["s2"]["segment"]), set(C0["data"]["tuning_scenes"]), int(C0["selected"]["window_px"])
    if any(v != list(range(seg, v[-1] + 1, seg)) for v in rows.values()):
        raise SystemExit("rows must be multiples of the segment")
    rc = {"stage": "motion1_c", "scenes": a.scenes, "sources": sources, "alpha": alpha, "config_file": CONFIG,
          "config_sha256": sha256_file(REPO / CONFIG), "inputs_run": str(idir), "subset": a.only, "max_refs": a.max_refs}
    device = "cuda"
    with StageRun(REPO, out_root, f"motion1_c_{a.scenes}{a.suffix}", rc, inputs, int(C["seed"]), sys.argv) as run:
        (run.dir / "cells").mkdir()
        dirs, fs = zp_guard_lists(paths, out_root, [fdir, sdir, mdir, ddir, idir, run.dir])
        fs += [str(idir / "oracle_rotation.npz"), str(idir / "oracle_translation.csv")]
        guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=fs)
        gpu_s, wrows, srows, rrows = 0.0, [], [], []
        with guard:
            frames, f1 = defaultdict(dict), defaultdict(dict)
            for r in read_csv(fdir / "frames.csv"):
                frames[r["scene"]][int(r["time_rank"])] = r
            for r in read_csv(sdir / "signals_per_frame.csv"):
                if r["variant"] == C["road_scale"]["variant"] and r["f1_valid"] == "1":
                    f1[r["scene"]][int(r["time_rank"])] = float(r["f1_s"])
            refs, cells = defaultdict(list), defaultdict(list)
            for r in read_csv(idir / "refs.csv"):
                if (r["scene"] in tuning) == (not final) and (not a.only or r["scene"] in a.only):
                    refs[r["scene"]].append(r)
            for r in read_csv(idir / "cells.csv"):
                cells[(r["scene"], r["sample_idx"])].append(r)
            root = Path(paths["e3_ddad"]["ddad_root"])
            for sc, rs in refs.items():
                t0, rs = time.perf_counter(), rs[: a.max_refs]
                last = max(int(r["time_rank"]) for r in rs)                    # nothing after the last reference frame is read
                ranks = range(min(int(r["time_rank"]) for r in rs) - 30, last + 1)
                with ThreadPoolExecutor(6) as ex:
                    imgs = dict(zip(ranks, ex.map(lambda k: read_gray(root / frames[sc][k]["image"]), ranks)))
                segs, res = {}, defaultdict(list)

                def getter(top):
                    def get(k):
                        if k > top:
                            raise RuntimeError("frame after the reference frame requested")
                        return imgs[k]
                    return get

                def calib(k):
                    F = frames[sc][k]
                    return ({x: float(F[x]) for x in ("fx", "fy", "cx", "cy")},
                            {"h": float(F["cam_height_m"]), "pitch": np.radians(float(F["cam_pitch_deg"])), "roll": np.radians(float(F["cam_roll_deg"]))})

                def segment(k):
                    """Motion of the 0.5 s that end at frame ``k``; shared by the reference frames that contain it."""
                    if k not in segs:
                        intr, F = calib(k)
                        C5 = C0 | {"data": C0["data"] | {"past_offsets": [seg]}}
                        e = window_rotations(track_window(getter(k), k, C5, device), {seg: np.array([0.0, 0.0, 1.0])}, intr, "rot5", C5, int(C0["seed"]))[seg]
                        out = {"R": e["R"], "c": e["c"], "ratio": float("nan"), "points": 0, "inliers": 0, "normal_diff_deg": float("nan"), "reason": "rotation"}
                        if e["R"] is not None:
                            S = C["s2"]
                            pr, pp = road_tracks(getter(k), k, load_road(mdir, sc, frames[sc][k]["sample_idx"]), F, intr, C, K, device)
                            out |= ml.segment_road_ratio(pr, pp, intr, e["R"], e["c"], normal_from_pitch_roll(F["pitch"], F["roll"]), float(L_["inlier_px"]),
                                                         int(S["min_points"]), int(S["lmeds_samples"]), float(S["max_normal_diff_deg"]), int(C["seed"]), f"{sc}/{k}")
                        segs[k] = out
                        srows.append({"scene": sc, "end_rank": k, **{x: out[x] for x in ("ratio", "points", "inliers", "normal_diff_deg", "reason")}})
                    return segs[k]

                for r in rs:
                    rank, key = int(r["time_rank"]), (sc, r["sample_idx"])
                    intr, F = calib(rank)
                    get, cl = getter(rank), cells[key]
                    if not cl:
                        continue
                    tracks = track_window(get, rank, C0, device)
                    unit = {o: np.array([0.0, 0.0, 1.0]) for o in tracks}                       # only the length (1) is used by rot5
                    est = window_rotations(tracks, unit, intr, "rot5", C0, int(C0["seed"]))
                    for o, e in est.items():
                        rrows.append({"scene": sc, "sample_idx": r["sample_idx"], "offset": o, "tracks": e["tracks"],
                                      **{f"r{i}{j}": ("" if e["R"] is None else repr(float(e["R"][i, j]))) for i in range(3) for j in range(3)},
                                      **{f"c{x}": ("" if e["c"] is None else repr(float(e["c"][i]))) for i, x in enumerate("xyz")}})
                    with np.load(ddir / sc / f"{int(r['sample_idx']):04d}.npz") as z:
                        depth = z["depth"].astype(np.float64)
                    S, all_off = C["s1"], sorted({o for v in rows.values() for o in v})
                    raw = {}                                                                    # S1 with road scale 1
                    for o in all_off:
                        e, (pr, pp) = est[o], tracks[o]
                        raw[o] = (float("nan"), 0, np.nan) if e["R"] is None else (pr, pp, e)
                    centers = ms.cell_centers(cl, int(C0["data"]["cell_px"]))
                    for f in ("scene", "sample_idx", "row", "col"):
                        res[f] += [x[f] for x in cl]
                    for name, off in rows.items():
                        s = ml.causal_median(list(f1[sc]), list(f1[sc].values()), rank, off[-1], float(C["road_scale"]["min_valid_share"]))
                        l1, n1 = [], []
                        for o in off:
                            if est[o]["R"] is None or not np.isfinite(s):
                                l1.append(float("nan")), n1.append(0)
                                continue
                            pr, pp, e = raw[o]
                            zr = depth[np.rint(pr[:, 1]).astype(int), np.rint(pr[:, 0]).astype(int)] * s * alpha
                            v, n = ml.near_length(pr, pp, zr, intr, e["R"], e["c"], S["z_range_m"], float(L_["inlier_px"]), float(S["match_sigma_px"]),
                                                  float(S["max_rel_error"]), int(S["min_tracks"]))
                            l1.append(v), n1.append(n)
                        ch = ml.chain_segments([segment(rank - o + seg) for o in off], int(C["s2"]["max_filled"][name]))
                        l2 = [float("nan")] * len(off) if ch is None else [x * F["h"] * alpha for x in ch]
                        nmin = int(C["lengths"]["min_offsets"])
                        s1, s2 = ml.fit_lengths(off, l1, nmin), ml.fit_lengths(off, l2, nmin)
                        w = {"scene": sc, "sample_idx": r["sample_idx"], "time_rank": rank, "row": name, "f1_median": s, "h_cal": F["h"],
                             "check": ml.check_value(s1, s2), "s1_tracks_min": min(n1)}
                        for o, x, y in zip(off, l1, l2):
                            w |= {f"raw_S1_{o}": x, f"raw_S2_{o}": y}
                        for src in sources:
                            Ls = ml.combine(s1, s2, src)
                            w |= {f"{src}_{o}": ("" if Ls is None else float(x)) for o, x in zip(off, off if Ls is None else Ls)}
                            if a.no_sweep:
                                continue
                            motion = {o: (None, None) if Ls is None or est[o]["R"] is None else (est[o]["R"], est[o]["c"] * x)
                                      for o, x in zip(off, off if Ls is None else Ls)}
                            torch.cuda.synchronize()
                            t1 = time.perf_counter()
                            out = sweep_window(get, rank, centers, win, intr, motion, C0, device, {name: off})[f"{name}|mean"]
                            torch.cuda.synchronize()
                            gpu_s += time.perf_counter() - t1
                            for f in ("z", "zncc"):
                                res[f"{src}|{name}|{f}"].append(out[f])
                        wrows.append(w)
                np.savez_compressed(run.dir / "cells" / f"{sc}.npz",
                                    **{k: (np.array(v) if isinstance(v[0], str) else np.concatenate(v)) for k, v in res.items()})
                run.log.info("%s: %d refs, %d cells, %.1f s (GPU sweep so far %.1f min)", sc, len(rs), len(res["scene"]), time.perf_counter() - t0, gpu_s / 60)
            fields = list(dict.fromkeys(k for w in wrows for k in w))
            write_csv(run.dir / "windows.csv", wrows, fields)
            write_csv(run.dir / "segments.csv", srows)
            write_csv(run.dir / "rotations.csv", rrows)
        if guard.blocked or eval_imported():
            raise RuntimeError(f"guard: {guard.blocked[:3]}, evaluation code imported: {eval_imported()}")
        run.extra |= {"gpu_sweep_seconds": round(gpu_s, 1), "gt_guard": {"blocked": guard.blocked, "forbidden_dirs": len(dirs)},
                      "files_sha256": {f: sha256_file(run.dir / f) for f in ("windows.csv", "segments.csv", "rotations.csv")}}
        run.digest("cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
