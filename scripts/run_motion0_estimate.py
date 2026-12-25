"""motion0 step 2 (estimation, under the GT guard): rotation from the images, depth of the listed cells by plane sweep.

Reads the images, ``frames.csv`` (paths, intrinsics) and the ``*_motion0_inputs`` run (cells without depth or group, true
translation). LiDAR, poses, labels and every other run under outputs/ cannot be opened; the dataset rotation file of the
inputs run is refused too, except with ``--dataset-rotation`` (diagnostic row ``oracle_pose_3s`` only).

``--scenes evaluation`` needs the committed pre-registration and a clean tree and uses only the frozen ``selected``
setting. ``--scenes tuning`` runs every rotation mode and window size of the tuning grid.

Usage (mg-ff3d):
  python scripts/run_motion0_estimate.py --inputs outputs/<run>_motion0_inputs --scenes tuning [--dataset-rotation]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from metric_grounding.alpha0.common import consume, read_csv, write_csv  # noqa: E402
from metric_grounding.data.zp_guard import zp_guard_lists  # noqa: E402
from metric_grounding.geometry import motion_rotation as mr  # noqa: E402
from metric_grounding.geometry import motion_sweep as ms  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402

CONFIG = "configs/experiments/motion0_v1.yaml"
PREREG = "docs/motion/motion0_preregistration.md"


def read_gray(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.frombuffer(Path(p).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)      # read_bytes: seen by the guard
    if im is None:
        raise RuntimeError(f"cannot decode {p}")
    return im


def as_u8(im: np.ndarray) -> np.ndarray:
    return im if im.dtype == np.uint8 else np.clip(im, 0, 255).astype(np.uint8)


def track_window(get: Callable[[int], np.ndarray], rank: int, C: Mapping, device: str = "cpu") -> Dict[int, tuple]:
    """Tracks from the reference frame ``rank`` back to every past offset: {offset: (p_ref, p_past)}."""
    K = C["tracks"]
    offsets = sorted(int(o) for o in C["data"]["past_offsets"])
    ref = as_u8(get(rank))
    p0 = mr.detect_corners(ref, K["grid"], int(K["per_bucket"]), float(K["quality"]), int(K["block"]))
    q, prev, out = p0.copy(), ref, {}
    for o in range(1, offsets[-1] + 1):
        cur = as_u8(get(rank - o))
        q, ok = mr.lk_step(prev, cur, q, int(K["lk_window"]), int(K["lk_levels"]), float(K["fb_max_px"]))
        p0, q, prev = p0[ok], q[ok], cur
        if o in offsets:
            pos, good, _ = mr.align_to_reference(ref, cur, p0.astype(np.float64), q, int(K["align_half"]), int(K["align_iters"]),
                                                 float(K["align_min_zncc"]), float(K["align_max_shift_px"]), mr.local_scale(p0, q), device)
            out[o] = (p0[good].astype(np.float64), pos[good])
    return out


def window_rotations(tracks: Mapping[int, tuple], trans: Mapping[int, np.ndarray], intr: Mapping[str, float], mode: str, C: Mapping,
                     seed: int = 0) -> Dict[int, dict]:
    """Rotation of every past frame, each started from the ray alignment and from the previous one extrapolated."""
    out, last = {}, None
    for o in sorted(tracks):
        init = None
        if last is not None:                                    # constant turn rate: the chord direction turns by half the angle
            R0, c0, o0 = last
            v = Rotation.from_matrix(R0).as_rotvec()
            init = (Rotation.from_rotvec(v * o / o0).as_matrix(), Rotation.from_rotvec(v * (o / o0 - 1) / 2).as_matrix() @ c0)
        L = C["rotation"]
        r = mr.estimate_rotation(*tracks[o], intr, trans[o], mode, float(L["loss_scale_px"]), float(L["inlier_px"]), int(L["min_tracks"]),
                                 init, seed + o)
        out[o] = r
        if r["R"] is not None:
            last = (r["R"], r["c"], o)
    return out


def sweep_window(get: Callable[[int], np.ndarray], rank: int, centers: np.ndarray, window: int, intr: Mapping[str, float],
                 motion: Mapping[int, tuple], C: Mapping, device: str, rows: Optional[Mapping[str, Sequence[int]]] = None) -> dict:
    """Plane sweep of the cells of one reference frame. ``motion``: {offset: (R or None, c)}."""
    S, offsets = C["sweep"], sorted(motion)
    rows = {k: v for k, v in (rows or C["rows"]).items()}
    usable = [motion[o][0] is not None for o in offsets]
    if not any(usable):
        nan = np.full(len(centers), np.nan)
        return {f"{r}|{m}": {"z": nan, "zncc": np.full(len(centers), -1.0), "second_ratio": nan} for r in rows for m in ("mean", "median")}
    R = np.stack([np.eye(3) if motion[o][0] is None else motion[o][0] for o in offsets])
    c = np.stack([np.zeros(3) if motion[o][0] is None else motion[o][1] for o in offsets])
    far = max(i for i, u in enumerate(usable) if u)
    ten = lambda im: torch.from_numpy(np.asarray(im, dtype=np.float32)).to(device)      # noqa: E731
    return ms.sweep_cells(ten(get(rank)), torch.stack([ten(get(rank - o)) for o in offsets]), centers, window, intr, R, c,
                          ms.group_rows(rows, offsets), S["z_range_m"], float(S["step_px"]), float(S["min_valid_share"]),
                          float(S["second_peak_gap_px"]), far, usable=usable)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--scenes", required=True, choices=("tuning", "evaluation"))
    ap.add_argument("--dataset-rotation", action="store_true", help="diagnostic row oracle_pose_3s only")
    ap.add_argument("--only", nargs="*", help="subset of the tuning scenes (smoke)")
    ap.add_argument("--max-refs", type=int)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    if a.scenes == "evaluation":
        check_preregistration(REPO, REPO / PREREG, REPO / CONFIG)
        if a.only or a.max_refs or a.suffix:
            raise SystemExit("the evaluation run takes no subset")
    C, paths, inputs = load_yaml(REPO / CONFIG), load_yaml(REPO / "configs" / "paths.yaml"), {}
    sel, out_root = C["selected"], REPO / paths["outputs_root"]
    if a.scenes == "evaluation" and not sel:
        raise SystemExit("no selected setting in the config")
    idir, fdir = Path(a.inputs).resolve(), REPO / C["inputs"]["frames"]
    files = ["refs.csv", "cells.csv", "oracle_translation.csv"] + (["oracle_rotation.npz"] if a.dataset_rotation else [])
    im = consume(idir, files, inputs)
    if any(im["extra"]["files_sha256"][f] != inputs[str(idir / f)] for f in files):
        raise SystemExit("inputs run changed")
    consume(fdir, ["frames.csv"], inputs)
    use_sel = a.scenes == "evaluation" or (a.dataset_rotation and sel)
    windows = [int(sel["window_px"])] if use_sel else [int(w) for w in C["tuning"]["window_px"]]
    modes = ["pose"] if a.dataset_rotation else ([sel["rotation"]] if use_sel else list(C["tuning"]["rotation"]))
    rows = {"oracle_pose_3s": C["rows"]["oracle_t_3s"]} if a.dataset_rotation else C["rows"]
    offsets = [int(o) for o in C["data"]["past_offsets"]]
    tuning = set(C["data"]["tuning_scenes"])
    rc = {"stage": "motion0_estimate", "scenes": a.scenes, "modes": modes, "windows": windows, "config_file": CONFIG,
          "config_sha256": sha256_file(REPO / CONFIG), "inputs_run": str(idir), "subset": a.only, "max_refs": a.max_refs}
    name = f"motion0_est_{a.scenes}{'_pose' if a.dataset_rotation else ''}{a.suffix}"
    device = "cuda"
    with StageRun(REPO, out_root, name, rc, inputs, int(C["seed"]), sys.argv) as run:
        (run.dir / "cells").mkdir()
        dirs, fs = zp_guard_lists(paths, out_root, [fdir, idir, run.dir])
        if not a.dataset_rotation:
            fs.append(str(idir / "oracle_rotation.npz"))
        guard = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=fs)
        gpu_s, rot_rows = 0.0, []
        with guard:
            frames = defaultdict(dict)
            for r in read_csv(fdir / "frames.csv"):
                frames[r["scene"]][int(r["time_rank"])] = r
            refs, cells = defaultdict(list), defaultdict(list)
            for r in read_csv(idir / "refs.csv"):
                if (r["scene"] in tuning) == (a.scenes == "tuning") and (not a.only or r["scene"] in a.only):
                    refs[r["scene"]].append(r)
            for r in read_csv(idir / "cells.csv"):
                cells[(r["scene"], r["sample_idx"])].append(r)
            trans = {(r["scene"], r["sample_idx"]): {o: np.array([float(r[f"t{x}_{o}"]) for x in "xyz"]) for o in offsets}
                     for r in read_csv(idir / "oracle_translation.csv")}
            rot = {}
            if a.dataset_rotation:
                with np.load(idir / "oracle_rotation.npz") as z:
                    rot = {(str(s), str(i)): dict(zip(z["offsets"].tolist(), R)) for s, i, R in zip(z["scene"], z["sample_idx"], z["R_ref_past"])}
            root = Path(paths["e3_ddad"]["ddad_root"])
            for sc, rs in refs.items():
                t0 = time.perf_counter()
                rs = rs[: a.max_refs]
                last = max(int(r["time_rank"]) for r in rs)                    # nothing after the last reference frame is read
                ranks = range(min(int(r["time_rank"]) for r in rs) - max(offsets), last + 1)
                with ThreadPoolExecutor(6) as ex:
                    imgs = dict(zip(ranks, ex.map(lambda k: read_gray(root / frames[sc][k]["image"]), ranks)))
                res = defaultdict(list)
                for r in rs:
                    rank, key = int(r["time_rank"]), (sc, r["sample_idx"])
                    F0 = frames[sc][rank]
                    intr = {k: float(F0[k]) for k in ("fx", "fy", "cx", "cy")}

                    def get(k, rank=rank):
                        if k > rank:
                            raise RuntimeError("frame after the reference frame requested")
                        return imgs[k]

                    cl = cells[key]
                    if not cl:
                        continue
                    centers = ms.cell_centers(cl, int(C["data"]["cell_px"]))
                    for f in ("scene", "sample_idx", "row", "col"):
                        res[f] += [c[f] for c in cl]
                    tracks = {} if a.dataset_rotation else track_window(get, rank, C, device)
                    for mode in modes:
                        if mode == "pose":
                            motion = {o: (rot[key][o], trans[key][o]) for o in offsets}
                            half = float("nan")
                        else:
                            est = window_rotations(tracks, trans[key], intr, mode, C, int(C["seed"]))
                            motion = {o: (est[o]["R"], est[o]["c"]) for o in offsets}
                            half = est[offsets[-1]]["half_diff_deg"]
                            for o in offsets:
                                e = est[o]
                                rot_rows.append({"scene": sc, "sample_idx": r["sample_idx"], "time_rank": rank, "mode": mode, "offset": o,
                                                 "tracks": e["tracks"], "inlier_rate": e["inlier_rate"], "half_diff_deg": e["half_diff_deg"],
                                                 **{f"r{i}{j}": ("" if e["R"] is None else repr(float(e["R"][i, j]))) for i in range(3) for j in range(3)},
                                                 **{f"c{x}": ("" if e["c"] is None else repr(float(e["c"][i]))) for i, x in enumerate("xyz")}})
                        for w in windows:
                            torch.cuda.synchronize()
                            t1 = time.perf_counter()
                            out = sweep_window(get, rank, centers, w, intr, motion, C, device, rows)
                            torch.cuda.synchronize()
                            gpu_s += time.perf_counter() - t1
                            for k, v in out.items():
                                for f, x in v.items():
                                    res[f"{mode}|w{w}|{k}|{f}"].append(x)
                            Rf, cf = motion[offsets[-1]]
                            for k in [k for k in out if k.startswith(("oracle_t_3s", "oracle_pose_3s"))]:
                                res[f"{mode}|w{w}|{k}|pred_rel_err"].append(
                                    np.full(len(cl), np.nan) if Rf is None else ms.predicted_rel_error(out[k]["z"], centers, Rf, cf, intr, half))
                np.savez_compressed(run.dir / "cells" / f"{sc}.npz",
                                    **{k: (np.array(v) if isinstance(v[0], str) else np.concatenate(v)) for k, v in res.items()})
                run.log.info("%s: %d refs, %d cells, %.1f s (GPU sweep so far %.1f min)", sc, len(rs), len(res["scene"]),
                             time.perf_counter() - t0, gpu_s / 60)
            if rot_rows:
                write_csv(run.dir / "rotations.csv", rot_rows)
        run.extra |= {"gpu_sweep_seconds": round(gpu_s, 1), "gt_guard": {"blocked": guard.blocked, "forbidden_dirs": len(dirs)}}
        run.digest("cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
