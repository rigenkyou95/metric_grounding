"""M0-b method stage: FM polar profiles and token strips of one rig (plan docs/m/m0_plan.md v2, Section 4; CPU, GT guard).

Reads the cached FM depth / confidence / tokens and the F1 road planes of alpha'-0. Every scene is processed in a worker
under the GT guard: LiDAR, poses, annotations and every other run under outputs/ (labels included) cannot be opened.
Needs the committed pre-registration and a clean working tree.

Output: outputs/<time>_m0_profiles_<rig>/ profiles/<scene>.npz (per-bin arrays of the sampled frames),
strips/<scene>.npy (fp16 token strips of the probe's fit frames).

Usage (mg-ff3d): python scripts/run_m0_profiles.py --rig kitti|ddad|av2 [--workers 6]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0.common import read_csv  # noqa: E402
from metric_grounding.data.alpha0_guard import alpha0_guard_lists  # noqa: E402
from metric_grounding.geometry.polar_profile import PixelSupport, Sector  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun, check_file, pinned_run  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402
from metric_grounding.verify import m0_method as mm  # noqa: E402

CONFIG = "configs/experiments/m0_v1.yaml"
PREREG = "docs/m/m0_preregistration.md"
_GUARD = None


def init_guard(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def guard_state():
    return list(_GUARD.blocked), any(m.startswith("metric_grounding.eval") for m in sys.modules)


def work(job):
    M, g = job["cfg"], job["group"]
    sec = Sector(**M["sector"])
    lo = Sector(**{**M["sector"], "h_min_m": float(M["sensitivity_h_min_m"])})
    sup, patch = PixelSupport(**M["method"]["pixel_support"]), int(M["method"]["patch_px"])
    mp_, tp = Path(job["cache"]) / "maps" / f"{g}.npz", Path(job["cache"]) / "tokens" / f"{g}.npy"
    hashes = {}
    check_file(mp_, job["maps_sha256"], hashes)
    maps, tok = mm.open_maps(mp_), np.load(tp, mmap_mode="r")
    if len(tok) != len(maps["frame"]):
        raise RuntimeError(f"{g}: tokens and maps differ in length")
    idx = mm.sample_frames(len(maps["frame"]), int(M["frames"]["max_per_scene"]))
    out = {}
    for i in idx:
        r = mm.frame_bins(maps["depth_z"][i], maps["conf"][i], mm.intr_dict(maps["intr_in"][i]),
                          mm.plane_row(job["rows"][maps["frame"][i]]), sec, lo, sup)
        for k, v in r.items():
            out.setdefault(k, []).append(v)
    fit = mm.sample_frames(len(idx), int(M["probe"]["fit_frames_per_scene"]))
    strips = np.stack([mm.frame_strips(np.asarray(tok[idx[k]]), mm.intr_dict(maps["intr_in"][idx[k]]), sec, patch)
                       for k in fit])
    P = {k: np.stack(v) for k, v in out.items()}
    filled = {}
    for k in ("conf", "grad"):                             # bins without a valid pixel: the median bin of the frame
        bad = ~np.isfinite(P[k])
        filled[k] = int(bad.sum())
        P[k] = np.where(bad, np.nanmedian(P[k], axis=1, keepdims=True), P[k])
    np.savez(Path(job["run_dir"]) / "profiles" / f"{g}.npz", frame=np.array([maps["frame"][i] for i in idx]),
             fit_rows=np.array(fit), intr=maps["intr_in"][idx], **P)
    np.save(Path(job["run_dir"]) / "strips" / f"{g}.npy", strips)
    st = tp.stat()
    return g, [maps["frame"][i] for i in idx], hashes, {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}, filled, *guard_state()


def main(argv=None, repo: Path = REPO) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", required=True, choices=("kitti", "ddad", "av2"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    sha = check_preregistration(repo, repo / PREREG, repo / CONFIG)
    M, paths, inputs = load_yaml(repo / CONFIG), load_yaml(repo / "configs" / "paths.yaml"), {}
    I, out_root = M["inputs"], repo / paths["outputs_root"]
    cache, feats = pinned_run(repo, I["cache"][a.rig], inputs), pinned_run(repo, I["features"][a.rig], inputs)
    check_file(feats / "features_per_frame.csv", I["features"][a.rig]["csv_sha256"], inputs)
    maps_sha = {Path(k).stem: v for k, v in json.loads((feats / "input_sha256.json").read_text(encoding="utf-8")).items()
                if Path(k).parent == cache / "maps"}       # the depth maps the F1 planes were fitted on
    rows = {}
    for r in read_csv(feats / "features_per_frame.csv"):
        rows.setdefault(r["group"], {})[r["frame"]] = {k: r[k] for k in ("plane_nx", "plane_ny", "plane_nz", "plane_c",
                                                                         "h_cal", "f1_valid")}
    rc = {"stage": "m0_profiles", "rig": a.rig, "config_file": CONFIG, "config_sha256": sha, "cache_run": str(cache),
          "features_run": str(feats), "groups": list(rows)}
    with StageRun(repo, out_root, f"m0_profiles_{a.rig}", rc, inputs, int(M["seed"]), sys.argv) as run:
        for d in ("profiles", "strips"):
            (run.dir / d).mkdir()
        dirs, files = alpha0_guard_lists(paths, out_root, [run.dir, cache, feats])
        jobs = [{"group": g, "rows": rows[g], "cache": str(cache), "maps_sha256": maps_sha[g], "cfg": M,
                 "run_dir": str(run.dir)} for g in rows]
        frames, tokens, blocked, leaked = [], {}, [], False
        fill = {"conf": 0, "grad": 0}
        with ProcessPoolExecutor(a.workers, initializer=init_guard, initargs=(dirs, files)) as ex:
            for g, fr, h, tk, fl, bl, ev in ex.map(work, jobs):
                frames += [f"{g}/{x}" for x in fr]
                inputs.update(h)
                tokens[g], blocked, leaked = tk, blocked + bl, leaked or ev
                fill = {k: fill[k] + fl[k] for k in fill}
                run.log.info("%s done (%d frames, %d in all)", g, len(fr), len(frames))
        run.extra |= {"frames": len(frames), "frames_sha256": sha256_lines(frames), "token_files": tokens,
                      "bins_filled": fill, "gt_guard": {"blocked": blocked, "eval_imported": leaked}}
        if blocked or leaked:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval={leaked}")
        run.digest("profiles")
        run.digest("strips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
