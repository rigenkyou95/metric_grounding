"""motion1 rows D (estimation, under the GT guard): an existing multi-view model on the same past frames.

View 0 is the reference frame, then the past frames, newest first. Input: resize + centre crop to 518 x 336
(``geometry/zp_crop.py``, as Zp). For every view of one forward pass the depth goes back onto the canvas of the original
image, the road plane is fitted there with the original road mask and intrinsics (same rule and seed as f1_s), and the
road scale of the window is the median over its views. Only the depth of the reference view is stored; the scale is applied
in the evaluation.

``--trial``: the scenes and limits of ``d.trial`` (peak reserved GPU memory, seconds per window); writes ``trial.json``.

Usage (mg-ff3d): python scripts/run_motion1_d.py --model mapanything|pi3 --scenes tuning|evaluation [--trial] [--suffix _prelim]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict, deque  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metric_grounding.alpha0.common import consume, eval_imported, read_csv, write_csv  # noqa: E402
from metric_grounding.data.zp_guard import zp_guard_lists  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.geometry.fm_road_scale import estimate_fm_plane_scale  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402

CONFIG = "configs/experiments/motion1_v1.yaml"
PREREG = "docs/motion/motion1_preregistration.md"
_GUARD = None


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def view_scales(depth: np.ndarray, geo: tuple, views: list, plane: dict):
    """Road scale (calibrated height, alpha = 1) of every view of one forward pass."""
    g, out = zc.CropGeometry(*geo), []
    for d, v in zip(depth, views):
        with np.load(v["mask"]) as z:
            h, w = (int(x) for x in z["shape"])
            road = np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)
        if (h, w) != (g.h, g.w):
            raise RuntimeError(f"{v['mask']}: mask size")
        r = estimate_fm_plane_scale(zc.to_canvas(d, g), road, v["K"], v["h"], int(plane["min_road_pixels"]), int(plane["samples"]),
                                    int(plane["seed"]), v["id"], stride=int(plane["stride"]))
        out.append({"valid": int(r["valid"]), "s": float(r.get("s", float("nan"))), "reason": r.get("reason", "")})
    return out, (list(_GUARD.blocked) if _GUARD else [])


def window_scale(scales: list, min_share: float = 0.5) -> float:
    """Median road scale over the views of one forward pass; NaN if fewer than half of the views have one."""
    v = [x["s"] for x in scales if x["valid"]]
    return float(np.median(v)) if v and len(v) >= min_share * len(scales) else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=("mapanything", "pi3"))
    ap.add_argument("--scenes", required=True, choices=("tuning", "evaluation"))
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    final = a.scenes == "evaluation"
    if final:
        check_preregistration(REPO, REPO / PREREG, REPO / CONFIG)
        if a.trial or a.suffix:
            raise SystemExit("the evaluation run takes no subset")
    C, paths, inputs = load_yaml(REPO / CONFIG), load_yaml(REPO / "configs" / "paths.yaml"), {}
    if sha256_file(REPO / C["motion0"]["config"]) != C["motion0"]["config_sha256"]:
        raise SystemExit("motion0 config changed")
    C0, D, M = load_yaml(REPO / C["motion0"]["config"]), C["d"], C["d"]["models"][a.model]
    out_root = REPO / paths["outputs_root"]
    idir, fdir, mdir = REPO / C["motion0"]["inputs"], REPO / C0["inputs"]["frames"], REPO / C0["inputs"]["road"]
    consume(idir, ["refs.csv"], inputs)
    consume(fdir, ["frames.csv"], inputs)
    consume(mdir, [], inputs)
    wdir, tuning = REPO / M["weights_dir"], set(C0["data"]["tuning_scenes"])
    inputs[str(wdir / "model.safetensors")] = sha256_file(wdir / "model.safetensors")
    if inputs[str(wdir / "model.safetensors")] != M["weights_sha256"]:
        raise SystemExit("weights SHA256 mismatch")
    rc = {"stage": "motion1_d", "model": a.model, "scenes": a.scenes, "trial": a.trial, "views": D["views"], "size": D["size"],
          "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "inputs_run": str(idir)}
    name = f"motion1_d_{a.model}_{a.scenes}{'_trial' if a.trial else ''}{a.suffix}"
    with StageRun(REPO, out_root, name, rc, inputs, int(C["seed"]), sys.argv) as run:
        (run.dir / "depth").mkdir()
        dirs, fs = zp_guard_lists(paths, out_root, [fdir, mdir, idir, run.dir])
        fs += [str(idir / "oracle_rotation.npz"), str(idir / "oracle_translation.csv")]
        guard, rows, vrows, blocked = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=fs), [], [], []
        # the workers start before CUDA is in use, each under its own guard
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, fs)) as pool, guard:
            import torch
            torch.manual_seed(int(C["seed"]))
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
            if a.model == "mapanything":
                from metric_grounding.models.fm_mapanything import MapAnythingWindow
                model = MapAnythingWindow(wdir, REPO / M["hub_dir"])
                predict = lambda im, ks: model.run(im, ks, mv_conf_thresh=None)["depth_z"]                  # noqa: E731
            else:
                from metric_grounding.models.fm_pi3 import Pi3Window
                model = Pi3Window(wdir)
                predict = lambda im, ks: model.depth(im)                                                    # noqa: E731
            frames, refs = defaultdict(dict), defaultdict(list)
            for r in read_csv(fdir / "frames.csv"):
                frames[r["scene"]][int(r["time_rank"])] = r
            for r in read_csv(idir / "refs.csv"):
                if (r["scene"] in tuning) == (not final) and (not a.trial or r["scene"] in D["trial"]["scenes"]):
                    refs[r["scene"]].append(int(r["time_rank"]))
            root, pend = Path(paths["e3_ddad"]["ddad_root"]), deque()

            def collect():
                key, fut = pend.popleft()
                sc_, bl = fut.result()
                blocked.extend(bl)
                rows[key]["scale"], rows[key]["views_valid"] = window_scale(sc_), sum(x["valid"] for x in sc_)
                vrows.extend({k: rows[key][k] for k in ("scene", "sample_idx", "row")} | {"view": i} | x for i, x in enumerate(sc_))

            for sc, ranks in refs.items():
                cache = {}

                def crop(k):
                    if k not in cache:
                        F = frames[sc][k]
                        bgr = cv2.imdecode(np.frombuffer((root / F["image"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise RuntimeError(f"cannot decode {F['image']}")
                        g = zc.crop_geometry(bgr.shape[1], bgr.shape[0], *(int(x) for x in D["size"]))
                        K = {x: float(F[x]) for x in ("fx", "fy", "cx", "cy")}
                        cache[k] = (zc.crop_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), g), zc.crop_intrinsics(K, g), g,
                                    {"mask": str(mdir / sc / f"{int(F['sample_idx']):04d}.npz"), "K": K, "h": float(F["cam_height_m"]), "id": f"{sc}/{F['sample_idx']}"})
                    return cache[k]

                for rank in ranks:
                    for row, off in D["views"].items():
                        v = [crop(rank - o) for o in off]
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        depth = predict([x[0] for x in v], [x[1] for x in v] if M["intrinsics"] else None).astype(np.float32)
                        torch.cuda.synchronize()
                        sec, g = time.perf_counter() - t, v[0][2]
                        sid = frames[sc][rank]["sample_idx"]
                        (run.dir / "depth" / row).mkdir(exist_ok=True)
                        np.savez(run.dir / "depth" / row / f"{sc}_{int(sid):04d}.npz", depth=depth[0], geometry=np.array([g.w, g.h, g.rw, g.rh, g.ox, g.oy, g.out_w, g.out_h]))
                        rows.append({"scene": sc, "sample_idx": sid, "time_rank": rank, "row": row, "seconds": round(sec, 3),
                                     "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                                     "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)})
                        geo = (g.w, g.h, g.rw, g.rh, g.ox, g.oy, g.out_w, g.out_h)
                        pend.append((len(rows) - 1, pool.submit(view_scales, depth, geo, [x[3] for x in v], D["plane"])))
                        while len(pend) > 2 * a.workers:
                            collect()
                run.log.info("%s: %d refs, median %.2f s, peak reserved %.2f GB", sc, len(ranks), np.median([r["seconds"] for r in rows if r["scene"] == sc]),
                             max(r["peak_reserved_gb"] for r in rows))
            while pend:
                collect()
        if guard.blocked or blocked or eval_imported():
            raise RuntimeError(f"guard: {(guard.blocked + blocked)[:3]}, evaluation code imported: {eval_imported()}")
        write_csv(run.dir / "windows.csv", rows)
        write_csv(run.dir / "views.csv", vrows)
        # the first call of every row includes warm-up; the limit applies to the slowest median over the rows
        med = {k: float(np.median([r["seconds"] for r in rows if r["row"] == k])) for k in D["views"]}
        T, peak = D["trial"], max(r["peak_reserved_gb"] for r in rows)
        summ = {"seconds_median": med, "seconds_max": max(r["seconds"] for r in rows), "gpu_seconds": round(sum(r["seconds"] for r in rows), 1),
                "peak_reserved_gb": peak, "peak_alloc_gb": max(r["peak_alloc_gb"] for r in rows),
                "within_limits": bool(peak <= float(T["max_reserved_gb"]) and max(med.values()) <= float(T["max_seconds"]))}
        (run.dir / "trial.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        run.log.info("%s", summ)
        run.extra |= summ | {"gt_guard": {"blocked": guard.blocked, "forbidden_dirs": len(dirs)},
                             "files_sha256": {f: sha256_file(run.dir / f) for f in ("windows.csv", "views.csv")}}
        for row in D["views"]:
            run.digest(f"depth/{row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
