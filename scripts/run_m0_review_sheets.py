"""Blind review sheets of the M0 label filter (plan docs/m/m0_plan.md v2, Section 2.5; CPU, evaluation side).

Draws, per rig and distance stratum (r < split_m, r >= split_m), the same number of rejected and kept clusters (first
candidate), at most one per frame inside a stratum and kind and spread over scenes, and renders image + LiDAR views. The sheets carry a running number only: whether a
cluster was rejected or kept is written to ``key_sealed.csv``, which is opened after all verdicts are recorded.
No model output is read.

Usage: python scripts/run_m0_review_sheets.py --labels <kitti run> <ddad run> <av2 run> --frames-run <alpha0 frames run>
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import run_m0_labels as rl  # noqa: E402
from metric_grounding.alpha0.common import consume, read_csv, write_csv  # noqa: E402
from metric_grounding.data import av2_sensor as av  # noqa: E402
from metric_grounding.eval import m0_labels as ml  # noqa: E402
from metric_grounding.eval.m0_sources import SceneSource  # noqa: E402
from metric_grounding.geometry.polar_profile import Sector  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

RED, GREY, WHITE = (40, 40, 255), (150, 150, 150), (255, 255, 255)


def draw(pool, n, rng):
    """n items of ``pool`` (scene, frame row, bin), round-robin over shuffled scenes, one per frame."""
    by = {}
    for x in rng.permutation(len(pool)):
        by.setdefault(pool[x][0], []).append(pool[x])
    names, out, seen = [list(by)[i] for i in rng.permutation(len(by))], [], set()
    while len(out) < n and any(by.values()):
        for g in names:
            while by[g]:
                x = by[g].pop()
                if x[:2] not in seen:
                    seen.add(x[:2])
                    out.append(x)
                    break
            if len(out) == n:
                break
    return out


def strata(scene, P, split_m, exclude=frozenset()):
    """{(stratum, status): [(scene, frame, bin), ...]} of the first candidates of one scene."""
    out, r = {}, P["r_first"]
    for name, sel in (("near", r < split_m), ("far", r >= split_m)):
        for kind in (ml.SUSPECT, ml.CLEAN):
            out[(name, kind)] = [(scene, str(P["frame"][i]), int(b)) for i, b in zip(*np.nonzero((P["status"] == kind) & sel))
                                 if (scene, str(P["frame"][i])) not in exclude]
    return out


def view(P, C, M, sel, lim, size, axis_label):
    """Scatter view: P (N, 2) in metres, lim (x0, x1, y0, y1), y upwards."""
    img = np.zeros((size[1], size[0], 3), np.uint8)
    q = np.column_stack([(P[:, 0] - lim[0]) / (lim[1] - lim[0]) * size[0], (lim[3] - P[:, 1]) / (lim[3] - lim[2]) * size[1]]).astype(int)
    ok = (q >= 0).all(1) & (q[:, 0] < size[0]) & (q[:, 1] < size[1])
    for m, c, r in ((ok & ~sel, C, 1), (ok & sel, None, 2)):
        for (x, y), k in zip(q[m], np.flatnonzero(m)):
            cv2.circle(img, (int(x), int(y)), r, RED if c is None else tuple(int(v) for v in c[k]), -1)
    cv2.putText(img, axis_label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return img


def sheet(a):
    job, number, b, out = a
    M, B, fr = job["m0"], job["base"], job["frames"][0]
    sec, rule = Sector(**M["sector"]), ml.Rule(**M["filter"])
    src = SceneSource(job["rig"], job["group"], job["paths"], tuple(M["neighbour_dt_s"]), M["ddad_origin_cam_m"])
    shape = (src.recs[0].height, src.recs[0].width) if job["rig"] == "ddad" else job["shape"]
    _, P, (f, nb) = rl.frame_labels(src, fr, rl.roi_for(shape, B["input"][job["rig"]]), M, B, sec, rule, points=True)
    r0, img = P[""]["r_first"][b], cv2.imread(str(fr["image"]))
    if fr["undistort"]:
        img = av.undistort(img, av.undistort_maps({**fr["K"], **fr["undistort"], "width": shape[1], "height": shape[0]}))
    ob = ml.band(f, sec) & (f.bin == b)
    sel = ob & (f.r >= f.r[ob].min()) & (f.r < f.r[ob].min() + sec.window_m)
    K, X = fr["K"], f.X
    uv = np.column_stack([K["fx"] * X[:, 0] / X[:, 2] + K["cx"], K["fy"] * X[:, 1] / X[:, 2] + K["cy"]])
    c, half = np.median(uv[sel], axis=0), max(120.0, 1.6 * K["fx"] / r0)
    x0, y0 = [int(np.clip(v - half, 0, max(0, n - 2 * half))) for v, n in zip(c, (shape[1], shape[0]))]
    x1, y1 = int(min(shape[1], x0 + 2 * half)), int(min(shape[0], y0 + 2 * half))
    crop = cv2.resize(img[y0:y1, x0:x1], (460, 460), interpolation=cv2.INTER_CUBIC)
    marked = crop.copy()
    for u, v in uv[sel]:
        cv2.circle(marked, (int((u - x0) * 460 / (x1 - x0)), int((v - y0) * 460 / (y1 - y0))), 3, RED, -1)
    whole = cv2.resize(img, (int(460 * shape[1] / shape[0]), 460) if shape[1] / shape[0] < 1.7 else (780, int(780 * shape[0] / shape[1])))
    s = whole.shape[1] / shape[1]
    cv2.rectangle(whole, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), RED, 2)
    grey = np.tile(np.array(GREY), (len(X), 1))
    inside = f.X[:, 2] > 0
    top = view(np.column_stack([X[:, 0], X[:, 2]])[inside], grey, None, sel[inside], (-6, 6, 0, max(12.0, r0 + 5)), (460, 460), "top view, 12 m wide")
    near = inside & (np.abs(f.theta - np.median(f.theta[sel])) < np.degrees(0.6 / r0))
    side = view(np.column_stack([f.r, f.h])[near], grey, None, sel[near], (max(0, r0 - 4), r0 + 8, -0.5, 3.5), (460, 460), "side view, 1.2 m slice, range / height")
    canvas = np.zeros((960, 1400, 3), np.uint8)
    for im, (x, y) in ((whole, (10, 30)), (crop, (930, 30)), (marked, (930, 495)), (top, (10, 495)), (side, (475, 495))):
        im = im[:960 - y, :1400 - x]
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.putText(canvas, f"#{number:03d}   range {r0:.1f} m   {job['rig']}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return number


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--frames-run", required=True)
    ap.add_argument("--smoke", type=int, default=None, help="sheets per rig and kind (rendering check only)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    M, paths, inputs = load_yaml(REPO / rl.CONFIG), load_yaml(REPO / "configs" / "paths.yaml"), {}
    B, R = load_yaml(REPO / M["base_config"]), M["blind_review"]
    rng, picks, seen = np.random.default_rng(int(M["seed"])), [], set()
    for k in R["exclude_keys"]:
        inputs[str(REPO / k)] = sha256_file(REPO / k)
        seen |= {(r["group"], r["frame"]) for r in read_csv(REPO / k)}
    for d in map(Path, a.labels):
        man = consume(d, ["labels_per_frame.csv"], inputs)
        rig = man["run_name"].split("_")[2]
        jobs = {j["group"]: j for j in rl.build_jobs(rig, M, B, paths, inputs, (REPO / a.frames_run).resolve() if rig == "av2" else None)}
        pool = {}
        for z in sorted((d / "profiles").glob("*.npz")):
            with np.load(z) as P:
                for k, v in strata(z.stem, {x: P[x] for x in ("frame", "status", "r_first")}, float(R["split_m"]), seen).items():
                    pool.setdefault(k, []).extend(v)
        for (stratum, kind), cand in pool.items():
            n = a.smoke or int(R["per_kind"][stratum][rig])
            got = draw(cand, n, rng)
            print(rig, stratum, "rejected" if kind == ml.SUSPECT else "kept", f"{len(got)} of {len(cand)} candidates, {len({g for g, _, _ in got})} scenes")
            if len(got) < n and not a.smoke:
                raise SystemExit(f"{rig} {stratum}: only {len(got)} of {n} clusters available")
            for g, fr, b in got:
                j = jobs[g]
                picks.append(({**j, "frames": [f for f in j["frames"] if f["frame"] == fr]}, b, kind))
    picks = [picks[i] for i in rng.permutation(len(picks))]
    name = "m0_blind_review" + ("_smoke" if a.smoke else "")
    out = make_run_dir(REPO / paths["outputs_root"], name)
    (out / "sheets").mkdir()
    dump_yaml({"config": M, "labels": a.labels}, out / "config.yaml")
    man = build_manifest(run_name=name, argv=sys.argv, config={"config_sha256": sha256_file(REPO / rl.CONFIG)}, repo_root=REPO, seed=int(M["seed"]))
    with ProcessPoolExecutor(a.workers) as ex:
        n = len(list(ex.map(sheet, [(j, i + 1, b, out / "sheets" / f"{i + 1:03d}.jpg") for i, (j, b, _) in enumerate(picks)])))
    write_csv(out / "key_sealed.csv", [{"number": i + 1, "rig": j["rig"], "group": j["group"], "frame": j["frames"][0]["frame"], "bin": b,
                                        "rejected": int(k == ml.SUSPECT)} for i, (j, b, k) in enumerate(picks)])
    write_csv(out / "verdicts.csv", [{"number": i + 1, "verdict": "", "note": ""} for i in range(n)])
    (out / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
    man["extra"] = {"sheets": n, "key_sha256": sha256_file(out / "key_sealed.csv")}
    write_manifest(out, finalize_manifest(man, "completed"))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
