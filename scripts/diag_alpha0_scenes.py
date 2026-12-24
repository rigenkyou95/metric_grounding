"""Contact sheets of the hardest alpha'-0 scenes for baseline (ii) road (exploratory; D-A35.5; evaluation side, CPU).

Per scene, ``--n`` obstacle frames spread over the violating ones: image with the GT near-window LiDAR pixels (red)
and the FM near-window pixels (green), and a side view (camera Z against height above the LiDAR plane) of the
LiDAR (black) and scaled FM (green) points with |X| <= 1 m; red / green lines = d* / d_hat_road.

Usage (mg-ff3d): python scripts/diag_alpha0_scenes.py --ceiling outputs/<run> [--top 5] [--n 4]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import diag_alpha0_ceiling as dc  # noqa: E402
import diag_alpha0_local as dl  # noqa: E402
import run_alpha0_labels as rl  # noqa: E402
from metric_grounding.alpha0 import rigs  # noqa: E402
from metric_grounding.alpha0.common import read_csv  # noqa: E402
from metric_grounding.eval import alpha_pre as ap_  # noqa: E402
from metric_grounding.eval import x0_eval as xe  # noqa: E402
from metric_grounding.geometry import alpha_roi as aroi  # noqa: E402
from metric_grounding.geometry import zp_crop as zc  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

W = 620


def side_view(XL, hL, XF, hF, dstar, droad):
    """Z (0-45 m) against height (-1 to 4 m) of points with |X| <= 1 m."""
    H = 260
    im = np.full((H, W, 3), 255, np.uint8)
    px = lambda z, h: ((z / 45 * W).astype(int), ((4 - h) / 5 * H).astype(int))  # noqa: E731
    for h, c in ((0.0, 180), (0.5, 210), (2.0, 210)):
        y = int((4 - h) / 5 * H)
        cv2.line(im, (0, y), (W, y), (c, c, c), 1)
    for X, h, col, rad in ((XF, hF, (90, 200, 90), 0), (XL, hL, (0, 0, 0), 1)):
        m = (np.abs(X[:, 0]) <= 1) & (X[:, 2] > 0) & (X[:, 2] < 45) & (h > -1) & (h < 4)
        x, y = px(X[m, 2], h[m])
        for a, b in list(zip(x, y))[:: max(1, len(x) // 4000)]:
            cv2.circle(im, (int(a), int(b)), rad, col, -1)
    for d, col in ((dstar, (0, 0, 255)), (droad, (0, 160, 0))):
        if np.isfinite(d) and d < 45:
            cv2.line(im, (int(d / 45 * W), 0), (int(d / 45 * W), H), col, 2)
    return im


def sheet(job):
    C, rig, g = job["cfg"], job["rig"], job["group"]
    if rig == "ddad":
        from metric_grounding.data.ddad import scene_frames
        sdir = Path(job["ddad_root"]) / "ddad_train_val" / g
        job["ddad_scene_dir"], job["ddad_frames"] = str(sdir), {f.sample_idx: f for f in scene_frames(sdir)}
    if rig == "av2":
        from metric_grounding.data import av2_sensor as av
        job["poses"], job["av2_meta"] = av.load_poses(job["av2_meta_root"], g), av.load_camera_calib(job["av2_meta_root"], g)
    with np.load(Path(job["cache"]) / "maps" / f"{g}.npz") as z:
        D, geo, keys = z["depth_z"], zc.CropGeometry(*(int(x) for x in z["geo"])), [str(x) for x in z["frame"]]
    pos, roi, G, LP = {k: i for i, k in enumerate(keys)}, aroi.roi_mask(geo), C["geometry"], C["evaluation"]["lidar_plane"]
    sup, cor = xc.Support(**G["support"]), xc.Corridor(half_width_m=1.0, **G["corridor"])
    cols = []
    for fr, feat, resid in job["items"]:
        X = rl.reference_points(fr, job, {})
        pl = xe.lidar_road_plane(X, fr["fallback"], int(C["seed"]), f"{g}/{fr['frame']}", int(LP["lmeds_samples"]),
                                 tuple(LP["z_range_m"]), float(LP["half_width_m"]), float(LP["band_m"]), int(LP["min_points"]))
        nr = ap_.lidar_near_roi(X, fr["K"], roi, (pl["n"], pl["c"]), cor, sup)
        f = lambda k: rl.fnum(feat[k])  # noqa: E731
        n1, c1 = np.array([f("plane_nx"), f("plane_ny"), f("plane_nz")]), f("plane_c")
        hr = f("h_ratio") if int(feat["f1_valid"]) and np.isfinite(f("h_ratio")) else 1.0
        depth = aroi.canvas_nearest(D[pos[fr["frame"]]].astype(np.float32), geo)
        P, rr, cc = xc.backproject(depth, fr["K"])
        nf = xc.near_from_points(P, rr, cc, xc.heights_above_plane(P, n1, c1), cor, sup, depth.size)
        im = cv2.imread(str(fr["image"]))
        s = max(1, im.shape[1] // 620)
        for (r, c), col in (((nf["rows"], nf["cols"]), (0, 220, 0)), ((nr["rows"], nr["cols"]), (0, 0, 255))):
            for a, b in list(zip(r, c))[:: max(1, len(r) // 1500)]:
                cv2.circle(im, (int(b), int(a)), 2 * s, col, -1)
        im = cv2.resize(im, (W, int(im.shape[0] * W / im.shape[1])), interpolation=cv2.INTER_AREA)
        if im.shape[0] > 560:
            im = im[im.shape[0] // 4: im.shape[0] // 4 + 560]
        sv = side_view(X, xc.heights_above_plane(X, pl["n"], pl["c"]), P * hr, xc.heights_above_plane(P * hr, pl["n"], pl["c"]),
                       nr["d_star"], nf["d_hat"] * hr)
        bar = np.full((26, W, 3), 235, np.uint8)
        cv2.putText(bar, f"{fr['frame'][-10:]} d*={nr['d_star']:.1f} road={nf['d_hat'] * hr:.1f} hr={hr:.2f} n={nr['n_window']} {pl['source'][:5]}",
                    (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cols.append(np.vstack([bar, im, sv]))
    top, bot = np.hstack(cols[:2]), np.hstack(cols[2:4]) if len(cols) >= 4 else None
    out = np.vstack([top, bot]) if bot is not None else top
    p = Path(job["run_dir"]) / f"{rig}_{g[:26]}.jpg"
    cv2.imwrite(str(p), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ceiling", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    C, paths, o = load_yaml(REPO / rl.CONFIG), load_yaml(REPO / "configs" / "paths.yaml"), REPO / "outputs"
    per = read_csv(REPO / a.ceiling / "per_scene.csv")
    rd = make_run_dir(o, "alpha0_scene_sheets")
    jobs, picked = [], {}
    for rig in dc.RUNS:
        x = [p for p in per if p["rig"] == rig]
        names = []
        for key in ("s_p90", "violation_rate"):
            names += [p["scene"] for p in sorted(x, key=lambda q: -float(q[key]))[:a.top]]
        names = list(dict.fromkeys(names))
        picked[rig] = names
        T = dc.load(rig)
        fr_run = o / dl.FRAMES_RUN if rig == "av2" else None
        meta = {(f["group"], f["frame"]): f for f in rigs.frames_for(rig, C, paths, REPO, {}, fr_run)}
        if rig == "av2":
            for r in read_csv(fr_run / "frames_av2.csv"):
                meta[(r["group"], r["frame"])]["lidar_ts"] = r["lidar_ts"]
        res = np.where(np.isfinite(T["log_road"]), np.minimum(dc.LD, T["log_road"]), dc.LD) - T["y"]
        lam = float(x[0]["lambda"])
        for s in names:
            i = np.flatnonzero((T["scene"] == s) & T["obs"] & (res > lam))
            if len(i) < 2:
                i = np.flatnonzero((T["scene"] == s) & T["obs"])
            i = i[np.unique(np.linspace(0, len(i) - 1, a.n).astype(int))]
            if len(i) == 1:
                i = np.repeat(i, 2)
            jobs.append({"rig": rig, "group": T["rows"][i[0]]["group"], "cfg": C, "cache": str(o / dl.CACHES[rig]), "run_dir": str(rd),
                         "items": [(meta[(T["rows"][j]["group"], T["rows"][j]["frame"])], T["rows"][j], float(res[j])) for j in i],
                         "kitti_root": paths["kitti_raw_root"], "ddad_root": paths["e3_ddad"]["ddad_root"],
                         "av2_data": paths["av2_sensor_train_alpha0"], "av2_meta_root": paths["av2_sensor_train_meta"]})
    cfg = {"stage": "alpha0 hardest-scene sheets (exploratory)", "ceiling_run": a.ceiling, "scenes": picked}
    dump_yaml(cfg, rd / "config.yaml")
    man = build_manifest(run_name="alpha0_scene_sheets", argv=sys.argv, config=cfg, repo_root=REPO)
    with ProcessPoolExecutor(3) as ex:
        for p in ex.map(sheet, jobs):
            print(p)
    write_manifest(rd, finalize_manifest(man, "completed"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
