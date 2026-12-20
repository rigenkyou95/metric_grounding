"""gamma-0a: short time-to-contact events in the ego corridor, AV2 Sensor TRAIN labels only (CPU, evaluation side).

Plan ``docs/gamma/gamma0a_plan.md`` v2.1, config ``configs/experiments/gamma0a_v1.yaml``, decision D-A31.3 / D-A31.6.
Reads only annotations, ego poses and calibration of the 700 AV2 train logs under ``paths.yaml:av2_sensor_train_meta``
(``data/av2_meta.py`` refuses any val / test / sensors path). No model, no images, no LiDAR.

Steps: (1) V1 checks over all selected logs (axes, ground height z_g; plan 1.2); stop and report if they fail;
(2) per log: corridor membership, nearest-face distance and height-aware visibility per cuboid, world-frame local
linear regression of the camera-relative centre position per track segment, TTC, events (plan 2-3); (3) primary
verdict N_3 >= 200, descriptive splits and sensitivity rows (plan 4-5).

Usage (env with pandas + pyarrow, e.g. mg-ff3d):
    python scripts/run_gamma0a.py [--limit-logs 2] [--workers 4]

Output: outputs/<YYYYMMDD-HHMMSS>_gamma0a_av2_train[_smoke]/ manifest.json, config.yaml, run.log, per_log.csv,
    events.csv, summary.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import concurrent.futures as cf  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data import av2_meta  # noqa: E402
from metric_grounding.eval import gamma0a_ttc as g  # noqa: E402
from metric_grounding.utils.config import deep_merge, dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/gamma0a_v1.yaml"
NAN = float("nan")


# ------------------------------------------------------------------------------------------------ helpers


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return [json_safe(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def write_csv(path: Path, rows: list) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def camera_extrinsics(meta: av2_meta.LogMeta):
    return g.quat_to_rot(meta.cam_q), meta.cam_t.copy()


def unique_ts_poses(meta: av2_meta.LogMeta):
    uts = np.unique(meta.ann_ts)
    R, t, ok = g.interpolate_poses(meta.pose_ts, meta.pose_q, meta.pose_t, uts)
    return uts, R, t, ok


# ------------------------------------------------------------------------------------------------ V1 (plan 1.2)


def v1_log(args):
    root, log_id, cfg = args
    meta = av2_meta.load_log(root, log_id, cfg["data"]["camera"])
    v = cfg["v1"]
    uts, R, t, ok = unique_ts_poses(meta)
    seg = g.segment_ids(uts, *cfg["kinematics"]["segment_gap_s"])
    ang = []
    for i in range(len(uts) - 1):
        if not (ok[i] and ok[i + 1]) or seg[i] != seg[i + 1]:
            continue
        dt = (uts[i + 1] - uts[i]) * 1e-9
        dw = t[i + 1] - t[i]
        if np.linalg.norm(dw) / dt <= v["axis_min_speed_mps"]:
            continue
        ang.append(g.angle_deg(R[i].T @ dw, [1.0, 0.0, 0.0]))
    R_ec, _ = camera_extrinsics(meta)
    cam_z = g.angle_deg(R_ec[:, 2], [1.0, 0.0, 0.0])
    cam_y = g.angle_deg(R_ec[:, 1], [0.0, 0.0, -1.0])
    sel = ((meta.category == v["ground_category"]) & (meta.n_pts >= v["ground_min_interior_pts"]))
    rng = np.hypot(meta.t_obj[:, 0], meta.t_obj[:, 1])
    sel &= (rng >= v["ground_range_m"][0]) & (rng <= v["ground_range_m"][1])
    bottoms = []
    if np.any(sel):
        corners = g.cuboid_corners(meta.t_obj[sel], meta.q_obj[sel], meta.lwh[sel])
        bottoms = corners[:, :, 2].min(axis=1).tolist()
    return {"log_id": log_id, "axis_deg": ang, "cam_z_deg": cam_z, "cam_y_deg": cam_y, "bottoms": bottoms}


def v1_summarise(res: list, cfg: dict) -> dict:
    v = cfg["v1"]
    ang = np.array([a for r in res for a in r["axis_deg"]])
    bot = np.array([b for r in res for b in r["bottoms"]])
    cz = max(r["cam_z_deg"] for r in res)
    cy = max(r["cam_y_deg"] for r in res)
    axis_med = float(np.median(ang)) if ang.size else NAN
    axis_ok = bool(ang.size > 0 and axis_med < v["axis_motion_max_median_deg"]
                   and cz < v["camera_axis_max_deg"] and cy < v["camera_axis_max_deg"])
    zg_raw = float(np.median(bot)) if bot.size else NAN
    q25, q75 = (np.percentile(bot, [25, 75]).tolist() if bot.size else [NAN, NAN])
    if not math.isfinite(zg_raw):
        zg_rule, zg_used = "no_boxes_stop", NAN
    elif abs(zg_raw) <= v["ground_zero_tol_m"]:
        zg_rule, zg_used = "zero", 0.0
    elif abs(zg_raw) <= v["ground_stop_m"]:
        zg_rule, zg_used = "measured", zg_raw
    else:
        zg_rule, zg_used = "stop", NAN
    return {"axis_motion_median_deg": axis_med, "axis_pairs": int(ang.size),
            "axis_motion_p90_deg": float(np.percentile(ang, 90)) if ang.size else NAN,
            "camera_z_to_ego_x_max_deg": cz, "camera_y_to_ego_minus_z_max_deg": cy, "axis_ok": axis_ok,
            "ground_boxes": int(bot.size), "z_g_median_m": zg_raw, "z_g_iqr_m": [q25, q75],
            "z_g_rule": zg_rule, "z_g_used_m": zg_used,
            "proceed": bool(axis_ok and zg_rule in ("zero", "measured"))}


# ------------------------------------------------------------------------------------------------ per log


def track_order(meta: av2_meta.LogMeta):
    """Row indices grouped by track, each group sorted by timestamp."""
    order = np.lexsort((meta.ann_ts, meta.track.astype(str)))
    tr = meta.track[order]
    groups, start = [], 0
    for i in range(1, len(order) + 1):
        if i == len(order) or tr[i] != tr[start]:
            groups.append(order[start:i])
            start = i
    return groups


def log_frames(meta: av2_meta.LogMeta, cfg: dict, z_g: float) -> dict:
    """Per-row quantities shared by all variants (plan 2-3)."""
    cor = cfg["corridor"]
    kin = cfg["kinematics"]
    n = meta.ann_ts.size
    R_ec, t_ec = camera_extrinsics(meta)
    intr = (meta.fx, meta.fy, meta.cx, meta.cy, meta.width, meta.height)
    R_we, t_we, ok = g.interpolate_poses(meta.pose_ts, meta.pose_q, meta.pose_t, meta.ann_ts)

    corners_e = g.cuboid_corners(meta.t_obj, meta.q_obj, meta.lwh)
    corners_c = g.ego_to_cam(corners_e, R_ec, t_ec)
    xmin, xmax = corners_c[:, :, 0].min(1), corners_c[:, :, 0].max(1)
    zmin, zmax = corners_c[:, :, 2].min(1), corners_c[:, :, 2].max(1)
    cand = ok & (xmax >= -cor["half_width_m"]) & (xmin <= cor["half_width_m"]) & \
        (zmax >= cor["z_min_m"]) & (zmin <= cor["z_max_m"])

    h_mins = sorted({cor["h_min_m"]} | {r.get("corridor", {}).get("h_min_m", cor["h_min_m"])
                                         for r in cfg["sensitivity"].values()})
    corr = {hm: {"in": np.zeros(n, bool), "vis": np.zeros(n, bool), "d": np.full(n, NAN),
                 "near_c": np.full((n, 3), NAN)} for hm in h_mins}
    for i in np.flatnonzero(cand):
        for hm in h_mins:
            c = dict(cor, h_min_m=hm)
            r = g.object_in_corridor(corners_e[i], corners_c[i], c, z_g, R_ec, t_ec, intr)
            if r is not None:
                corr[hm]["in"][i] = True
                corr[hm]["vis"][i] = r["visible"]
                corr[hm]["d"][i] = r["d"]
                corr[hm]["near_c"][i] = r["nearest_c"]
    center_c = g.ego_to_cam(meta.t_obj, R_ec, t_ec)

    # world-frame quantities (plan 3.3)
    p_w = np.einsum("nij,nj->ni", R_we, meta.t_obj) + t_we
    c_w = np.einsum("nij,j->ni", R_we, t_ec) + t_we
    a_w = np.einsum("nij,j->ni", R_we, R_ec[:, 2])
    r_w = p_w - c_w
    r_e = meta.t_obj - t_ec
    a_e = np.broadcast_to(R_ec[:, 2], (n, 3))

    windows = sorted({kin["window_frames"]} | {r.get("kinematics", {}).get("window_frames", kin["window_frames"])
                                                for r in cfg["sensitivity"].values()})
    v_rel = {w: np.full((n, 3), NAN) for w in windows}
    v_rel_ego = np.full((n, 3), NAN)
    v_obj = np.full((n, 3), NAN)
    seg_all = np.full(n, -1, np.int64)
    groups = track_order(meta)
    for rows in groups:
        rows = rows[ok[rows]]
        if rows.size == 0:
            continue
        ts = meta.ann_ts[rows]
        seg = g.segment_ids(ts, *kin["segment_gap_s"])
        seg_all[rows] = seg
        for w in windows:
            v_rel[w][rows] = g.local_linear_slope(ts, r_w[rows], seg, w)
        v_rel_ego[rows] = g.local_linear_slope(ts, r_e[rows], seg, kin["window_frames"])
        v_obj[rows] = g.local_linear_slope(ts, p_w[rows], seg, kin["window_frames"])

    # ego speed and yaw rate at each annotation timestamp
    uts, Ru, tu, oku = unique_ts_poses(meta)
    ego_speed = np.full(uts.size, NAN)
    yaw_rate = np.full(uts.size, NAN)
    if np.any(oku):
        idx = np.flatnonzero(oku)
        segu = g.segment_ids(uts[idx], *kin["segment_gap_s"])
        ego_speed[idx] = np.linalg.norm(g.local_linear_slope(uts[idx], tu[idx], segu, kin["window_frames"]), axis=1)
        yaw = np.unwrap(g.yaw_of(Ru[idx]))
        yaw_rate[idx] = np.degrees(g.local_linear_slope(uts[idx], yaw, segu, kin["window_frames"]))
    pos = np.searchsorted(uts, meta.ann_ts)

    return {"ok": ok, "cand": cand, "corr": corr, "center_d": center_c[:, 2], "v_rel": v_rel,
            "v_rel_ego": v_rel_ego, "v_obj": v_obj, "a_w": a_w, "a_e": a_e, "c_w": c_w, "R_we": R_we,
            "t_we": t_we, "R_ec": R_ec, "t_ec": t_ec, "ego_speed": ego_speed[pos], "yaw_rate": yaw_rate[pos],
            "seg": seg_all, "groups": groups}


def variant_events(meta: av2_meta.LogMeta, F: dict, vc: dict) -> tuple:
    """Events of one variant config ``vc`` for all TTC thresholds; returns (events, counts)."""
    kin, cor, ev = vc["kinematics"], vc["corridor"], vc["events"]
    C = F["corr"][cor["h_min_m"]]
    if kin["frame"] == "ego":
        v_c = g.closing_speed(F["v_rel_ego"], F["a_e"])
    elif kin["projection"] == "line_of_sight":
        p_near_w = np.einsum("nij,nj->ni", F["R_we"], np.einsum("ij,nj->ni", F["R_ec"], C["near_c"]) + F["t_ec"]) \
            + F["t_we"]
        v_c = g.closing_speed(F["v_rel"][kin["window_frames"]], p_near_w - F["c_w"])
    else:
        v_c = g.closing_speed(F["v_rel"][kin["window_frames"]], F["a_w"])
    d = F["center_d"] if kin["distance"] == "center" else C["d"]
    T = g.ttc(d, v_c)
    base = C["in"] & C["vis"] & (meta.n_pts >= vc["visibility"]["min_interior_pts"])
    n_yaw_nan = int(np.sum(base & np.isnan(F["yaw_rate"])))
    if ev.get("max_abs_yaw_rate_dps") is not None:      # frame-level straight-driving filter (NaN -> excluded)
        base &= np.abs(F["yaw_rate"]) < ev["max_abs_yaw_rate_dps"]
    events, counts = [], {}
    for thr in ev["ttc_thresholds_s"]:
        q = base & np.isfinite(T) & (T < thr)
        n_ev = 0
        for rows in F["groups"]:
            if not np.any(q[rows]):
                continue
            for a, b in g.extract_events(meta.ann_ts[rows], q[rows], ev["join_max_gap_s"], ev["min_duration_s"]):
                span = rows[a:b + 1]
                span = span[q[span]]
                k = span[np.nanargmin(T[span])]
                n_ev += 1
                events.append({"ttc_threshold_s": thr, "log_id": meta.log_id, "track_uuid": meta.track[k],
                               "category": meta.category[k], "start_ns": int(meta.ann_ts[rows[a]]),
                               "end_ns": int(meta.ann_ts[rows[b]]),
                               "duration_s": (meta.ann_ts[rows[b]] - meta.ann_ts[rows[a]]) * 1e-9,
                               "n_qualifying_frames": int(span.size), "min_ttc_s": float(T[k]), "d_m": float(d[k]),
                               "v_c_mps": float(v_c[k]), "v_obj_mps": float(np.linalg.norm(F["v_obj"][k])),
                               "ego_speed_mps": float(F["ego_speed"][k]),
                               "yaw_rate_dps": float(F["yaw_rate"][k])})
        counts[thr] = n_ev
    n_vel = int(np.sum(base & np.isnan(v_c)))
    return events, counts, int(np.sum(base)), n_vel, n_yaw_nan


def process_log(args):
    root, log_id, cfg, variants, z_g = args
    meta = av2_meta.load_log(root, log_id, cfg["data"]["camera"])
    F = log_frames(meta, cfg, z_g)
    out_events, row = [], {"log_id": log_id, "n_rows": int(meta.ann_ts.size),
                           "n_timestamps": int(np.unique(meta.ann_ts).size),
                           "n_pose_invalid_rows": int(np.sum(~F["ok"])), "n_candidates": int(np.sum(F["cand"]))}
    per_variant = {}
    for name, vc in variants.items():
        ev, counts, n_base, n_novel, n_yaw_nan = variant_events(meta, F, vc)
        for e in ev:
            e["variant"] = name
        out_events += ev
        per_variant[name] = counts
        if name == "primary":
            row["n_in_corridor_visible_pts"] = n_base
            row["n_in_corridor_visible_no_velocity"] = n_novel
            row["n_yaw_rate_nan"] = n_yaw_nan
            for thr, c in counts.items():
                row[f"events_ttc{thr:g}"] = c
    return row, out_events, per_variant


# ------------------------------------------------------------------------------------------------ summary


def summarise(rows, events, per_variant, cfg, variants, n_logs):
    ev_cfg, sp = cfg["events"], cfg["splits"]
    out = {"n_logs": n_logs, "primary": {}, "sensitivity": {}, "splits": {}}
    for name in variants:
        res = {}
        for thr in ev_cfg["ttc_thresholds_s"]:
            logs = sum(1 for pv in per_variant if pv[name][thr] > 0)
            res[f"N_{thr:g}"] = logs
            res[f"events_{thr:g}"] = sum(pv[name][thr] for pv in per_variant)
        (out["primary"] if name == "primary" else out["sensitivity"]).update(
            res if name == "primary" else {name: res})
    n3 = out["primary"][f"N_{ev_cfg['primary_ttc_s']:g}"]
    out["primary"]["pass_min_logs"] = ev_cfg["pass_min_logs"]
    out["primary"]["verdict"] = "pass" if n3 >= ev_cfg["pass_min_logs"] else "fail"
    group_of = {c: grp for grp, cs in sp["category_groups"].items() for c in cs}
    for vname, thr in [(v, t) for v in ("primary", "all_frames") if v in variants for t in ev_cfg["ttc_thresholds_s"]]:
        es = [e for e in events if e["variant"] == vname and e["ttc_threshold_s"] == thr]
        keyfun = {
            "v_c": lambda e: g.bin_label(e["v_c_mps"], sp["v_c_mps"], " m/s"),
            "d": lambda e: g.bin_label(e["d_m"], sp["d_m"], " m"),
            "moving": lambda e: "moving" if e["v_obj_mps"] >= sp["moving_mps"] else "static",
            "category_group": lambda e: group_of.get(e["category"], "other"),
            "yaw_rate": lambda e: ("unknown" if not math.isfinite(e["yaw_rate_dps"]) else
                                   ("turning" if abs(e["yaw_rate_dps"]) >= sp["yaw_rate_dps"] else "straight")),
            "category": lambda e: e["category"],
        }
        res = {}
        for key, f in keyfun.items():
            ev_n, log_set = defaultdict(int), defaultdict(set)
            for e in es:
                b = f(e)
                ev_n[b] += 1
                log_set[b].add(e["log_id"])
            res[key] = {b: {"events": ev_n[b], "logs": len(log_set[b])} for b in sorted(ev_n)}
        out["splits"].setdefault(vname, {})[f"ttc{thr:g}"] = res
    out["counts"] = {k: int(sum(r.get(k, 0) for r in rows)) for k in
                     ("n_rows", "n_pose_invalid_rows", "n_candidates", "n_in_corridor_visible_pts",
                      "n_in_corridor_visible_no_velocity", "n_yaw_rate_nan")}
    return out


# ------------------------------------------------------------------------------------------------ main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--limit-logs", type=int, default=0, help="smoke: first N logs (sorted ids)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-verify-hashes", action="store_true")
    ap.add_argument("--smoke-z-g", type=float, default=None,
                    help="engineering smoke only (requires --limit-logs): use this z_g instead of the V1 ground rule; "
                         "the run is named *_smoke_zg and its numbers are not results")
    a = ap.parse_args(argv)
    if a.smoke_z_g is not None and not a.limit_logs:
        raise SystemExit("--smoke-z-g is only allowed together with --limit-logs")

    cfg = load_yaml(REPO / a.config)
    paths = load_yaml(REPO / "configs/paths.yaml")
    root = av2_meta.check_allowed(paths[cfg["data"]["paths_key"]])
    logs = av2_meta.list_logs(root)
    if len(logs) != cfg["data"]["n_logs_expected"]:
        raise SystemExit(f"expected {cfg['data']['n_logs_expected']} logs under {root}, found {len(logs)}")
    if a.limit_logs:
        logs = logs[:a.limit_logs]
    name = "gamma0a_av2_train" + ("_smoke" if a.limit_logs else "") + ("_zg" if a.smoke_z_g is not None else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("gamma0a")
    rc = dict(cfg, run={"limit_logs": a.limit_logs, "workers": a.workers, "data_root": str(root),
                        "verify_hashes": not a.no_verify_hashes, "smoke_z_g": a.smoke_z_g})
    dump_yaml(rc, run_dir / "config.yaml")
    sha_list = root.parent / cfg["data"]["sha256_list"]
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO, frame_list=logs,
                              extra={"sha256_list": str(sha_list), "sha256_list_sha256": sha256_file(sha_list)})
    status, summary, pool = "failed", {}, None
    try:
        if not a.no_verify_hashes:
            want = {}
            for line in sha_list.read_text(encoding="utf-8").splitlines():
                h, p = line.split(maxsplit=1)
                want[p.lstrip("*").lstrip("./").replace("\\", "/")] = h
            bad = 0
            for lid in logs:
                for f in cfg["data"]["files"]:
                    if sha256_file(root / lid / f) != want.get(f"{lid}/{f}"):
                        bad += 1
            if bad:
                raise SystemExit(f"{bad} input files do not match {sha_list}")
            log.info("input hashes verified for %d logs", len(logs))

        pool = cf.ProcessPoolExecutor(a.workers) if a.workers > 1 else None
        mapper = pool.map if pool else map
        v1 = list(mapper(v1_log, [(str(root), lid, cfg) for lid in logs]))
        V1 = v1_summarise(v1, cfg)
        summary["v1"] = V1
        log.info("V1: %s", json.dumps(json_safe(V1)))
        if a.smoke_z_g is not None and V1["axis_ok"]:
            V1.update(z_g_rule="smoke_override", z_g_used_m=a.smoke_z_g, proceed=True)
            log.info("SMOKE: z_g overridden to %.3f m; numbers of this run are not results", a.smoke_z_g)
        if not V1["proceed"]:
            status = "stopped_v1"
            raise StopIteration
        variants = {"primary": copy.deepcopy(cfg)}
        for k, ov in cfg["sensitivity"].items():
            variants[k] = deep_merge(cfg, ov)
        rows, events, per_variant = [], [], []
        for i, (row, ev, pv) in enumerate(mapper(process_log, [(str(root), lid, cfg, variants, V1["z_g_used_m"])
                                                               for lid in logs])):
            rows.append(row)
            events += ev
            per_variant.append(pv)
            if (i + 1) % 50 == 0 or i + 1 == len(logs):
                log.info("%d / %d logs", i + 1, len(logs))
        write_csv(run_dir / "per_log.csv", rows)
        write_csv(run_dir / "events.csv", events)
        summary.update(summarise(rows, events, per_variant, cfg, variants, len(logs)))
        status = "completed"
    except StopIteration:
        pass
    finally:
        if pool:
            pool.shutdown()
        (run_dir / "summary.json").write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False),
                                              encoding="utf-8")
        manifest["extra"]["summary_primary"] = json_safe(summary.get("primary"))
        manifest["extra"]["v1"] = json_safe(summary.get("v1"))
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("done %s (%s)", run_dir, status)
    return 0 if status in ("completed", "stopped_v1") else 1


if __name__ == "__main__":
    raise SystemExit(main())
