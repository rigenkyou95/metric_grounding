"""T4 / A3 check: reproduce the legacy seven-video record with the ported HOLD state machine.

Reference: the legacy controlled cross-scene reproduction (read-only), see
configs/experiments/t4_hold_reproduction.yaml, whose acceptance criteria were fixed before
the first run. Checks (all bitwise):
  S  open loop: recorded s_candidate and confidence -> ported state machine;
  C  confidence recomputed (lane pixels, mask visibility from the cached road mask and hood
     soft prior, recorded hood_conf, temporal score from the ported state);
  K  candidate recomputed from cached anchor Z and anchor relative depth;
  L  closed loop: recomputed candidate and confidence -> ported state machine;
  M  record metrics (legacy analyse_and_replay.py ``summarize``) from the closed-loop output
     vs cross_scene_summary.csv;
  D  closed-loop values formatted "%.6f" vs scale_debug.csv.

Reads no LiDAR, OXTS or GT (the video record has none).

Usage:
    python scripts/compare_legacy_video.py [--config configs/experiments/t4_hold_reproduction.yaml]
        [--scenes bridge_uphill ...] [--max-frames N]   # the last two only for smoke tests

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/ with manifest.json, config.yaml, input_sha256.json,
run.log, report.json, per_frame/<scene>.csv, metrics.csv. Exit code 0 only if every check of
every scene passes (smoke runs with --scenes/--max-frames never count as the official record).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.geometry.alignment import iqr_keep_mask  # noqa: E402
from metric_grounding.legacy_v1.hold_state_machine import (UPDATE_ACTIONS,  # noqa: E402
                                                           HoldParams, ScaleState,
                                                           lane_visibility_score,
                                                           mask_visibility_score_with_prior,
                                                           step_with_confidence,
                                                           update_scale_state)
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)

LOG = logging.getLogger("compare_legacy_video")


# ----------------------------------------------------------------------------------------
# legacy candidate and record metrics
# ----------------------------------------------------------------------------------------

def video_candidate(anchor_z: np.ndarray, anchor_rel: np.ndarray, cfg) -> "float | None":
    """Legacy ``estimate_scale_candidate_from_geo_and_rel`` on cached anchor samples.

    Ratios ``z / (d + eps)`` for finite ``eps < d < max_rel``; ``min_ratios`` before and after
    the IQR filter; median of the kept float32 ratios.
    """
    eps = float(cfg["ratio_eps"])
    max_rel = float(cfg["max_rel"])
    n_min = int(cfg["min_ratios"])
    ratios = []
    for zg, dr in zip(anchor_z, anchor_rel):
        d = float(dr)
        if not np.isfinite(d) or d <= eps or d >= max_rel:
            continue
        ratios.append(zg / (d + eps))
    if len(ratios) < n_min:
        return None
    r = np.array(ratios, dtype=np.float32)
    kept = r[iqr_keep_mask(r, k=float(cfg["iqr_k"]))]
    if len(kept) < n_min:
        return None
    return float(np.median(kept))


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def record_metrics(rows):
    """Port of ``summarize`` in the legacy analyse_and_replay.py (computed on CSV strings)."""
    n = len(rows)
    sf = np.array([_num(x["s_final"]) for x in rows])
    sc = np.array([_num(x["s_candidate"]) for x in rows])
    v = np.isfinite(sf) & (sf > 0)
    c = np.isfinite(sc) & (sc > 0)
    act = [x["update_action"] for x in rows]
    mode = [x["mode"] for x in rows]
    u = np.array([a in UPDATE_ACTIONS for a in act]) & v
    d = np.abs(np.diff(sf))
    d = d[v[1:] & v[:-1]]
    locks = [int(x["frame_id"]) for x in rows if x["update_action"] == "INIT_LOCK"]
    stale = 0
    mx = 0
    for i in range(n):
        if not v[i] or act[i] == "INIT_LOCK" or u[i]:
            stale = 0
        else:
            stale += 1
            mx = max(mx, stale)
    a = np.array([_num(x["geo_points_num"]) for x in rows])
    return dict(
        total_frames=n, candidate_valid_count=int(c.sum()),
        candidate_valid_ratio=float(c.mean()), initialised=bool(locks),
        initialisation_frame=locks[0] if locks else None,
        output_valid_count=int(v.sum()), output_coverage=float(v.mean()),
        effective_update_count=int(u.sum()), effective_update_ratio=float(u.mean()),
        tracking_ratio=mode.count("TRACKING") / n, hold_ratio=mode.count("HOLD") / n,
        freeze_ratio=act.count("FREEZE") / n,
        max_stale_frames=mx if v.any() else None,
        mean_valid_anchors=float(np.nanmean(a)),
        mean_scale=float(np.mean(sf[v])) if v.any() else None,
        mean_delta_scale=float(np.mean(d)) if len(d) else None,
        p95_delta_scale=float(np.quantile(d, .95)) if len(d) else None,
        scale_std=float(np.std(sf[v], ddof=1)) if v.sum() > 1 else None,
        hold_updates=int(sum(bool(uu) and mm == "HOLD" for uu, mm in zip(u, mode))))


def parse_summary_value(s: str):
    if s == "":
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        return int(s)
    except ValueError:
        return float(s)


def f6(x):
    return "" if x is None else f"{x:.6f}"


# ----------------------------------------------------------------------------------------
# per scene
# ----------------------------------------------------------------------------------------

def run_scene(scene: str, record_dir: Path, params: HoldParams, cand_cfg, max_frames, out_dir):
    d = record_dir / "runs" / scene
    records = [json.loads(line) for line in open(d / "cache_index.jsonl", encoding="utf-8")]
    with open(d / "scale_debug.csv", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    if len(records) != len(csv_rows):
        raise RuntimeError(f"{scene}: jsonl {len(records)} rows vs csv {len(csv_rows)} rows")
    if max_frames:
        records = records[:max_frames]
        csv_rows = csv_rows[:max_frames]

    fails = {k: [] for k in "SCKLD"}
    max_abs = {"C": 0.0, "K": 0.0, "S_s_final": 0.0, "L_s_final": 0.0}
    st_open = ScaleState()
    st_closed = ScaleState()
    hood_cache = {}
    out_rows = []
    debug_rows = []  # CSV-string rows for record_metrics

    for i, rec in enumerate(records):
        fid = rec["frame_id"]
        if fid != i or int(csv_rows[i]["frame_id"]) != fid:
            raise RuntimeError(f"{scene}: frame order mismatch at row {i}")

        # --- S: open loop -------------------------------------------------------------
        step_o = update_scale_state(st_open, rec["s_candidate"], rec["confidence"], params)
        if (step_o.action != rec["action"] or step_o.mode != rec["mode"]
                or step_o.s_final != rec["s_final"]):
            fails["S"].append(fid)
            if step_o.s_final is not None and rec["s_final"] is not None:
                max_abs["S_s_final"] = max(max_abs["S_s_final"],
                                           abs(step_o.s_final - rec["s_final"]))

        # --- cached inputs -----------------------------------------------------------
        with np.load(d / "cache" / f"{fid:06d}.npz", allow_pickle=False) as x:
            anchor_z = x["anchor_z"]
            anchor_rel = x["anchor_relative_depth"]
            road_packed = x["road_packed"]
            h0, w0 = (int(v) for v in x["mask_shape"])
        input_hash = sha256_bytes(anchor_z.tobytes() + anchor_rel.tobytes()
                                  + road_packed.tobytes())
        road = (np.unpackbits(road_packed, count=h0 * w0).reshape(h0, w0)
                .astype(np.uint8) * 255)
        hh = rec["hood_sha256"]
        if hh not in hood_cache:
            hood_path = d / "hood" / f"{hh}.npz"
            with np.load(hood_path, allow_pickle=False) as z:
                hood_cache[hh] = z["soft"]
        mask_score, road_pixels = mask_visibility_score_with_prior(road, hood_cache[hh])

        # --- K: candidate --------------------------------------------------------------
        cand = video_candidate(anchor_z, anchor_rel, cand_cfg)
        if (cand is None) != (rec["s_candidate"] is None) or (
                cand is not None and cand != rec["s_candidate"]):
            fails["K"].append(fid)
            if cand is not None and rec["s_candidate"] is not None:
                max_abs["K"] = max(max_abs["K"], abs(cand - rec["s_candidate"]))

        # --- C: confidence with the closed-loop state's s_final (before the update) -----
        # --- L: closed loop -------------------------------------------------------------
        step_c, conf, s_temp = step_with_confidence(
            st_closed, cand, int(rec["lane_pixels"]), mask_score, float(rec["hood_conf"]),
            params)
        if conf != rec["confidence"]:
            fails["C"].append(fid)
            max_abs["C"] = max(max_abs["C"], abs(conf - rec["confidence"]))
        if (step_c.action != rec["action"] or step_c.mode != rec["mode"]
                or step_c.s_final != rec["s_final"]):
            fails["L"].append(fid)
            if step_c.s_final is not None and rec["s_final"] is not None:
                max_abs["L_s_final"] = max(max_abs["L_s_final"],
                                           abs(step_c.s_final - rec["s_final"]))

        # --- D: 6-decimal CSV ------------------------------------------------------------
        s_lane = lane_visibility_score(int(rec["lane_pixels"]), params.target_lane_pixels)
        mine = {
            "mode": step_c.mode, "update_action": step_c.action,
            "s_candidate": f6(cand), "s_final": f6(step_c.s_final),
            "confidence": f6(conf), "score_lane_visibility": f6(s_lane),
            "score_temporal_scale_stability": f6(s_temp),
            "score_mask_visibility": f6(mask_score), "road_pixels": str(road_pixels),
            "geo_points_num": str(len(anchor_z)),
        }
        bad_cols = [k for k, v in mine.items() if csv_rows[i][k] != v]
        if bad_cols:
            fails["D"].append((fid, bad_cols))
        debug_rows.append(dict(frame_id=str(fid), **mine))

        out_rows.append({
            "frame_id": fid, "s_candidate": "" if cand is None else repr(cand),
            "confidence": repr(conf), "score_mask_visibility": repr(mask_score),
            "score_temporal_scale_stability": repr(s_temp),
            "mode": step_c.mode, "action": step_c.action,
            "s_final": "" if step_c.s_final is None else repr(step_c.s_final),
            "jump_ratio": "" if step_c.jump_ratio is None else repr(step_c.jump_ratio),
            "S_ok": int(fid not in fails["S"][-1:]),
            "K_ok": int(fid not in fails["K"][-1:]),
            "C_ok": int(fid not in fails["C"][-1:]),
            "L_ok": int(fid not in fails["L"][-1:]),
            "D_ok": int(not bad_cols),
            "cache_input_sha256": input_hash,
        })
        if (i + 1) % 500 == 0:
            LOG.info("%s: %d/%d frames", scene, i + 1, len(records))

    per_frame = out_dir / "per_frame" / f"{scene}.csv"
    per_frame.parent.mkdir(exist_ok=True)
    with open(per_frame, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    metrics = record_metrics(debug_rows)
    return {
        "frames": len(records),
        "fail_counts": {k: len(v) for k, v in fails.items()},
        "first_fails": {k: v[:10] for k, v in fails.items()},
        "max_abs_diff": max_abs,
        "hood_priors": len(hood_cache),
    }, metrics


def compare_metrics(mine, ref_row):
    out = {}
    for k, v in mine.items():
        r = parse_summary_value(ref_row[k])
        if isinstance(v, bool) or isinstance(r, bool) or v is None or r is None:
            ok = v == r
        elif isinstance(r, int) and isinstance(v, int):
            ok = v == r
        else:
            ok = float(v) == float(r)
        out[k] = {"mine": v, "ref": r, "ok": bool(ok)}
    return out


# ----------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/experiments/t4_hold_reproduction.yaml")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)

    cfg = load_yaml(REPO / args.config)
    method_cfg = load_yaml(REPO / cfg["method_config"])
    params = HoldParams.from_mapping(method_cfg["hold"])
    paths = load_yaml(REPO / "configs/paths.yaml")
    smoke = bool(args.scenes) or bool(args.max_frames)
    name = args.name or ("t4_hold_smoke" if smoke else "t4_hold_reproduction")
    out_dir = make_run_dir(REPO / paths["outputs_root"], name)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])

    ref = cfg["reference"]
    record_dir = Path(ref["record_dir"])
    scenes = args.scenes or ref["scenes"]

    # input integrity: fixed hashes in the config, then per-scene record files
    inputs = {}
    fixed = {"full_manifest.json": ref["full_manifest_sha256"],
             "cross_scene_summary.csv": ref["summary_csv_sha256"]}
    for fn, want in fixed.items():
        got = sha256_file(record_dir / fn)
        if got != want:
            raise RuntimeError(f"{fn}: SHA256 {got} != configured {want}")
        inputs[str(record_dir / fn)] = got
    full_manifest = json.load(open(record_dir / "full_manifest.json", encoding="utf-8"))
    script_hashes = [v for k, v in full_manifest["source_sha256"].items()
                     if k.endswith("test_full_system_video_scale_stable.py")]
    if script_hashes != [ref["legacy_script_sha256"]]:
        raise RuntimeError(f"record was not produced by the configured legacy script: "
                           f"{script_hashes}")
    rec_args = full_manifest["protocol"]["args"]
    legacy_param_map = {k: rec_args[k] for k in method_cfg["hold"]}
    if HoldParams.from_mapping(legacy_param_map) != params:
        raise RuntimeError(f"method config differs from the record's args: {legacy_param_map}")
    if int(rec_args["min_scale_points"]) != int(cfg["candidate"]["min_ratios"]):
        raise RuntimeError("min_ratios differs from the record's min_scale_points")
    if list(full_manifest["protocol"]["confidence_weights"]) != method_cfg["confidence_weights"]:
        raise RuntimeError("confidence weights differ from the record")
    for s in scenes:
        for fn in ("cache_index.jsonl", "scale_debug.csv", "manifest.json"):
            p = record_dir / "runs" / s / fn
            inputs[str(p)] = sha256_file(p)
    with open(out_dir / "input_sha256.json", "x", encoding="utf-8") as f:
        json.dump(inputs, f, indent=2)

    dump_yaml({"experiment": cfg, "method": method_cfg,
               "args": {"scenes": scenes, "max_frames": args.max_frames, "smoke": smoke}},
              out_dir / "config.yaml")
    manifest = build_manifest(
        run_name=name, argv=sys.argv, config={"experiment": cfg, "method": method_cfg,
                                               "scenes": scenes,
                                               "max_frames": args.max_frames},
        repo_root=REPO,
        extra={"input_record_dir": str(record_dir),
               "input_record_manifest_sha256": ref["full_manifest_sha256"],
               "smoke": smoke})

    t0 = time.time()
    with open(record_dir / "cross_scene_summary.csv", encoding="utf-8-sig", newline="") as f:
        summary_ref = {r["scene"]: r for r in csv.DictReader(f)}
    report = {"scenes": {}, "acceptance": cfg["acceptance"], "smoke": smoke}
    metrics_rows = []
    all_ok = True
    for s in scenes:
        LOG.info("scene %s", s)
        res, metrics = run_scene(s, record_dir, params, cfg["candidate"], args.max_frames,
                                 out_dir)
        if not args.max_frames:
            mcmp = compare_metrics(metrics, summary_ref[s])
            res["M_ok"] = all(v["ok"] for v in mcmp.values())
            res["M_fail_keys"] = [k for k, v in mcmp.items() if not v["ok"]]
        else:
            mcmp = None
            res["M_ok"] = None
        res["pass"] = all(n == 0 for n in res["fail_counts"].values()) and res["M_ok"] is not False
        all_ok &= res["pass"]
        report["scenes"][s] = res
        metrics_rows.append({"scene": s, **{k: ("" if v is None else v)
                                            for k, v in metrics.items()}})
        LOG.info("%s: fails %s, metrics ok %s", s, res["fail_counts"], res["M_ok"])
    report["all_pass"] = bool(all_ok)
    report["total_frames"] = sum(r["frames"] for r in report["scenes"].values())
    report["elapsed_s"] = round(time.time() - t0, 1)

    with open(out_dir / "metrics.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0]))
        w.writeheader()
        w.writerows(metrics_rows)
    with open(out_dir / "report.json", "x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    manifest["extra"]["result"] = {"all_pass": report["all_pass"],
                                   "total_frames": report["total_frames"]}
    write_manifest(out_dir, finalize_manifest(manifest, "completed"))
    LOG.info("ALL PASS: %s (%d frames) -> %s", all_ok, report["total_frames"], out_dir)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
