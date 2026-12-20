"""gamma-0a exploratory diagnostic: composition of the primary 3 s events (oncoming traffic, lateral offset).

Post-hoc analysis recorded in ``docs/gamma/gamma0a_results.md`` Section 5 (D-A32). Its thresholds were chosen after
the gamma-0a result was seen; it never changes the pre-registered verdict. Reads one completed ``run_gamma0a.py``
run (events.csv, summary.json, manifest.json; hashes recorded) and the AV2 train metadata of the logs that have
events (labels only, through ``data/av2_meta.py``).

Per event (primary variant, TTC threshold 3 s), over the track's annotation rows between event start and end:
- median |relative yaw| of the cuboid in the egovehicle frame (oncoming: > 150 deg);
- median |y_E| of the cuboid centre (lateral offset from the egovehicle x axis);
- toward = v_c - ego speed (approximate object speed toward the camera).

Usage (env with pandas + pyarrow, e.g. mg-ff3d):
    python scripts/diag_gamma0a_events.py --run outputs/<..._gamma0a_av2_train>

Output: outputs/<YYYYMMDD-HHMMSS>_gamma0a_events_diag/ manifest.json, config.yaml, run.log, input_sha256.json,
    event_features.csv, summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data import av2_meta  # noqa: E402
from metric_grounding.eval import gamma0a_ttc as g  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

ONCOMING_DEG = 150.0
LATERAL_LIMITS_M = (0.5, 1.0, 1.5)
TOWARD_BINS = (-0.5, 0.5, 2.0)


def event_features(meta: av2_meta.LogMeta, track: str, start_ns: int, end_ns: int) -> tuple:
    """(median |relative yaw| deg, median |y_E| m) of one track between two timestamps (inclusive)."""
    s = (meta.track == track) & (meta.ann_ts >= start_ns) & (meta.ann_ts <= end_ns)
    if not np.any(s):
        raise ValueError(f"{meta.log_id}: no rows for track {track} in [{start_ns}, {end_ns}]")
    return (float(np.median(g.abs_yaw_deg(meta.q_obj[s]))),
            float(np.median(np.abs(meta.t_obj[s, 1]))))


def main(argv=None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run)
    if not run.is_absolute():
        run = REPO / run
    m_in = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if m_in["status"] != "completed" or m_in["config"]["name"] != "gamma0a" or m_in["config"]["run"]["limit_logs"]:
        raise SystemExit(f"{run}: not a completed full gamma-0a run")
    paths = load_yaml(REPO / "configs/paths.yaml")
    root = av2_meta.check_allowed(paths[m_in["config"]["data"]["paths_key"]])

    run_dir = make_run_dir(REPO / paths["outputs_root"], "gamma0a_events_diag")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("gamma0a_diag")
    cfg = {"input_run": str(run), "variant": "primary", "ttc_threshold_s": 3.0, "oncoming_deg": ONCOMING_DEG,
           "lateral_limits_m": list(LATERAL_LIMITS_M), "toward_bins_mps": list(TOWARD_BINS), "data_root": str(root)}
    dump_yaml(cfg, run_dir / "config.yaml")
    inputs = {str(run / f): sha256_file(run / f) for f in ("manifest.json", "summary.json", "events.csv")}
    (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
    manifest = build_manifest(run_name="gamma0a_events_diag", argv=sys.argv, config=cfg, repo_root=REPO,
                              extra={"input_sha256_sha256": sha256_file(run_dir / "input_sha256.json")})
    status, summary = "failed", {}
    try:
        e = pd.read_csv(run / "events.csv")
        p = e[(e.variant == "primary") & (e.ttc_threshold_s == 3.0)].copy().reset_index(drop=True)
        p["toward_mps"] = p.v_c_mps - p.ego_speed_mps
        yaw, lat = np.full(len(p), np.nan), np.full(len(p), np.nan)
        for lid, idx in p.groupby("log_id").groups.items():
            meta = av2_meta.load_log(root, lid, m_in["config"]["data"]["camera"])
            for i in idx:
                yaw[i], lat[i] = event_features(meta, p.at[i, "track_uuid"], int(p.at[i, "start_ns"]),
                                                int(p.at[i, "end_ns"]))
        p["abs_rel_yaw_deg"], p["abs_lat_m"] = yaw, lat
        p["oncoming"] = p.abs_rel_yaw_deg > ONCOMING_DEG
        p.to_csv(run_dir / "event_features.csv", index=False)

        def cnt(df):
            return {"events": int(len(df)), "logs": int(df.log_id.nunique())}

        edges = [-np.inf, *TOWARD_BINS, np.inf]
        toward = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = p[(p.toward_mps >= lo) & (p.toward_mps < hi)]
            toward[f"[{lo:g},{hi:g})"] = dict(cnt(s), median_abs_rel_yaw_deg=float(s.abs_rel_yaw_deg.median()),
                                              share_oncoming=float(s.oncoming.mean()) if len(s) else None,
                                              median_abs_lat_m=float(s.abs_lat_m.median()))
        rows = {"primary": cnt(p), "non_oncoming": cnt(p[~p.oncoming]), "oncoming": cnt(p[p.oncoming])}
        for lim in LATERAL_LIMITS_M:
            rows[f"lat_lt_{lim:g}"] = cnt(p[p.abs_lat_m < lim])
            rows[f"lat_lt_{lim:g}_non_oncoming"] = cnt(p[(p.abs_lat_m < lim) & ~p.oncoming])
        summary = {"n_events": int(len(p)), "share_oncoming": float(p.oncoming.mean()),
                   "median_abs_lat_m": float(p.abs_lat_m.median()), "by_toward_mps": toward, "tightened": rows}
        log.info("%s", json.dumps(summary))
        status = "completed"
    finally:
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("done %s (%s)", run_dir, status)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
