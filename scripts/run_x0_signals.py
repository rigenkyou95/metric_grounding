"""X0 method stage: ego-corridor near distance, road-contact signal and optical expansion (GT guard, CPU).

Plan ``docs/x0/x0_precheck_plan.md`` v3 Sections 2.3, 3.2, 3.3 and 7 (D-A29), config
``configs/experiments/x0_precheck.yaml``, geometry in ``verify/x0_corridor.py``. One run per dataset.

Inputs (method side only):
- DDAD: the development rows of the frame-list run (intrinsics, calibration height / pitch / roll), the preliminary
  TwinLiteNet++ road masks (Q-c option 1) and the seven depth runs (``<scene>/<sample_idx:04d>.npz``, key ``depth``).
- KITTI: the frame list and road masks of the T6 sequence-input run, the KITTI calibration (``P_rect_02``), the M4
  flow road plane (``per_frame.csv``, gap 1), the gap-1 dense SEA-RAFT flow (SHA256 checked against ``pairs.csv``)
  and the seven depth runs (``<drive>/<frame>.npy``). Frame t uses frames t and t - 1 only (causal).

Every worker runs inside ``GroundTruthGuard``: DDAD with ``data/ddad_guard.ddad_guard_lists`` (LiDAR, scene JSON /
poses, official GT, evaluation runs); KITTI with ``data/seq_inputs.method_guard_paths`` (Velodyne, OXTS, legacy
results, monodepth2 GT, every output run except the inputs and this run) plus the annotated depth zip. The
evaluation package cannot be imported.

Usage (mg-repro):
    python scripts/run_x0_signals.py --dataset kitti --workers 4
    python scripts/run_x0_signals.py --dataset ddad --workers 4
    smoke: add --limit-groups 2 (the first two scenes / drives in sorted order; run name ends in _smoke)

Output: outputs/<YYYYMMDD-HHMMSS>_x0_signals_<dataset>_dev[_smoke]/ manifest.json, config.yaml, run.log,
    input_sha256.json, signals_per_frame.csv (one row per frame and variant)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.data.ddad_guard import ddad_guard_lists  # noqa: E402
from metric_grounding.data.kitti_calib import load_kitti_calib  # noqa: E402
from metric_grounding.data.seq_inputs import method_guard_paths  # noqa: E402
from metric_grounding.geometry.plane import pitch_roll_from_normal  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.gt_guard import GroundTruthGuard  # noqa: E402
from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402
from metric_grounding.verify import x0_corridor as xc  # noqa: E402

CONFIG = "configs/experiments/x0_precheck.yaml"
PROTOCOL = "configs/protocols/kitti_seq_v1.yaml"
NAN = float("nan")
FIELDS = (["dataset", "group", "frame", "variant", "time_rank", "height", "width",
           "f1_valid", "f1_reason", "f1_n_pixels", "f1_nx", "f1_ny", "f1_nz", "f1_c", "f1_s", "f1_pitch_deg",
           "f1_roll_deg", "b_s1", "indep_source", "indep_nx", "indep_ny", "indep_nz", "indep_c",
           "corridor_plane", "d_hat", "n_window_px", "n_corridor", "win_u_median", "win_v_median",
           "d_hat_indep", "d_hat_h03", "d_hat_bin1", "b_raw",
           "tau_occ", "dv_max", "contact_gap_px"] + [f"n_col_{r}" for r in xc.CONTACT_REASONS]
          + ["n_contact_columns", "u_contact", "v_contact", "d_contact", "d_fm_road", "s_c", "s_int", "s_plane",
             "s_c_abstain", "d_contact_zero", "s_c_zero"]
          + [f"n_col_v3_{r}" for r in xc.CONTACT_REASONS]
          + ["n_contact_columns_v3", "d_contact_v3", "s_c_v3", "s_c_v3_abstain",
             "frame_s", "n_exp", "log_e_hat", "log_r_fm", "s_exp", "s_exp_abstain"])
_GUARD = None


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def corridor_variants(G: dict):
    base = xc.Corridor(**G["corridor"])
    sens = {k: dataclasses.replace(base, **v) for k, v in G["sensitivity"].items()}
    return base, sens, xc.Support(**G["support"])


def guard_lists(paths: dict, cfg: dict, dataset: str, run_dir: Path):
    """Forbidden (dirs, files) of the method stage of one dataset."""
    out_root = REPO / paths["outputs_root"]
    if dataset == "ddad":
        dirs, files = ddad_guard_lists(paths, out_root)
        D = cfg["inputs"]["ddad"]
        keep = {Path(k).resolve() for k in [run_dir, REPO / D["frames_run"], REPO / D["road_masks"],
                                             *[REPO / p for p in D["depth_runs"].values()]]}
        dirs, files = list(dirs), list(files)
        for p in sorted(out_root.iterdir()) if out_root.is_dir() else []:   # every other run under outputs/
            if p.resolve() not in keep:
                (dirs if p.is_dir() else files).append(p)
    else:
        I = cfg["inputs"]["kitti"]
        keep = [run_dir, REPO / I["seq_inputs"], REPO / I["flow_run"], REPO / I["m4_run"],
                *[REPO / p for p in I["depth_runs"].values()]]
        dirs, files = method_guard_paths(paths, load_yaml(REPO / PROTOCOL), out_root, keep=keep)
    files = list(files)
    files.append(Path(paths["e2_0"]["kitti_depth_annotated_zip"]))
    return [str(x) for x in dirs], [str(x) for x in files]


def _init_worker(dirs, files):
    global _GUARD
    _GUARD = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    _GUARD.__enter__()


def unpack_mask(z) -> np.ndarray:
    h, w = (int(x) for x in z["shape"])
    return np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)


def kitti_indep_plane(m4: dict, gate: dict, height: float):
    """(plane, source): M4 pitch / roll if the gate passes, else zero pitch / roll (plan 2.3)."""
    try:
        ok = (int(m4.get("m4_valid", "0") or 0) == 1
              and abs(float(m4["m4_pitch_deg"])) <= gate["pitch_abs_max_deg"]
              and float(m4["m4_std_pitch_deg"]) <= gate["std_pitch_max_deg"]
              and abs(float(m4["m4_roll_deg"])) <= gate["roll_abs_max_deg"])
    except (KeyError, ValueError):
        ok = False
    if ok:
        return xc.plane_from_pitch_roll(math.radians(float(m4["m4_pitch_deg"])),
                                        math.radians(float(m4["m4_roll_deg"])), height), "m4"
    return xc.plane_from_pitch_roll(0.0, 0.0, height), "zero_fallback"


def abstain_reason(sig: dict, min_columns: int) -> str:
    if sig["n_contact_columns"] < min_columns:
        return "few_contact_columns"
    if not math.isfinite(sig["d_contact"]):
        return "d_contact_invalid"
    return ""


def frame_rows(dataset, group, frame, time_rank, depths, road, intr, indep, indep_src, zero_plane, M, cor, sens,
               sup, height_cal, flow=None, depths_s=None, frame_s=""):
    """Rows of one frame (all variants). ``depths``: variant -> float32 depth of frame t; ``depths_s``: of t - 1."""
    F1, C, E = M["f1"], M["contact"], M["expansion"]
    stride = int(F1["stride"][dataset])
    fid = f"{group}/{frame}"
    out = []
    for v, depth in depths.items():
        H, W = depth.shape
        if road.shape != depth.shape:
            raise RuntimeError(f"{fid}: road mask {road.shape} differs from depth {depth.shape}")
        f1 = xc.fm_road_plane(depth, road, intr, int(F1["min_road_pixels"]), int(F1["lmeds_samples"]),
                              int(F1["lmeds_seed"]), fid, stride)
        row = {k: "" for k in FIELDS}
        row.update(dataset=dataset, group=group, frame=frame, variant=v, time_rank=time_rank, height=H, width=W,
                   f1_valid=f1["valid"], f1_reason=f1.get("reason", ""), f1_n_pixels=f1["n_pixels"],
                   indep_source=indep_src, indep_nx=indep[0][0], indep_ny=indep[0][1], indep_nz=indep[0][2],
                   indep_c=indep[1])
        fm_plane = None
        if f1["valid"]:
            fm_plane = (f1["n"], f1["c"])
            phi, psi = pitch_roll_from_normal(f1["n"])
            s = height_cal / f1["c"]
            row.update(f1_nx=f1["n"][0], f1_ny=f1["n"][1], f1_nz=f1["n"][2], f1_c=f1["c"], f1_s=s,
                       f1_pitch_deg=math.degrees(phi), f1_roll_deg=math.degrees(psi), b_s1=-math.log(s))
        cplane = fm_plane if fm_plane is not None else indep
        row["corridor_plane"] = "f1" if fm_plane is not None else "indep_fallback"
        X, rr, cc = xc.backproject(depth, intr)
        area = H * W
        h_c = xc.heights_above_plane(X, *cplane)
        near = xc.near_from_points(X, rr, cc, h_c, cor, sup, area)
        h_i = xc.heights_above_plane(X, *indep)
        row["d_hat_indep"] = xc.near_from_points(X, rr, cc, h_i, cor, sup, area)["d_hat"]
        row["d_hat_h03"] = xc.near_from_points(X, rr, cc, h_c, sens["h03"], sup, area)["d_hat"]
        row["d_hat_bin1"] = xc.near_from_points(X, rr, cc, h_c, sens["bin1"], sup, area)["d_hat"]
        del X, h_c, h_i
        d = near["d_hat"]
        row.update(d_hat=d, n_window_px=len(near["rows"]), n_corridor=near["n_corridor"])
        if not math.isfinite(d):
            row.update(s_c_abstain="no_obstacle", s_c_v3_abstain="no_obstacle", s_exp_abstain="no_obstacle", b_raw=NAN)
            out.append(row)
            continue
        row.update(win_u_median=float(np.median(near["cols"])), win_v_median=float(np.median(near["rows"])),
                   b_raw=math.log(d))
        scans = {rule: xc.contact_scan(near["rows"], near["cols"], depth, road, d, intr["fy"],
                                       int(C["k_road"][dataset]), float(C["h_skip_m"]), int(C["extra_px"]), rule)
                 for rule in (C["rule"], C["control_rule"])}
        scan = scans[C["rule"]]
        gap = scan["gap"][np.isfinite(scan["gap"])]
        row.update(tau_occ=scan["tau_occ"], dv_max=scan["dv_max"],
                   contact_gap_px=float(np.median(gap)) if gap.size else NAN,
                   **{f"n_col_{r}": n for r, n in scan["counts"].items()})
        sig = xc.contact_signal(scan, d, intr, indep, fm_plane, int(C["min_columns"]))
        row.update(n_contact_columns=sig["n_contact_columns"], u_contact=sig["u_contact"], v_contact=sig["v_contact"],
                   d_contact=sig["d_contact"], d_fm_road=sig["d_fm_road"], s_c=sig["S_c"], s_int=sig["S_int"],
                   s_plane=sig["S_plane"])
        row["s_c_abstain"] = abstain_reason(sig, int(C["min_columns"]))
        s3 = scans[C["control_rule"]]
        sig3 = xc.contact_signal(s3, d, intr, indep, fm_plane, int(C["min_columns"]))
        row.update(n_contact_columns_v3=sig3["n_contact_columns"], d_contact_v3=sig3["d_contact"], s_c_v3=sig3["S_c"],
                   s_c_v3_abstain=abstain_reason(sig3, int(C["min_columns"])),
                   **{f"n_col_v3_{r}": n for r, n in s3["counts"].items()})
        if zero_plane is not None:
            z = xc.contact_signal(scan, d, intr, zero_plane, None, int(C["min_columns"]))
            row.update(d_contact_zero=z["d_contact"], s_c_zero=z["S_c"])
        if dataset != "kitti":
            row["s_exp_abstain"] = "not_kitti"
        else:
            row["frame_s"] = frame_s
            if flow is None or depths_s is None:
                row["s_exp_abstain"] = "no_pair"
            else:
                ex = xc.expansion_signal(near["rows"], near["cols"], flow[0], flow[1], depth, depths_s[v],
                                         float(E["cycle_max_px"]), int(E["min_points"]), float(E["min_span_px"]),
                                         float(E["huber_delta_px"]))
                row.update(n_exp=ex["n_exp"], log_e_hat=ex["log_e_hat"], log_r_fm=ex["log_r_fm"], s_exp=ex["S_exp"])
                if not math.isfinite(ex["S_exp"]):
                    row["s_exp_abstain"] = "too_few_points_or_span"
        out.append(row)
    return out


def work(job):
    """One scene (DDAD) or drive (KITTI)."""
    ds, group, cfg = job["dataset"], job["group"], job["cfg"]
    M = cfg["method"]
    cor, sens, sup = corridor_variants(cfg["geometry"])
    hashes, rows = {}, []

    def load(p: Path) -> bytes:
        b = p.read_bytes()
        hashes[str(p)] = sha256_bytes(b)
        return b

    if ds == "ddad":
        for fr in job["frames"]:
            sid = f"{int(fr['sample_idx']):04d}"
            with np.load(io.BytesIO(load(Path(job["masks"]) / group / f"{sid}.npz"))) as z:
                road = unpack_mask(z)
            depths = {}
            for v, rd in job["depth_runs"].items():
                with np.load(io.BytesIO(load(Path(rd) / group / f"{sid}.npz"))) as z:
                    depths[v] = z["depth"].astype(np.float32)
            intr = {k: float(fr[k]) for k in ("fx", "fy", "cx", "cy")}
            if float(fr.get("skew", 0.0) or 0.0) != 0.0:
                raise RuntimeError(f"{group}/{sid}: non-zero skew")
            H = float(fr["cam_height_m"])
            indep = xc.plane_from_pitch_roll(math.radians(float(fr["cam_pitch_deg"])),
                                             math.radians(float(fr["cam_roll_deg"])), H)
            rows += frame_rows(ds, group, fr["sample_idx"], fr["time_rank"], depths, road, intr, indep, "calibration",
                               None, M, cor, sens, sup, H)
    else:
        H = float(M["independent_plane"]["kitti"]["height_m"])
        gate = M["independent_plane"]["kitti"]["m4_gate"]
        zero = xc.plane_from_pitch_roll(0.0, 0.0, H)
        intr = job["intr"]
        prev = {}
        for fr in job["frames"]:
            with np.load(io.BytesIO(load(Path(job["seq_inputs"]) / group / "masks" / f"{fr}.npz"))) as z:
                road = z["road"] > 0
            depths = {v: np.load(io.BytesIO(load(Path(rd) / group / f"{fr}.npy"))).astype(np.float32)
                      for v, rd in job["depth_runs"].items()}
            indep, src = kitti_indep_plane(job["m4"].get(fr, {}), gate, H)
            pair = job["pairs"].get(fr)
            flow, depths_s, fs = None, None, ""
            if pair is not None:
                fs = pair["frame_s"]
                p = Path(job["flow_run"]) / group / "dense_g1" / f"{fr}.npz"
                b = load(p)
                if hashes[str(p)] != pair["sha256"]:
                    raise RuntimeError(f"{p}: SHA256 differs from pairs.csv")
                with np.load(io.BytesIO(b)) as z:
                    flow = (z["flow_ts"].astype(np.float32), z["flow_st"].astype(np.float32))
                if prev.get("frame") == fs:
                    depths_s = prev["depths"]
                else:
                    depths_s = {v: np.load(io.BytesIO(load(Path(rd) / group / f"{fs}.npy"))).astype(np.float32)
                                for v, rd in job["depth_runs"].items()}
            rows += frame_rows(ds, group, fr, "", depths, road, intr, indep, src, zero, M, cor, sens, sup, H,
                               flow, depths_s, fs)
            prev = {"frame": fr, "depths": depths}
    blocked = list(_GUARD.blocked) if _GUARD is not None else []
    ev = any(m.startswith("metric_grounding.eval") for m in sys.modules)
    return f"{group}#{job.get('chunk', 0)}", rows, hashes, blocked, ev


def build_jobs(ds: str, C: dict, paths: dict, inputs: dict, limit: int):
    I = C["inputs"][ds]
    variants = list(C["variants"]["all"])
    if sorted(variants) != sorted(I["depth_runs"]):
        raise SystemExit("variants.all differs from the depth runs")
    depth_runs = {v: str((REPO / I["depth_runs"][v]).resolve()) for v in variants}
    for rd in depth_runs.values():
        completed(Path(rd))
        inputs[str(Path(rd) / "manifest.json")] = sha256_file(Path(rd) / "manifest.json")
    jobs = []
    if ds == "ddad":
        fdir, mdir = (REPO / I["frames_run"]).resolve(), (REPO / I["road_masks"]).resolve()
        fman = completed(fdir)
        fsha = sha256_file(fdir / "frames.csv")
        if fman["extra"]["frames_csv_sha256"] != fsha:
            raise SystemExit("frames.csv changed")
        completed(mdir)
        mcfg = load_yaml(mdir / "config.yaml")
        if mcfg["frames_csv_sha256"] != fsha or mcfg["role"] != "development":
            raise SystemExit("mask run is not for the development frames of this frame list")
        for v, rd in depth_runs.items():
            c = load_yaml(Path(rd) / "config.yaml")
            if c["frames_csv_sha256"] != fsha or c["role"] != "development" or f"{c['model']}_{c['camera']}" != v:
                raise SystemExit(f"{rd}: not the development run of {v}")
        inputs.update({str(fdir / "frames.csv"): fsha, str(mdir / "manifest.json"): sha256_file(mdir / "manifest.json")})
        rows = [r for r in read_csv(fdir / "frames.csv") if r["role"] == "development"]
        by = {}
        for r in rows:
            by.setdefault(r["scene"], []).append(r)
        if len(rows) != int(I["frames"]) or len(by) != int(I["scenes"]):
            raise SystemExit(f"unexpected DDAD development frames / scenes: {len(rows)} / {len(by)}")
        ids = [f"{r['scene']}/{r['sample_idx']}" for r in rows]
        for sc in sorted(by)[:limit or None]:
            frs = sorted(by[sc], key=lambda r: int(r["time_rank"]))
            jobs.append({"dataset": ds, "group": sc, "frames": frs, "masks": str(mdir), "depth_runs": depth_runs,
                         "cfg": C})
        return jobs, ids, depth_runs
    seq, flow_dir, m4_dir = ((REPO / I[k]).resolve() for k in ("seq_inputs", "flow_run", "m4_run"))
    for d in (flow_dir, m4_dir):
        completed(d)
        inputs[str(d / "manifest.json")] = sha256_file(d / "manifest.json")
    ids = [x.strip() for x in (seq / "frames.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(ids) != int(I["frames"]):
        raise SystemExit("unexpected number of KITTI frames")
    inputs[str(seq / "frames.txt")] = sha256_file(seq / "frames.txt")
    inputs[str(m4_dir / "per_frame.csv")] = sha256_file(m4_dir / "per_frame.csv")
    m4 = {}
    for r in read_csv(m4_dir / "per_frame.csv"):
        if r["gap"] == "1":
            m4.setdefault(r["drive"], {})[r["frame"]] = {k: r[k] for k in ("m4_valid", "m4_pitch_deg", "m4_roll_deg",
                                                                          "m4_std_pitch_deg")}
    by = {}
    for fid in ids:
        dr, fr = fid.split("/")
        by.setdefault(dr, []).append(fr)
    root = Path(paths["kitti_raw_root"])
    for dr in sorted(by)[:limit or None]:
        pcsv = flow_dir / dr / "pairs.csv"
        inputs[str(pcsv)] = sha256_file(pcsv)
        pairs = {r["frame_t"]: {"frame_s": r["frame_s"], "sha256": r["dense_sha256"]}
                 for r in read_csv(pcsv) if r["gap"] == "1"}
        cal = root / dr[:10]
        for f in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt"):
            inputs[str(cal / f)] = sha256_file(cal / f)
        intr = load_kitti_calib(cal).intrinsics()
        for ci, frs in enumerate(chunks(sorted(by[dr], key=int), int(I["chunk_frames"]))):
            jobs.append({"dataset": ds, "group": dr, "chunk": ci, "frames": frs, "seq_inputs": str(seq),
                         "flow_run": str(flow_dir), "pairs": pairs, "m4": m4.get(dr, {}), "depth_runs": depth_runs,
                         "intr": intr, "cfg": C})
    return jobs, ids, depth_runs


def chunks(items, size: int):
    """Consecutive blocks of at most ``size`` items (size <= 0: one block). Every frame t reads frame t - 1
    itself when it is the first of its block, so the rows do not depend on the blocking."""
    items = list(items)
    if size <= 0 or len(items) <= size:
        return [items]
    return [items[i:i + size] for i in range(0, len(items), size)]


def sort_rows(rows, variants):
    """Deterministic order of the output rows: group, frame (as integer), variant in config order."""
    order = {v: i for i, v in enumerate(variants)}
    return sorted(rows, key=lambda r: (r["group"], int(r["frame"]), order[r["variant"]]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["ddad", "kitti"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-groups", type=int, default=0, help="smoke: only the first N scenes / drives")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    ds = a.dataset
    name = a.name or f"x0_signals_{ds}_dev" + ("_smoke" if a.limit_groups else "")
    Cm = C["method"]["contact"]
    if (float(Cm["plane_min_angle_deg"]), list(map(float, Cm["plane_depth_range_m"]))) != (0.5, [0.5, 200.0]):
        raise SystemExit("contact plane limits differ from the CLAUDE.md constants used in verify/x0_corridor")
    if int(C["geometry"]["hood_rows"][ds]) != 0:
        raise SystemExit("hood_rows other than 0 is not implemented")
    inputs = {}
    jobs, ids, depth_runs = build_jobs(ds, C, paths, inputs, a.limit_groups)
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()])
    log = logging.getLogger("x0_signals")
    rc = {"stage": "x0_signals", "dataset": ds, "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG),
          "geometry": C["geometry"], "method": C["method"], "inputs": C["inputs"][ds], "depth_runs": depth_runs,
          "groups": sorted({j["group"] for j in jobs}), "jobs": len(jobs), "limit_groups": a.limit_groups,
          "preliminary_inputs": ["road_masks"] if ds == "ddad" else []}
    dump_yaml(rc, run_dir / "config.yaml")
    dirs, files = guard_lists(paths, C, ds, run_dir)
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO)
    status, rows, blocked, ev_any = "failed", [], [], False
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dirs, files)) as ex:
            for g, rws, hs, bl, ev in ex.map(work, jobs):
                rows += rws
                inputs.update(hs)
                blocked += bl
                ev_any |= ev
                log.info("%s done (%d rows)", g, len(rws))
        if blocked or ev_any:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval_imported={ev_any}")
        rows = sort_rows(rows, list(depth_runs))
        n_frames = sum(len(j["frames"]) for j in jobs)
        if len(rows) != n_frames * len(depth_runs):
            raise RuntimeError("row count differs from frames x variants")
        with open(run_dir / "signals_per_frame.csv", "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        used = [f"{r['group']}/{r['frame']}" for r in rows if r["variant"] == list(depth_runs)[0]]
        manifest["frame_list"] = {"count": len(used), "sha256": sha256_lines(used), "full_list_count": len(ids)}
        status = "completed"
    finally:
        cnt = {k: dict(Counter(str(r[k]) for r in rows)) for k in ("corridor_plane", "indep_source", "s_c_abstain",
                                                                  "s_c_v3_abstain", "s_exp_abstain")}
        manifest["extra"] = {"rows": len(rows), "counts": cnt,
                             "gt_guard": {"blocked_open_attempts": blocked, "eval_package_imported": ev_any},
                             **({"signals_csv_sha256": sha256_file(run_dir / "signals_per_frame.csv")}
                                if (run_dir / "signals_per_frame.csv").exists() else {})}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("all done %s (%s)", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
