"""Entry-point tests for X0 (plan docs/x0/x0_precheck_plan.md v3, Section 8): GT guard of the method stage,
one synthetic frame through the method-side row builder, and the evaluation aggregations on synthetic rows."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

GUARD_CODE = r"""
import sys
from pathlib import Path
repo = Path(sys.argv[1]); ds = sys.argv[2]
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_x0_signals as s
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.gt_guard import GroundTruthGuard
paths = load_yaml(repo / "configs" / "paths.yaml")
cfg = load_yaml(repo / s.CONFIG)
out = repo / paths["outputs_root"]
run_dir = out / f"20990101-000000_x0_signals_{ds}_probe"
run_dir.mkdir()
try:
    dirs, files = s.guard_lists(paths, cfg, ds, run_dir)
    g = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    def blocked(p):
        try:
            g.check(p); return False
        except PermissionError:
            return True
    kr = Path(paths["kitti_raw_root"])
    dd = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val" / "000000"
    common = [Path(paths["e2_0"]["kitti_depth_annotated_zip"])]
    if ds == "kitti":
        must = common + [kr / "2011_09_26" / "2011_09_26_drive_0005_sync" / "velodyne_points" / "data" / "0000000000.bin",
                         kr / "2011_09_26" / "2011_09_26_drive_0005_sync" / "oxts" / "data" / "0000000000.txt",
                         out / "20261208-171014_clean_gt_cache" / "x.npz",
                         out / "20261215-155950_r2_kitti_eval_dev" / "decomp_per_frame.csv",
                         out / "20261216-141248_a0_epipolar_signals_dev" / "signals_per_frame.csv"]
        may = [out / "20261208-221505_clean_flow_dev" / "pairs.csv",
               out / "20261209-171517_clean_flow_plane_dev" / "per_frame.csv",
               out / "20261210-172357_clean_fm_unidepth_v2_vitl_kitti_dev" / "x.npy",
               out / "20261208-212106_clean_seq_inputs_dev" / "frames.txt",
               kr / "2011_09_26" / "calib_cam_to_cam.txt", run_dir / "signals_per_frame.csv"]
    else:
        must = common + [dd / "point_cloud" / "LIDAR" / "x.npz", next(dd.glob("scene_*.json")),
                         Path(paths["e3_ddad"]["gt_val_zip"]),
                         out / "20261213-004722_ddad_gt_prelim" / "000000" / "0000.npz",
                         out / "20261213-154735_e3_ddad_eval_dev_prelim" / "per_frame.csv",
                         out / "20261215-024406_r1_ddad_decomp_dev" / "decomp_per_frame.csv",
                         out / "20261216-141248_a0_epipolar_signals_dev" / "signals_per_frame.csv",
                         out / "20261213-155819_e3_ddad_signals_dev_prelim" / "signals_per_frame.csv"]
        may = [dd / "calibration" / "x.json", dd / "rgb" / "CAMERA_01" / "x.png",
               out / "20261213-031423_e3_ddad_unidepth_v2_vitl_K_dev" / "000000" / "0000.npz",
               out / "20261213-153259_e3_ddad_road_masks_dev_prelim" / "000000" / "0000.npz",
               out / "20261213-004712_ddad_frames_prelim" / "frames.csv", run_dir / "signals_per_frame.csv"]
    bad = [str(p) for p in must if not blocked(p)] + ["allowed? " + str(p) for p in may if blocked(p)]
    try:
        with g:
            import metric_grounding.eval.x0_eval  # noqa: F401
        bad.append("eval import allowed")
    except RuntimeError:
        pass
    print("BAD", bad) if bad else print("OK")
finally:
    run_dir.rmdir()
"""


def test_signal_entry_guard_kitti_and_ddad():
    for ds in ("kitti", "ddad"):
        r = subprocess.run([sys.executable, "-c", GUARD_CODE, str(REPO), ds], capture_output=True, text=True)
        assert r.stdout.strip().endswith("OK"), ds + r.stdout + r.stderr


def test_frame_rows_synthetic():
    import run_x0_signals as s
    from metric_grounding.utils.config import load_yaml
    from metric_grounding.verify import x0_corridor as xc
    from test_x0_corridor import FLAT, scene
    C = load_yaml(REPO / s.CONFIG)
    cor, sens, sup = s.corridor_variants(C["geometry"])
    cy = 300.5 - 700.0 * 1.65 / 20.0
    depth, road, intr = scene(20.0, cy, cols=(150, 250))
    rows = s.frame_rows("kitti", "d", "0000000001", "", {"v": depth.astype(np.float32)}, road, intr, FLAT, "m4",
                        xc.plane_from_pitch_roll(0.0, 0.0, 1.65), C["method"], cor, sens, sup, 1.65)
    r = rows[0]
    assert r["f1_valid"] == 1 and r["corridor_plane"] == "f1"
    assert abs(r["d_hat"] - 20.0) < 1e-4 and abs(r["d_hat_indep"] - 20.0) < 1e-4
    assert abs(r["s_c"]) < 1e-4 and abs(r["s_c_zero"]) < 1e-4 and r["s_c_abstain"] == ""
    assert r["s_c_v3"] == r["s_c"] and r["s_c_v3_abstain"] == "" and r["contact_gap_px"] >= 1
    assert r["s_exp_abstain"] == "no_pair" and abs(r["b_s1"]) < 1e-6
    assert set(r) == set(s.FIELDS)


def _rows(ds, n_groups, rng):
    rows = []
    for g in range(n_groups):
        for i in range(20):
            danger = int(rng.random() < 0.3)
            sc = (0.2 if danger else 0.0) + rng.normal(0, 0.05)
            rows.append({"dataset": ds, "variant": "v", "group": f"g{g}", "frame": str(i), "status": "eval",
                         "danger": danger, "s_c": sc, "b_s1": rng.normal(), "b_raw": rng.normal(), "s_int": sc,
                         "s_plane": 0.0, "s_c_zero": sc, "s_c_abstain": "", "score": sc - 0.05})
    rows.append({**rows[0], "frame": "99", "status": "missed", "danger": 1, "s_c": "", "score": math.inf})
    return rows


def test_eval_aggregations_synthetic():
    import run_x0_eval as e
    from metric_grounding.utils.config import load_yaml
    C = load_yaml(REPO / e.CONFIG)
    rng = np.random.default_rng(0)
    rows_by = {("ddad", "v"): _rows("ddad", 6, rng), ("kitti", "v"): _rows("kitti", 4, rng)}
    au = e.x0b(rows_by)
    sc = [r for r in au if r["score"] == "s_c" and r["set"] == "common" and r["dataset"] == "ddad"][0]
    assert sc["auroc"] > 0.95 and sc["groups"] == 6
    s1 = [r for r in au if r["score"] == "b_s1" and r["set"] == "common" and r["dataset"] == "ddad"][0]
    assert 0.2 < s1["auroc"] < 0.8
    conf = e.conformal_rows(rows_by, C)
    k = [r for r in conf if r["dataset"] == "kitti" and r["mode"] == "plain"][0]
    assert k["folds"] == 4 and k["n_test"] == 81 and 0 < k["violation"] < 0.2
    assert k["stratum"] == "total" and k["n_not_missed"] == 80
    tert = [r for r in conf if r["dataset"] == "kitti" and r["mode"] == "sc_tertiles"]
    assert [r["stratum"] for r in tert] == ["total", "t1", "t2", "t3", "none"]
    assert tert[0]["n_test"] == sum(r["n_test"] for r in tert[1:])
    none = tert[-1]
    assert none["n_test"] == 1 and none["violation"] == 1.0 and none["n_not_missed"] == 0   # the missed frame


def test_conformal_summary_inf_q():
    import run_x0_eval as e
    inf = math.inf
    recs = [(inf, 0.1, False), (inf, 0.2, False), (0.3, 0.1, False), (0.3, inf, True)]
    r = e.conformal_summary(recs)
    assert r["violation"] == 0.25                          # only the missed frame (q finite, score inf)
    assert r["frac_d_safe_zero"] == 2 / 3 and r["n_not_missed"] == 3
    assert math.isinf(r["conservativeness_median"]) and abs(r["conservativeness_finite_median"] - 0.2) < 1e-12
    r2 = e.conformal_summary([(inf, inf, True), (inf, 0.0, False)])
    assert r2["violation"] == 0.5 and r2["frac_d_safe_zero"] == 1.0 and math.isnan(r2["conservativeness_finite_median"])


def test_eval_rates_and_descriptives_synthetic():
    import run_x0_eval as e
    from metric_grounding.utils.config import load_yaml
    C = load_yaml(REPO / e.CONFIG)
    rng = np.random.default_rng(1)
    rows_by = {}
    for ds in ("ddad", "kitti"):
        rows = _rows(ds, 4, rng)
        for i, r in enumerate(rows):
            r.update({"d_star": 5.0 + (i % 35), "danger_015": r["danger"], "danger_2m": 0, "phantom": 0,
                      "is_missed": int(r["status"] == "missed"), "split_class": "in_corridor_far",
                      "abs_rel_image": 0.2 if r["danger"] else 0.05, "m4_rot_y_deg": 0.1,
                      "d_hat": 6.0 + (i % 35), "s_exp": 0.01 * i, "log_e_hat": 0.05,
                      "frame_s": str(int(r["frame"]) - 1), "foe_group": "[0,100)"})
            for s in ("_indep", "_h03", "_bin1"):
                r.update({f"status{s}": r["status"], f"danger{s}": r["danger"]})
        rows_by[(ds, "v")] = rows
    rates = e.x0a(rows_by, C)
    main = [r for r in rates if r["dataset"] == "kitti" and r["row"] == "log>0.10"][0]
    assert main["n"] == 81 and 0 < main["rate"] < 1 and main["ci_lo"] <= main["rate"] <= main["ci_hi"]
    assert any(r["row"].startswith("yaw[0,0.25)") for r in rates)
    missed = [r for r in rows_by[("ddad", "v")] if r["status"] == "missed"][0]
    missed["split_class"] = "lateral_out"
    split = e.x0a_split(rows_by)
    for g in ("all_dangerous", "eval_only", "missed_only"):
        assert abs(sum(r["share"] for r in split if r["dataset"] == "ddad" and r["group"] == g) - 1.0) < 1e-12
    def n(g, c):
        return [r["n"] for r in split if r["dataset"] == "ddad" and r["group"] == g and r["class"] == c][0]
    assert n("missed_only", "lateral_out") == 1 and n("all_dangerous", "lateral_out") == 1
    assert n("eval_only", "lateral_out") == 0
    assert n("all_dangerous", "in_corridor_far") == n("eval_only", "in_corridor_far")
    ovl = e.overlap_rows(rows_by, 0.15)
    assert all(r["jaccard"] == 1.0 for r in ovl)
    exp = e.x0d_rows(rows_by, C)
    assert any(r["stratum"] == "all_pooled" for r in exp)


def test_json_safe():
    import json
    import run_x0_eval as e
    out = e.json_safe({"a": float("nan"), "b": [1.0, float("inf"), np.float64(2.0)], "c": {"d": np.int64(3)}})
    assert out == {"a": None, "b": [1.0, None, 2.0], "c": {"d": 3}}
    json.dumps(out, allow_nan=False)


def test_kitti_chunks_match_unchunked(tmp_path):
    """Blocking the frames of a drive (chunk_frames) leaves every row unchanged; rows are sorted deterministically."""
    import hashlib
    import run_x0_signals as s
    from metric_grounding.utils.config import load_yaml
    from test_x0_corridor import scene
    C = load_yaml(REPO / s.CONFIG)
    dr = "2011_09_26_drive_9999_sync"
    frames = [f"{i:010d}" for i in range(6)]
    seq, flow, runs = tmp_path / "seq", tmp_path / "flow", {"a": tmp_path / "ra", "b": tmp_path / "rb"}
    (seq / dr / "masks").mkdir(parents=True)
    (flow / dr / "dense_g1").mkdir(parents=True)
    pairs = {}
    rng = np.random.default_rng(5)
    for i, fr in enumerate(frames):
        cy = 300.5 - 700.0 * 1.65 / (20.0 - 0.3 * i)
        depth, road, intr = scene(20.0 - 0.3 * i, cy, cols=(150, 250))
        np.savez(seq / dr / "masks" / f"{fr}.npz", road=road.astype(np.uint8))
        for k, rd in runs.items():
            (rd / dr).mkdir(parents=True, exist_ok=True)
            np.save(rd / dr / f"{fr}.npy", (depth * (1.1 if k == "b" else 1.0)).astype(np.float32))
        if i:
            f_ts = rng.normal(0, 0.1, depth.shape + (2,)).astype(np.float32)
            p = flow / dr / "dense_g1" / f"{fr}.npz"
            np.savez(p, flow_ts=f_ts, flow_st=-f_ts)
            pairs[fr] = {"frame_s": frames[i - 1], "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    job = {"dataset": "kitti", "group": dr, "frames": frames, "seq_inputs": str(seq), "flow_run": str(flow),
           "pairs": pairs, "m4": {}, "depth_runs": {k: str(v) for k, v in runs.items()}, "intr": intr, "cfg": C}
    whole = s.work({**job, "chunk": 0})[1]
    parts = []
    for ci, frs in enumerate(s.chunks(frames, 4)):
        parts += s.work({**job, "chunk": ci, "frames": frs})[1]
    assert [len(c) for c in s.chunks(frames, 4)] == [4, 2] and s.chunks(frames, 0) == [frames]
    a, b = s.sort_rows(whole, ["a", "b"]), s.sort_rows(parts[::-1], ["a", "b"])
    assert len(a) == 12 and repr(a) == repr(b)
    assert any(r["s_exp_abstain"] == "" for r in a if r["frame"] == frames[4])   # first frame of block 2 has S_exp
