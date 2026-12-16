"""A0-2 method side (``verify/epipolar.py``): pose, triangulation, residual, abstention, causality, guard."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.geometry.flow_plane import GridFlow, expected_log_b  # noqa: E402
from metric_grounding.geometry.homography import so3_exp  # noqa: E402
from metric_grounding.verify import epipolar as ep  # noqa: E402

K = np.array([[721.5, 0.0, 609.6], [0.0, 721.5, 172.9], [0.0, 0.0, 1.0]])
H, W = 375, 1242


def synthetic_scene(R, t, stride=8, seed=0, depth_fn=None):
    """Grid of frame t, a random depth field, and the exact matches in frame s (X_s = R X_t + t)."""
    rows = np.arange(2, H, stride)
    cols = np.arange(2, W, stride)
    vv, uu = np.meshgrid(rows.astype(float), cols.astype(float), indexing="ij")
    rng = np.random.default_rng(seed)
    depth = np.full((H, W), np.nan)
    z = 5.0 + 40.0 * rng.random(vv.shape) if depth_fn is None else depth_fn(uu, vv)
    depth[np.ix_(rows, cols)] = z
    x = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) * z[..., None]
    xs = x.reshape(-1, 3) @ R.T + t
    u1 = K[0, 0] * xs[:, 0] / xs[:, 2] + K[0, 2]
    v1 = K[1, 1] * xs[:, 1] / xs[:, 2] + K[1, 2]
    gf = GridFlow(u0=uu.ravel(), v0=vv.ravel(), u1=u1, v1=v1, cycle=np.zeros(uu.size),
                  log_b=np.zeros(uu.size), rows=rows, cols=cols)
    return gf, depth, z.ravel()


R0 = so3_exp(np.array([0.004, -0.01, 0.002]))
T0 = np.array([0.08, -0.02, 1.0])         # X_s = R X_t + T0: frame s (earlier) is behind frame t, as in KITTI


def test_pose_and_triangulation_exact():
    gf, depth, z = synthetic_scene(R0, T0)
    cfg = ep.EpipolarConfig()
    pose = ep.relative_pose(np.stack([gf.u0, gf.v0], 1), np.stack([gf.u1, gf.v1], 1), K, cfg)
    R, t, inl = pose
    np.testing.assert_allclose(R, R0, atol=1e-6)
    np.testing.assert_allclose(t, T0 / np.linalg.norm(T0), atol=1e-6)
    assert inl.mean() > 0.99
    g = ep.frame_geometry(gf, K, cfg)
    wc = g["well_conditioned"]
    assert wc.sum() > 1000 and g["abstain_reason"] == ""
    ratio = z[wc] / g["z_tri"][wc]          # one global scale (|T0|)
    np.testing.assert_allclose(ratio, np.linalg.norm(T0), rtol=1e-5)
    # epipole of forward motion: image of the centre of camera s
    c = -R0.T @ T0
    e = K @ (c / c[2])
    np.testing.assert_allclose([g["epipole_u"], g["epipole_v"]], e[:2], rtol=1e-5)


def test_parallax_angle_formula():
    gf, _, _ = synthetic_scene(R0, T0)
    g = ep.frame_geometry(gf, K, ep.EpipolarConfig())
    i = int(np.flatnonzero(g["well_conditioned"])[0])
    a = np.linalg.inv(K) @ np.array([gf.u0[i], gf.v0[i], 1.0])
    b = np.linalg.inv(K) @ np.array([gf.u1[i], gf.v1[i], 1.0])
    ra = R0 @ a
    ang = np.degrees(np.arccos(ra @ b / np.linalg.norm(ra) / np.linalg.norm(b)))
    assert g["parallax_deg"][i] == pytest.approx(ang, rel=1e-5)
    # well-conditioned <=> parallax >= 1 deg among triangulated inliers
    tri = np.isfinite(g["parallax_deg"])
    assert np.array_equal(g["well_conditioned"][tri], g["parallax_deg"][tri] >= 1.0)


def test_residual_zero_scale_invariant_and_localised():
    gf, depth, _ = synthetic_scene(R0, T0)
    g = ep.frame_geometry(gf, K, ep.EpipolarConfig())
    d = ep.depth_at_grid(depth, gf, (H, W))
    s = ep.structure_scores(d, g)
    assert s["A2"] == pytest.approx(0.0, abs=1e-6)
    s2 = ep.structure_scores(3.7 * d, g)
    assert s2["A2"] == pytest.approx(0.0, abs=1e-6)
    # planar distortion in the left third: depth x 1.3 there
    dist = depth.copy()
    dist[:, : W // 3] *= 1.3
    dd = ep.depth_at_grid(dist, gf, (H, W))
    wc = g["well_conditioned"] & np.isfinite(dd)
    r = ep.centered_log_ratio(dd[wc], g["z_tri"][wc])
    left = gf.u0[wc] < W // 3
    assert np.all(np.abs(r[left]) > 0.2) and np.all(np.abs(r[~left]) < 1e-5)


def test_depth_at_grid_exact_and_shape_check():
    gf, depth, z = synthetic_scene(R0, T0)
    np.testing.assert_array_equal(ep.depth_at_grid(depth, gf, (H, W)), z)
    with pytest.raises(ValueError):
        ep.depth_at_grid(depth[:-1], gf, (H, W))


def test_abstain_boundaries():
    cfg = ep.EpipolarConfig()
    assert ep.abstain_reason(1.0, 100, 50, 50, cfg) == ""
    assert ep.abstain_reason(0.999, 100, 50, 50, cfg) == "weak_motion"
    assert ep.abstain_reason(1.0, 99, 50, 50, cfg) == "few_consistent"
    assert ep.abstain_reason(1.0, 100, 49, 50, cfg) == "few_inliers"
    assert ep.abstain_reason(1.0, 100, 50, 49, cfg) == "few_well_conditioned"
    assert ep.abstain_reason(float("nan"), 100, 50, 50, cfg) == "weak_motion"


def test_weak_motion_frame_abstains():
    gf, depth, _ = synthetic_scene(np.eye(3), np.array([0.0, 0.0, -0.001]))   # ~ parked
    g = ep.frame_geometry(gf, K, ep.EpipolarConfig())
    assert g["abstain_reason"] == "weak_motion"
    rows, _ = ep.process_frame("0001", {"frame_s": "0000", "gap": 2, "height": H, "width": W},
                               lambda: gf, {"m": depth}, K, ep.EpipolarConfig())
    assert rows[0]["abstain"] == 1 and np.isnan(rows[0]["A2"])


def test_consistency_mask():
    gf, _, _ = synthetic_scene(R0, T0)
    cyc = gf.cycle.copy()
    cyc[:3] = [0.999, 1.0, np.nan]
    gf2 = GridFlow(gf.u0, gf.v0, gf.u1, gf.v1, cyc, gf.log_b, gf.rows, gf.cols)
    m = ep.consistency_mask(gf2, ep.EpipolarConfig())
    assert m[0] and not m[1] and not m[2]
    gf3 = GridFlow(gf.u0, gf.v0, gf.u0 + 0.49, gf.v0, gf.cycle, gf.log_b, gf.rows, gf.cols)
    assert not ep.consistency_mask(gf3, ep.EpipolarConfig()).any()


def test_geometry_roundtrip():
    gf, _, _ = synthetic_scene(R0, T0)
    g = ep.frame_geometry(gf, K, ep.EpipolarConfig())
    back = ep.expand_geometry(ep.geometry_arrays(g))
    for k in ("consistent", "inlier", "well_conditioned"):
        assert np.array_equal(back[k], g[k])
    np.testing.assert_allclose(back["z_tri"], g["z_tri"].astype(np.float32), equal_nan=True)


def test_causality_later_frames_do_not_change_output():
    scenes = {f"{i:04d}": synthetic_scene(R0, T0, seed=i) for i in range(6)}
    frames = sorted(scenes)
    pairs = {2: {f: {"frame_s": frames[i - 2], "height": H, "width": W} for i, f in enumerate(frames) if i >= 2}}

    def run(perturb_after):
        def load_flow(g, f):
            gf = scenes[f][0]
            if f > perturb_after:
                gf = GridFlow(gf.u0, gf.v0, gf.u1 + 3.0, gf.v1, gf.cycle, gf.log_b, gf.rows, gf.cols)
            return gf

        def load_depths(f):
            d = scenes[f][1]
            return {"m": d * (2.0 if f > perturb_after else 1.0) + (0.5 if f > perturb_after else 0.0)}
        return ep.process_drive(frames, pairs, load_flow, load_depths, K, ep.EpipolarConfig(), [2])

    a, b = run("9999"), run("0003")
    for ra, rb in zip(a, b):
        if ra["frame"] <= "0003":
            assert repr(ra) == repr(rb)
    assert any(repr(ra) != repr(rb) for ra, rb in zip(a, b) if ra["frame"] > "0003")
    assert [r["abstain_reason"] for r in a[:2]] == ["no_pair", "no_pair"]


def test_expected_log_b_matches_blueprint_a_definition():
    info = np.array([[0.3, -0.2, 12.0, 0.7], [-1.0, 2.0, -3.0, -5.0]])
    w = np.exp(info[:, :2]) / np.exp(info[:, :2]).sum(1, keepdims=True)
    want = w[:, 0] * np.clip(info[:, 2], 0, 10) + w[:, 1] * np.clip(info[:, 3], 0, 0)
    np.testing.assert_allclose(expected_log_b(info), want)


def test_signal_entry_guard():
    """The method entry point refuses GT, the annotated depth, label runs and the evaluation package."""
    code = r"""
import sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_a0_epipolar_signals as s
from metric_grounding.utils.config import load_yaml
paths = load_yaml(repo / "configs" / "paths.yaml")
cfg = load_yaml(repo / s.CONFIG)
out = repo / paths["outputs_root"]
run_dir = out / "20990101-000000_a0_epipolar_signals_probe"
run_dir.mkdir()
try:
    dirs, files = s.guard_lists(paths, cfg, run_dir)
    from metric_grounding.utils.gt_guard import GroundTruthGuard
    g = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    def blocked(p):
        try:
            g.check(p); return False
        except PermissionError:
            return True
    must = [Path(paths["e2_0"]["kitti_depth_annotated_zip"]),
            out / "20261208-171014_clean_gt_cache" / "2011_09_30_drive_0020_sync" / "monodepth2.npz",
            out / "20261215-155950_r2_kitti_eval_dev" / "decomp_per_frame.csv",
            Path(paths["kitti_raw_root"]) / "2011_09_30" / "2011_09_30_drive_0020_sync" / "velodyne_points" / "data" / "0000000000.bin"]
    may = [out / "20261208-221505_clean_flow_dev" / "pairs.csv",
           out / "20261210-172357_clean_fm_unidepth_v2_vitl_kitti_dev" / "x.npy",
           out / "20261208-212106_clean_seq_inputs_dev" / "frames.txt",
           Path(paths["kitti_raw_root"]) / "2011_09_30" / "calib_cam_to_cam.txt",
           run_dir / "signals_per_frame.csv"]
    bad = [str(p) for p in must if not blocked(p)] + [str(p) for p in may if blocked(p)]
    try:
        with g:
            import metric_grounding.eval.metrics  # noqa: F401
        bad.append("eval import allowed")
    except RuntimeError:
        pass
    print("BAD", bad) if bad else print("OK")
finally:
    run_dir.rmdir()
"""
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True)
    assert r.stdout.strip().endswith("OK"), r.stdout + r.stderr
