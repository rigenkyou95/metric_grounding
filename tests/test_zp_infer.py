"""Unit tests of the Zp method side: window formation (scripts/run_zp_infer.py) and wrapper helpers
(models/fm_mapanything.py; no model weights needed)."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from metric_grounding.eval import zp_labels as zl
from metric_grounding.models import fm_mapanything as fma

REPO = Path(__file__).resolve().parents[1]


def _infer_module():
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("run_zp_infer", REPO / "scripts" / "run_zp_infer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _frames(group, idx):
    return [{"group": group, "frame": f"{i:010d}", "index": i} for i in idx]


def test_windows_latest_first_stride_and_causal():
    m = _infer_module()
    fr = _frames("a", range(20)) + _frames("b", range(9))
    w = m.windows(fr, 8, 4)
    ends = [(g, x[0]["index"]) for g, x in w]
    assert ends == [("a", 7), ("a", 11), ("a", 15), ("a", 19), ("b", 7)]
    for g, x in w:
        idx = [r["index"] for r in x]
        assert idx == list(range(idx[0], idx[0] - 8, -1))      # t, t-1, ..., t-7: no future frame


def test_windows_skip_gaps():
    m = _infer_module()
    fr = _frames("a", list(range(0, 10)) + list(range(12, 30)))
    for g, x in m.windows(fr, 8, 4):
        idx = sorted(r["index"] for r in x)
        assert idx == list(range(idx[0], idx[0] + 8))


def test_normalize_image():
    img = np.full((4, 5, 3), 255, np.uint8)
    x = fma.normalize_image(img)
    assert x.shape == (3, 4, 5) and x.dtype == np.float32
    np.testing.assert_allclose(x[:, 0, 0], (1 - fma.IMAGENET_MEAN) / fma.IMAGENET_STD, rtol=1e-6)
    with pytest.raises(ValueError):
        fma.normalize_image(img.astype(np.float32))


def test_quat_xyzw_matches_wxyz():
    a = 0.4
    q_xyzw = np.array([0.0, 0.0, math.sin(a / 2), math.cos(a / 2)])
    T = fma.quat_xyzw_trans_to_matrix(q_xyzw * 3.0, [1, 2, 3])          # unnormalised input
    np.testing.assert_allclose(T[:3, :3], zl.rot_z(a), atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], [1, 2, 3])


def test_pool_map():
    torch = pytest.importorskip("torch")
    f = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    p = fma.pool_map(f)
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p, f.mean(dim=(2, 3)).numpy())


GUARD_CODE = r"""
import sys
from pathlib import Path
repo = Path(sys.argv[1]); ds = sys.argv[2]
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_zp_infer as m
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.gt_guard import GroundTruthGuard
paths = load_yaml(repo / "configs" / "paths.yaml")
out = repo / paths["outputs_root"]
run_dir = out / f"20990101-000000_zp_infer_{ds}_dev_probe"
run_dir.mkdir()
try:
    dirs, files = m.guard_lists(paths, run_dir)
    g = GroundTruthGuard(forbidden_dirs=dirs, forbidden_files=files)
    def blocked(p):
        try:
            g.check(p); return False
        except PermissionError:
            return True
    kr = Path(paths["kitti_raw_root"])
    dd = Path(paths["e3_ddad"]["ddad_root"]) / "ddad_train_val" / "000000"
    d05 = kr / "2011_09_26" / "2011_09_26_drive_0005_sync"
    d27 = kr / "2011_10_03" / "2011_10_03_drive_0027_sync"
    must = [Path(paths["e2_0"]["kitti_depth_annotated_zip"]), Path(paths["monodepth2"]["eigen_gt_depths"]),
            Path(paths["legacy"]["cached_gt_depth"]) / "x.npy",
            Path(paths["zp"]["kitti_imu_to_velo_extra"]["2011_09_26"]),
            d05 / "velodyne_points" / "data" / "0000000000.bin", d05 / "oxts" / "data" / "0000000000.txt",
            d27 / "velodyne_points" / "data" / "0000000000.bin", d27 / "oxts" / "data" / "0000000000.txt",
            dd / "point_cloud" / "LIDAR" / "x.npz", next(dd.glob("scene_*.json")),
            Path(paths["e3_ddad"]["gt_val_zip"]),
            out / "20261208-171014_clean_gt_cache" / "x.npz",
            out / "20261213-004722_ddad_gt_prelim" / "000000" / "0000.npz",
            out / "20261213-004712_ddad_frames_prelim" / "frames.csv",
            out / "20261208-212106_clean_seq_inputs_dev" / "frames.txt",
            out / "20261215-144217_r2_ddad_combo" / "x.csv",
            out / "20261215-231613_p1b_subset_prelim" / "x.csv",
            out / "20261216-141248_a0_epipolar_signals_dev" / "signals_per_frame.csv",
            out / "20261216-142718_a0_hard_frames_dev" / "x.csv"]
    may = [dd / "rgb" / "CAMERA_01" / "x.png", dd / "calibration" / "x.json",
           d05 / "image_02" / "data" / "0000000000.png", kr / "2011_09_26" / "calib_cam_to_cam.txt",
           repo / "weights" / "mapanything_apache" / "model.safetensors",
           repo / "weights" / "torch_hub" / "facebookresearch_dinov2_main" / "hubconf.py",
           run_dir / "windows.csv"]
    bad = [str(p) for p in must if not blocked(p)] + ["allowed? " + str(p) for p in may if blocked(p)]
    try:
        with g:
            import metric_grounding.eval.zp_labels  # noqa: F401
        bad.append("eval import allowed")
    except RuntimeError:
        pass
    print("BAD", bad) if bad else print("OK")
finally:
    run_dir.rmdir()
"""


def test_infer_entry_guard_kitti_and_ddad():
    for ds in ("kitti", "ddad"):
        r = subprocess.run([sys.executable, "-c", GUARD_CODE, str(REPO), ds], capture_output=True, text=True)
        assert r.stdout.strip().endswith("OK"), ds + r.stdout + r.stderr


def test_fp16_stats_counts_overflow():
    m = _infer_module()
    depth = np.full((2, 3, 4), 10.0, np.float32)
    conf = np.full((2, 3, 4), 2.0, np.float32)
    conf[0, 0, 0] = 1e6                                    # above float16 max (65504)
    mv = np.full((2, 3, 4), 0.5, np.float32)
    mv[1, 2, 3] = np.nan
    out = {"depth_z": depth, "conf": conf, "mv_conf": mv,
           "features": {"a": np.array([1.0, -3.0], np.float32), "b": np.array([7e4], np.float32)}}
    st = m.fp16_stats(out)
    assert st["nonfinite_conf_f32"] == 0 and st["nonfinite_conf_f16"] == 1
    assert st["nonfinite_mvconf_f16"] == 1 and st["mv_conf_min"] == 0.5
    assert st["nonfinite_feat_f16"] == 1 and st["feat_absmax"] == 7e4
    assert st["conf_max"] == 1e6 and st["depth_min"] == 10.0
