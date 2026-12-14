"""Tests for the pure helpers of scripts/run_e3_ddad_inference.py (flip baseline B1, guard)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e3inf", REPO / "scripts" / "run_e3_ddad_inference.py")
e3inf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e3inf)


def test_flipped_intrinsics_mirror_principal_point():
    k = {"fx": 2000.0, "fy": 2000.0, "cx": 928.0, "cy": 616.0}
    f = e3inf.flipped_intrinsics(k, 1936)
    assert f["cx"] == 1935 - 928.0 and f["fx"] == 2000.0 and f["cy"] == 616.0
    assert e3inf.flipped_intrinsics(None, 1936) is None
    # a point at column u maps to column W-1-u; the principal point maps the same way
    assert e3inf.flipped_intrinsics(f, 1936)["cx"] == 928.0


def test_flip_stats():
    d = np.full((4, 6), 10.0, np.float32)
    assert e3inf.flip_stats(d, d)["flip_absdlog_median"] == 0.0
    d2 = d.copy()
    d2[:, :3] = 20.0
    st = e3inf.flip_stats(d, d2)
    assert st["flip_absdlog_mean"] == pytest.approx(0.5 * np.log(2.0))
    d2[0, 0] = np.nan
    assert e3inf.flip_stats(d, d2)["flip_valid_frac"] == pytest.approx(23 / 24)


def test_guard_blocks_lidar_and_scene_json(tmp_path):
    root = tmp_path / "ddad"
    sc = root / "ddad_train_val" / "000001"
    (sc / "point_cloud" / "LIDAR").mkdir(parents=True)
    (sc / "rgb" / "CAMERA_01").mkdir(parents=True)
    (sc / "point_cloud" / "LIDAR" / "1.npz").write_bytes(b"x")
    (sc / "scene_abc.json").write_text("{}")
    (sc / "rgb" / "CAMERA_01" / "1.png").write_bytes(b"x")
    (root / "ddad.json").write_text("{}")
    paths = {"e3_ddad": {"ddad_root": str(root), "gt_val_zip": str(root / "official" / "gt_val.zip"),
                         "moge_eval_ddad_zip": str(tmp_path / "DDAD.zip")},
             "e2_0": {"moge_eval_data_root": str(tmp_path / "moge")}, "outputs_root": str(tmp_path / "out")}
    guard = e3inf.build_guard(paths, root)
    with guard:
        (sc / "rgb" / "CAMERA_01" / "1.png").read_bytes()
        for p in (sc / "point_cloud" / "LIDAR" / "1.npz", sc / "scene_abc.json", root / "ddad.json"):
            with pytest.raises(PermissionError):
                p.read_bytes()
