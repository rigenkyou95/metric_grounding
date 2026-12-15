"""Tests for the pure helpers of scripts/run_r2_kitti_inference.py."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("r2inf", REPO / "scripts" / "run_r2_kitti_inference.py")
r2inf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2inf)


def test_npy_sha256_equals_file_hash(tmp_path):
    d = np.random.default_rng(0).random((5, 7)).astype(np.float32)
    np.save(tmp_path / "a.npy", d, allow_pickle=False)
    assert r2inf.npy_sha256(d) == r2inf.sha256_file(tmp_path / "a.npy")
    d2 = d.copy()
    d2[0, 0] = np.nextafter(d2[0, 0], np.float32(2))
    assert r2inf.npy_sha256(d2) != r2inf.npy_sha256(d)


def test_check_source(tmp_path):
    f = tmp_path / "x.npy"
    np.save(f, np.ones((2, 2), np.float32), allow_pickle=False)
    digest = r2inf.sha256_file(f)
    assert r2inf.check_source(f, None) == digest
    exp_file = tmp_path / "input_sha256.json"
    exp_file.write_text(json.dumps({str(f): digest}))
    exp = r2inf.load_expected_hashes(exp_file)
    assert r2inf.check_source(f, exp) == digest
    with pytest.raises(RuntimeError, match="T0-a"):
        r2inf.check_source(f, {r2inf.norm_path(f): "0" * 64})
    with pytest.raises(RuntimeError, match="not listed"):
        r2inf.check_source(f, {})


def test_pred_intrinsics():
    assert r2inf.pred_intrinsics({"pred_f_px": 800.0}) == {
        "pred_fx": 800.0, "pred_fy": 800.0, "pred_cx": "", "pred_cy": ""}
    k = {"pred_fx": 1.0, "pred_fy": 2.0, "pred_cx": 3.0, "pred_cy": 4.0}
    assert r2inf.pred_intrinsics(k) == k
    assert r2inf.pred_intrinsics({})["pred_fx"] == ""


def test_flip_helpers_are_the_e3_definitions():
    spec3 = importlib.util.spec_from_file_location("e3inf2", REPO / "scripts" / "run_e3_ddad_inference.py")
    e3 = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(e3)
    d = np.full((3, 4), 5.0, np.float32)
    d2 = d.copy()
    d2[:, :2] = 10.0
    assert r2inf.flip_stats(d, d2) == e3.flip_stats(d, d2)
    k = {"fx": 721.5, "fy": 721.5, "cx": 609.6, "cy": 172.9}
    assert r2inf.flipped_intrinsics(k, 1242) == e3.flipped_intrinsics(k, 1242)
    assert r2inf.flipped_intrinsics(k, 1242)["cx"] == pytest.approx(1241 - 609.6)


def test_variants_and_resolution_level():
    assert r2inf.RESOLUTION_LEVEL == 9
    assert sum(len(v) for v in r2inf.VARIANTS.values()) == 7
