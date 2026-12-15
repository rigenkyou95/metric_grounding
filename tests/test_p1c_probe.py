"""Tests for P1c: padding-aware pooling, T0 byte comparison, ridge with grouped CV, the stratified scene-block
permutation, the total score, the criteria and the feature-run guard."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.eval import probe as pr  # noqa: E402
from metric_grounding.verify import probe_features as pf  # noqa: E402

# Hand values (unidepthv2.py get_paddings / get_resize_factor, ratio_bounds [0.5, 2.5], pixels 2e5-6e5, patch 14):
# KITTI 375 x 1242: padded 496 x 1242 (top 60, bottom 61); 496*1242 > 6e5 -> factor 0.98691 -> 489 x 1225 -> 490 x 1232
#   -> grid 35 x 88. Row centres (i + 0.5) * 496 / 35 in [60, 435): i = 4..30 (27 rows).
# KITTI 376 x 1241: padded 496 x 1241 (60 / 60) -> 490 x 1232 -> grid 35 x 88; centres in [60, 436): i = 4..30.
# DDAD 1216 x 1936: no padding; factor 0.50484 -> 613 x 977 -> 616 x 980 -> grid 44 x 70, all cells valid.
GEOMS = {
    (375, 1242): ({"H": 375, "W": 1242, "padded_H": 496, "padded_W": 1242, "pad_top": 60, "pad_left": 0}, (35, 88),
                  (4, 30)),
    (376, 1241): ({"H": 376, "W": 1241, "padded_H": 496, "padded_W": 1241, "pad_top": 60, "pad_left": 0}, (35, 88),
                  (4, 30)),
    (1216, 1936): ({"H": 1216, "W": 1936, "padded_H": 1216, "padded_W": 1936, "pad_top": 0, "pad_left": 0}, (44, 70),
                   (0, 43)),
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# 1. valid rows / columns against hand values
@pytest.mark.parametrize("size", list(GEOMS))
def test_valid_cells_hand_values(size):
    geom, (h, w), (r0, r1) = GEOMS[size]
    rows, cols = pf.valid_cells(h, w, geom)
    assert np.flatnonzero(rows).tolist() == list(range(r0, r1 + 1))
    assert cols.all()
    # padded fraction of the KITTI height (plan: 24.2-24.5 %)
    if geom["pad_top"]:
        assert 0.2415 <= (geom["padded_H"] - geom["H"]) / geom["padded_H"] < 0.2455


# 2. the hand values agree with UniDepth's own functions (skipped where UniDepth cannot be imported)
def test_hand_values_match_unidepth():
    try:
        from metric_grounding.models.fm_base import add_third_party
        add_third_party("UniDepth")
        from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"UniDepth not importable here: {e}")
    for (H, W), (geom, (h, w), _) in GEOMS.items():
        (left, right, top, bottom), (ph, pw) = get_paddings((H, W), [0.5, 2.5])
        assert (ph, pw, top, left) == (geom["padded_H"], geom["padded_W"], geom["pad_top"], geom["pad_left"])
        _, (nh, nw) = get_resize_factor((ph, pw), (200000, 600000))
        assert (nh // 14, nw // 14) == (h, w)


# 3. pooling ignores padded cells; tokens -> grid
def test_pool_ignores_padding_and_tokens():
    geom, (h, w), (r0, r1) = GEOMS[(375, 1242)]
    rng = np.random.default_rng(0)
    feat = rng.normal(size=(6, h, w)).astype(np.float32)
    ref, n = pf.pool_valid(feat, geom)
    feat2 = feat.copy()
    feat2[:, :r0] = 1e6
    feat2[:, r1 + 1:] = -1e6
    out, n2 = pf.pool_valid(feat2, geom)
    assert n == n2 == (r1 - r0 + 1) * w
    assert np.array_equal(out, ref)
    inner = feat[:, r0:r1 + 1].reshape(6, -1).astype(np.float64)
    assert np.allclose(out[:6], inner.mean(1)) and np.allclose(out[6:], inner.std(1))
    assert out.dtype == np.float32 and out.shape == (12,)
    tok = rng.normal(size=(h * w, 6))
    g = pf.tokens_to_grid(tok, h, w)
    assert g.shape == (6, h, w) and g[2, 3, 5] == tok[3 * w + 5, 2]
    with pytest.raises(ValueError):
        pf.tokens_to_grid(tok[:-1], h, w)


# 4. T0 comparison is bitwise (float16 cast and float32), not a tolerance
def test_t0_byte_comparison():
    p1b = load("run_p1b_zoom_inference")
    d = np.random.default_rng(1).uniform(1, 80, (8, 9)).astype(np.float32)
    assert p1b.same_bytes(d.astype(np.float16), d.astype(np.float16))
    e = d.copy()
    e[3, 4] = np.nextafter(e[3, 4], np.float32(100))
    assert not p1b.same_bytes(e, d)
    assert p1b.same_bytes(e.astype(np.float16), d.astype(np.float16)) == (
        e.astype(np.float16)[3, 4] == d.astype(np.float16)[3, 4])
    assert not p1b.same_bytes(d, d.astype(np.float64))
    n = d.copy()
    n[0, 0] = np.nan
    assert p1b.same_bytes(n, n.copy())


# 5. ridge closed form, CV selection, scene folds
def test_ridge_closed_form_and_cv():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 5)) * [1, 2, 3, 4, 5] + 7
    y = X @ [0.5, -1, 0, 2, 0.1] + 3 + rng.normal(0, 0.1, 200)
    lam = 3.0
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(5), Z.T @ (y - y.mean()))
    Xt = rng.normal(size=(7, 5))
    assert np.allclose(pr.ridge_fit_predict(X, y, lam, Xt), ((Xt - mu) / sd) @ w + y.mean())
    # constant column -> std 1, no NaN
    Xc = np.c_[X, np.ones(200)]
    assert np.all(np.isfinite(pr.ridge_fit_predict(Xc, y, lam, np.c_[Xt, np.ones(7)])))
    scenes = [f"s{i // 10:02d}" for i in range(200)]
    fold_of = pr.scene_folds(scenes, 5, 20261208)
    assert fold_of == pr.scene_folds(list(reversed(scenes)), 5, 20261208)
    assert sorted(fold_of) == sorted(set(scenes)) and sorted(np.bincount(list(fold_of.values()))) == [4] * 5
    fr = np.array([fold_of[s] for s in scenes])
    cv = pr.CVRidge(X, fr, [1e-2, 1e3, 1e6])
    m = cv.select_and_fit(y)
    assert m["lambda"] == 1e-2 and m["cv_mse"][0] < m["cv_mse"][2]
    # the pooled CV MSE equals an explicit fold loop
    sse = 0.0
    for f in range(5):
        tr, va = fr != f, fr == f
        sse += np.sum((pr.ridge_fit_predict(X[tr], y[tr], 1e3, X[va]) - y[va]) ** 2)
    assert m["cv_mse"][1] == pytest.approx(sse / 200)
    assert np.allclose(cv.predict(m, Xt), pr.ridge_fit_predict(X, y, 1e-2, Xt))


# 6. stratified scene-block permutation
def test_stratified_block_permutation():
    lengths = {"a": 4, "b": 2, "c": 4, "d": 4, "e": 2}
    scenes = np.array([s for s in lengths for _ in range(lengths[s])])
    y = np.arange(scenes.size, dtype=float)
    p = pr.stratified_block_permutation(scenes, np.random.default_rng(20261208))
    assert sorted(p.tolist()) == list(range(scenes.size))
    rows = {s: np.flatnonzero(scenes == s) for s in lengths}
    donors = {}
    for s, r in rows.items():
        src = scenes[p[r]]
        assert len(set(src)) == 1 and lengths[src[0]] == lengths[s]      # whole sequence of one same-length scene
        assert np.array_equal(y[p[r]], y[rows[src[0]]])                  # order kept
        donors[s] = src[0]
    assert sorted(donors.values()) == sorted(lengths)
    p2 = pr.stratified_block_permutation(scenes, np.random.default_rng(20261208))
    assert np.array_equal(p, p2)
    with pytest.raises(ValueError):
        pr.stratified_block_permutation(np.array(["a", "b", "a"]), np.random.default_rng(0))


# 7. total score and the criteria
def test_total_score_and_criteria():
    assert pr.total_score([math.log(1.2)], [math.log(0.08)])[0] == pytest.approx(0.2 + 0.08)
    an = load("run_p1c_analysis")
    K = {"auroc_min": 0.70, "baseline_margin": 0.05, "within_scene_min": 0.60, "resamples": 200, "seed": 1}
    rng = np.random.default_rng(3)
    drives = np.repeat(["d1", "d2", "d3", "d4"], 50)
    y = rng.random(200) < 0.3
    good = y + rng.normal(0, 0.3, 200)
    base = rng.normal(size=200)
    c = an.criteria(good, y, base, drives, K)
    assert c["c1"] and c["c2"] and c["c3"] and c["all"]
    c = an.criteria(base, y, good, drives, K)
    assert not c["c2"] and not c["all"]


# 8. guard of the feature run: P1c analysis runs and all earlier GT runs refused, stored depth runs allowed
def test_feature_guard_lists():
    code = r"""
import sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_p1c_features as f
from metric_grounding.utils.config import load_yaml
paths = load_yaml(repo / "configs" / "paths.yaml")
out = repo / paths["outputs_root"]
probe = out / "20990101-000000_p1c_analysis"
probe.mkdir()
try:
    g = f.build_guard(paths)
    def blocked(p):
        try:
            g.check(p)
            return False
        except PermissionError:
            return True
    must = [probe / "verdict.json", out / "20261215-024406_r1_ddad_decomp_dev" / "decomp_per_frame.csv",
            out / "20261215-155950_r2_kitti_eval_dev" / "decomp_per_frame.csv",
            out / "20261215-233840_p1b_analysis" / "kill.json"]
    may = [out / "20261213-044248_e3_ddad_unidepth_v2_vitl_none_dev" / "000000" / "0000.npz",
           out / "20261210-172357_clean_fm_unidepth_v2_vitl_kitti_dev" / "x.npy",
           out / "20261213-004712_ddad_frames_prelim" / "frames.csv"]
    bad = [str(p) for p in must if not blocked(p)] + [str(p) for p in may if blocked(p)]
    print("BAD", bad) if bad else print("OK")
finally:
    probe.rmdir()
"""
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True)
    assert r.stdout.strip().endswith("OK"), r.stdout + r.stderr
