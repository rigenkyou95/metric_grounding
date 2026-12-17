"""A0 evaluation side (``eval/a0_precheck.py``, ``data/kitti_annotated.py``): hand-computed small cases."""

import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.data.kitti_annotated import AnnotatedDepth, decode_depth_png  # noqa: E402
from metric_grounding.eval import a0_precheck as a0  # noqa: E402


def test_top_mask_count_stable_and_nan():
    v = np.array([0.1, 0.5, np.nan, 0.5, 0.2, 0.9, 0.0, 0.3, 0.4, 0.6, 0.7])
    m = a0.top_mask(v, 0.1)              # 10 finite values -> ceil(1.0) = 1
    assert np.flatnonzero(m).tolist() == [5]
    m = a0.top_mask(v, 0.25)             # ceil(2.5) = 3: 0.9, 0.7, 0.6
    assert np.flatnonzero(m).tolist() == [5, 9, 10]
    m = a0.top_mask(np.array([1.0, 1.0, 1.0]), 0.1)
    assert np.flatnonzero(m).tolist() == [0]          # stable tie order


def test_abs_rel_scale_matches_failure_decomp():
    from metric_grounding.eval.failure_decomp import frame_ladder
    rng = np.random.default_rng(1)
    g = 1.5 + 70 * rng.random(500)
    p = g * np.exp(0.2 * rng.standard_normal(500)) * 1.3
    p[:5] = 0.5                          # below the clip range
    ars, s = a0.abs_rel_scale(p, g, 1.0, 80.0)
    ref = frame_ladder(p, g, 1.0, 80.0, [(1, 80)], 20)
    assert ars == ref["abs_rel_scale"] and s == ref["s_star"]


def test_common_hard_frames_rule():
    tau = 0.10
    raw = np.array([0.20, 0.20, 0.20, 0.20, 0.05])
    scale = np.array([0.15, 0.15, 0.05, 0.15, 0.15])
    affine = np.array([0.12, 0.12, 0.02, 0.08, 0.12])
    # frame 0, 1: structure type; 2: scale type; 3: affine type; 4: not a failure
    cross = {"a": np.array([5, 4, 3, 2, 1], float),       # median 3 -> above: frames 0, 1
             "b": np.array([5, 1, 4, 2, 3], float),       # frames 0, 2
             "c": np.array([1, 2, 4, 5, 3], float)}       # frames 2, 3
    s = a0.common_hard_frames(raw, scale, affine, tau, cross, 50.0, 2)
    assert s["structure"].tolist() == [True, True, False, False, False]
    assert s["votes"].tolist() == [2, 1, 2, 1, 0]
    assert s["cross_q"] == {"a": 3.0, "b": 3.0, "c": 3.0}
    assert s["hard"].tolist() == [True, False, False, False, False]


def test_largest_remainder_and_equally_spaced():
    assert a0.largest_remainder({"0020": 24, "0042": 5}, 15) == {"0020": 12, "0042": 3}
    assert a0.largest_remainder({"x": 1, "y": 1, "z": 1}, 2) == {"x": 1, "y": 1, "z": 0}
    assert a0.equally_spaced(list(range(24)), 12) == [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23]
    assert a0.equally_spaced(list(range(5)), 3) == [0, 2, 4]
    assert a0.equally_spaced([7, 8], 5) == [7, 8]


def test_grid_hits_exact_no_interpolation():
    gt = np.zeros((10, 12))
    gt[2, 3] = 5.0
    gt[6, 3] = 90.0                      # out of range
    gt[6, 7] = 0.5                       # out of range
    gt[3, 3] = 7.0                       # off the grid
    rows, cols = np.array([2, 6]), np.array([3, 7, 11])
    hit, val = a0.grid_hits(gt, rows, cols, 1.0, 80.0)
    assert hit.tolist() == [True, False, False, False, False, False]
    assert val.tolist() == [5.0, 0.0, 0.0, 90.0, 0.5, 0.0]


def test_discontinuity_and_bleeding():
    gt = np.zeros((9, 9))
    valid = np.zeros((9, 9), bool)
    for (y, x, d) in [(4, 4, 10.0), (4, 6, 13.0), (0, 0, 20.0), (8, 8, 30.0), (8, 6, 31.0)]:
        gt[y, x] = d
        valid[y, x] = True
    disc = a0.discontinuity_mask(gt, valid, 5, 1.25)
    assert disc[4, 4] and disc[4, 6]                    # ratio 1.3 within 2 px
    assert not disc[0, 0] and not disc[8, 8] and not disc[8, 6]   # isolated / ratio 1.03
    # I2: prediction 25 % closer than GT at the far side of a discontinuity
    pred = gt.copy()
    pred[4, 6] = 13.0 / 1.5                              # s* stays 1 (median ratio over 5 points = 1)
    ind = a0.indicators_i123(pred, gt, valid, 1.0, 80.0, 0.2, 5, 1.25, 1.25, 25.0)
    assert ind["s_star"] == 1.0 and ind["n_top"] == 1
    assert ind["I1"] == 1.0 and ind["I2"] == 1.0 and ind["I3"] == 0.0
    assert ind["far_frac_all"] == pytest.approx(2 / 5)


def test_i4_family_hand_case_no_intersection():
    base = np.ones((1, 8), bool)
    raw = np.array([[10, 10, 10, 10, 10, 10, 10, 30.0]])
    ann = np.array([[10, 10, 10, 10, 10, 10, 11.0, 0.0]])    # last pixel deleted, one pixel changed
    pred = np.array([[10, 10, 10, 10, 10, 10, 10, 10.0]])    # 10 m everywhere; pixel 7 is a GT artefact
    out = a0.i4_family(pred, raw, ann, base, 1.0, 80.0, 0.125, 2, ann_shift=(0, 0))
    # raw: s* = 1 (median of [1]*7 + [3]); errors 0 x 7, 20/30 -> AbsRel = (2/3)/8
    assert out["ars_raw"] == pytest.approx((2 / 3) / 8)
    # ann on V_ann (7 px): s* = median(1, ..., 1.1) = 1; errors 0 x 6, 1/11
    assert out["ars_ann"] == pytest.approx((1 / 11) / 7)
    assert out["I4"] == pytest.approx(((1 / 11) / 7) / ((2 / 3) / 8))
    # intersection (7 px): raw error 0 -> I4_inter undefined (NaN); delete effect 0
    assert out["n_inter"] == 7 and out["ars_inter_raw"] == 0.0 and out["delete_effect"] == 0.0
    assert np.isnan(out["I4_inter"])
    # I4b: T = the single largest |r| (pixel 7), deleted in ann; all-deleted share 1/8
    assert out["I4b_top_deleted"] == 1.0 and out["I4b_all_deleted"] == pytest.approx(1 / 8)
    assert out["I4b"] == pytest.approx(8.0)
    # 3 x 3 control: pixel 7 has an annotated neighbour (pixel 6), so nothing counts as deleted
    assert out["I4b_nb_top_deleted"] == 0.0 and out["I4b_nb_all_deleted"] == 0.0 and np.isnan(out["I4b_nb"])


def test_i4_family_pairs_raw_with_ann_shifted_by_one_one():
    """monodepth2 writes (round(u) - 1, round(v) - 1): raw[y, x] pairs with ann[y + 1, x + 1]."""
    rng = np.random.default_rng(5)
    h, w = 12, 16
    raw = np.where(rng.random((h, w)) < 0.6, 2 + 60 * rng.random((h, w)), 0.0)
    ann0 = np.where(rng.random((h, w)) < 0.8, raw * (1 + 0.01 * rng.standard_normal((h, w))), 0.0)
    ann0[-1, :] = ann0[:, -1] = 0.0
    pred = np.where(raw > 0, raw, 10.0) * np.exp(0.3 * rng.standard_normal((h, w)))
    base = np.ones((h, w), bool)
    base[-1, :] = base[:, -1] = False                 # aligned position of the last row / column leaves the image
    ann = np.zeros((h, w))
    ann[1:, 1:] = ann0[:-1, :-1]                       # the annotated map, one pixel down-right
    ref = a0.i4_family(pred, raw, ann0, base, 1.0, 80.0, 0.1, 5, ann_shift=(0, 0))
    got = a0.i4_family(pred, raw, ann, base, 1.0, 80.0, 0.1, 5, ann_shift=(1, 1))
    for k in ("I4_inter", "delete_effect", "I4b", "I4b_top_deleted", "I4b_all_deleted", "n_inter"):
        assert got[k] == pytest.approx(ref[k], nan_ok=True), k
    # I4 uses each map unshifted on its own pixels
    v_ann = base & (ann > 1) & (ann < 80)
    assert got["ars_ann"] == pytest.approx(a0.abs_rel_scale(pred[v_ann], ann[v_ann])[0])


def test_shift_map_and_window():
    a = np.arange(12, dtype=float).reshape(3, 4)
    s = a0.shift_map(a, 1, 1)
    assert s[0, 0] == a[1, 1] and s[1, 2] == a[2, 3] and np.isnan(s[2, 0]) and np.isnan(s[0, 3])
    m = np.zeros((4, 4), bool)
    m[0, 0] = True
    nb = a0.any_in_window(m, 1)
    assert nb[:2, :2].all() and nb.sum() == 4


def test_alignment_stats_debiased_and_hits():
    raw = np.zeros((8, 8))
    ann = np.zeros((8, 8))
    for y, x, d in [(2, 2, 10.0), (3, 5, 20.0), (5, 3, 15.0), (4, 4, 30.0)]:
        raw[y, x] = d
        ann[y + 1, x + 1] = d - 0.3                    # lever arm: camera Z = Velodyne x - 0.3 m
    st = a0.alignment_stats(raw, ann, raw > 0, 1, 0.05)
    assert st[(1, 1)]["n_hit"] == 4 and st[(1, 1)]["med_diff"] == pytest.approx(-0.3)
    assert st[(1, 1)]["n_agree"] == 4                  # agreement after removing the frame offset
    assert st[(0, 0)]["n_hit"] == 0 and st[(0, 0)]["n_agree"] == 0
    pooled = {f"{k[0]},{k[1]}": v for k, v in st.items()}
    b = a0.best_alignment(pooled, (1, 1))
    assert b["best_shift"] == "1,1" and b["hit_argmax"] == "1,1" and not b["blocked"]
    pooled["0,0"] = {"n_hit": 9, "n_agree": 1}         # more hits elsewhere: the cross-check fails
    assert a0.best_alignment(pooled, (1, 1))["blocked"]
    assert a0.best_alignment({"1,1": {"n_hit": 10, "n_agree": 5}, "0,0": {"n_hit": 9, "n_agree": 8}},
                             (1, 1))["blocked"]


def test_decode_and_zip_reader(tmp_path):
    img = np.array([[0, 256, 2560], [65535, 128, 0]], dtype=np.uint16)
    ok, buf = cv2.imencode(".png", img)
    d = decode_depth_png(buf.tobytes())
    np.testing.assert_allclose(d, img / 256.0)
    zp = tmp_path / "a.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("val/2011_09_26_drive_0005_sync/proj_depth/groundtruth/image_02/0000000005.png", buf.tobytes())
    r = AnnotatedDepth(zp)
    assert r.split == {"2011_09_26_drive_0005_sync": "val"}
    np.testing.assert_allclose(r.depth("2011_09_26_drive_0005_sync", "0000000005"), img / 256.0)
    assert r.depth("2011_09_26_drive_0005_sync", "0000000000") is None
    assert r.depth("2011_09_30_drive_0020_sync", "0000000005") is None
    r.close()


def _geom(n, wc_idx, z):
    g = {"consistent": np.zeros(n, bool), "inlier": np.zeros(n, bool), "well_conditioned": np.zeros(n, bool),
         "z_tri": np.full(n, np.nan), "parallax_deg": np.full(n, np.nan)}
    g["consistent"][wc_idx] = g["inlier"][wc_idx] = g["well_conditioned"][wc_idx] = True
    g["z_tri"][wc_idx] = z
    g["parallax_deg"][wc_idx] = 3.0
    return g


CFG = {"gt_range": {"lo": 1.0, "hi": 80.0}, "min_paired": 10, "top_fraction": 0.1,
       "parallax_bins_deg": [1, 2, 4, 8], "epipole_bins_px": [0, 100, 200, 400], "min_bin_points": 10}


def test_epipolar_frame_eval_paired_set_and_small_p():
    n = 40
    rng = np.random.default_rng(3)
    gt = 5 + 30 * rng.random(n)
    hit = np.ones(n, bool)
    hit[30:] = False                                   # 30 GT hits
    wc_idx = np.arange(0, 40, 2)                       # 20 well-conditioned; P = 15 (even indices < 30)
    z = gt[wc_idx] / 3.0                               # exact structure, unknown scale
    g = _geom(n, wc_idx, z)
    d = 2.0 * gt * np.exp(0.1 * rng.standard_normal(n))   # structure errors everywhere
    d[0] *= 1.5                                        # largest one, on P
    zeros = np.zeros(n)
    u0, v0 = np.arange(n, dtype=float), np.zeros(n)
    out = a0.epipolar_frame_eval(d, gt, hit, g, zeros, zeros, u0, v0, (0.0, 0.0), CFG)
    assert out["n_H"] == 30 and out["n_P"] == 15 and out["small_P"] == 0
    assert out["r_oracle_med"] == pytest.approx(0.0, abs=1e-12)     # GT vs Z_tri: no structure noise
    assert out["oracle_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert out["e1_rho"] == pytest.approx(1.0)         # Z_tri proportional to GT: |r| = |g| on P
    H = hit
    gh = np.abs(a0.centered_log_ratio(d[H], gt[H]))
    top = a0.top_mask(gh, 0.1)                         # 3 of the 30 H points
    assert top.sum() == 3
    want = gh[top & g["well_conditioned"][H]].sum() / gh[top].sum()
    assert out["share_wc"] == pytest.approx(want)
    parts = ("share_wc", "share_low_parallax", "share_outlier", "share_inconsistent")
    assert sum(out[k] for k in parts) == pytest.approx(1.0)           # mutually exclusive, exhaustive on H
    assert out["abs_rel_oracle_s_wc"] > 0
    hit2 = hit.copy()
    hit2[10:] = False                                  # P = 5 < 10
    out2 = a0.epipolar_frame_eval(d, gt, hit2, g, zeros, zeros, u0, v0, (0.0, 0.0), CFG)
    assert out2["small_P"] == 1 and np.isnan(out2["e1_rho"]) and np.isnan(out2["oracle_ratio"])


def test_oracle_ann_ratio_and_bins():
    assert a0.bin_index(np.array([0.5, 1.0, 1.9, 2.0, 9.0, np.nan]), [1, 2, 4, 8]).tolist() == [-1, 0, 0, 1, 3, -1]
    n = 20
    gt = np.linspace(5, 40, n)
    g = _geom(n, np.arange(n), gt / 2.0)
    d = gt * np.exp(np.linspace(-0.2, 0.2, n))
    assert a0.oracle_ann_ratio(d, gt, g, 1.0, 80.0, 10) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(a0.oracle_ann_ratio(d, np.zeros(n), g, 1.0, 80.0, 10))


def test_p3_inclusion_and_verdicts():
    inc = a0.p3_included_drives({"a": 20, "b": 19, "c": 30, "d": 30}, {"a": 60, "b": 30, "c": 100, "d": 101}, 20, 0.3)
    assert inc == ["a", "c"]                            # b: < 20 frames; d: 29.7 %
    assert a0.a0_2_verdict({"P1": True, "P2": True, "P3": True, "P4": True}) == "pass"
    assert a0.a0_2_verdict({"P1": True, "P2": False, "P3": True, "P4": True}) == "partial"
    assert a0.a0_2_verdict({"P1": True, "P2": True, "P3": None, "P4": True}) == "partial"
    assert a0.a0_2_verdict({"P1": False, "P2": True, "P3": None, "P4": True}) == "fail"
    assert a0.a0_1_verdict(0.6, 0.2, 0.75) == "pass"
    assert a0.a0_1_verdict(0.6, 0.2, 0.65) == "partial"
    assert a0.a0_1_verdict(0.4, 0.5, 0.9) == "fail"
    assert a0.a0_1_verdict(0.9, 0.0, 0.49) == "fail"


def test_within_group_median_spearman():
    x = np.array([1, 2, 3, 1, 2, 3, 5, 6, 7.0])
    y = np.array([1, 2, 3, 3, 2, 1, 1, 2, 3.0])
    med, per = a0.within_group_median_spearman(x, y, list("aaabbbccc"), ["a", "b"])
    assert per == {"a": 1.0, "b": -1.0} and med == 0.0


def test_i4_leverarm_corrected_removes_offset():
    rng = np.random.default_rng(3)
    h, w = 40, 60
    ann = np.zeros((h, w))
    ann[5:35, 5:55] = rng.uniform(5.0, 40.0, (30, 50))
    raw = np.zeros((h, w))
    raw[4:34, 4:54] = ann[5:35, 5:55] + 0.3          # raw[y, x] = ann[y + 1, x + 1] + 0.3 (Velodyne x vs camera Z)
    pred = np.where(ann > 0, 1.0, 10.0) * rng.uniform(0.8, 1.2, (h, w)) * 7.0
    base = np.ones((h, w), dtype=bool)
    out = a0.i4_leverarm_corrected(pred, raw, ann, base, 1.0, 80.0, 50, (1, 1))
    assert abs(out["delta"] + 0.3) < 1e-12
    rc = np.where(raw > 0, raw - 0.3, 0.0)
    v = (rc > 1) & (rc < 80)
    assert out["n_raw_corr"] == int(v.sum())
    assert abs(out["ars_raw_corr"] - a0.abs_rel_scale(pred[v], rc[v])[0]) < 1e-15
    ref = a0.i4_family(pred, raw, ann, base, 1.0, 80.0, 0.1, 50, (1, 1))
    assert abs(out["I4_corr"] - ref["ars_ann"] / out["ars_raw_corr"]) < 1e-15
    empty = a0.i4_leverarm_corrected(pred, raw, np.zeros((h, w)), base, 1.0, 80.0, 50, (1, 1))
    assert np.isnan(empty["delta"]) and np.isnan(empty["I4_corr"])


def test_effective_class():
    assert a0.effective_class("R", "") == "R"
    assert a0.effective_class("g", "") == "G"
    assert a0.effective_class("U", "") == "U"
    assert a0.effective_class("M", "R") == "R"
    assert a0.effective_class("M", "g") == "G"
    assert a0.effective_class("M", "") == "U"
    assert a0.effective_class("X", "R") == "U"


def test_cohen_kappa_hand_computed():
    # 4 items: agreement 3/4; rater a R,R,G,G; rater b R,G,G,G -> pe = 0.5*0.25 + 0.5*0.75 = 0.5
    assert abs(a0.cohen_kappa(["R", "R", "G", "G"], ["R", "G", "G", "G"]) - 0.5) < 1e-15
    assert a0.cohen_kappa(["R", "G"], ["R", "G"]) == 1.0
    assert a0.cohen_kappa(["R", "R"], ["R", "R"]) == 1.0
    assert abs(a0.cohen_kappa(["R", "G"], ["G", "R"]) - (-1.0)) < 1e-15
    assert np.isnan(a0.cohen_kappa([], []))
    with pytest.raises(ValueError):
        a0.cohen_kappa(["R"], ["R", "G"])
