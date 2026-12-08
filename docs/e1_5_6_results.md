# E1-5 / E1-6 results: H2 (disparity shift) and H3 (geometry anchor error)

Status: **official record = clean re-run at commit 836846c** (2026-12-08; record file
`outputs/clean_runs_e1_5_6_836846c.txt`). Every data file of the clean runs is byte-identical
to the preliminary runs listed below, so all numbers in this document hold unchanged:
- candidates: 1,450 files;
- fits: `fits.csv`, `selection.json`;
- H2/H3: `h2_per_frame.csv`, `h3_anchors.csv`, `summary.json`, `frames.txt`;
- oracle: `extrinsics.csv`, `per_frame.csv`, `anchors.csv`, `summary.json`.

| Step | Clean run (official) |
|---|---|
| candidates | `outputs/20261208-120834_clean_e1_candidates_eigen_l3` (GT guard: no blocked access, eval not imported) |
| anchor fits | `outputs/20261208-121051_clean_anchor_fits` |
| H2/H3 | `outputs/20261208-121103_clean_e1_h2h3` |
| oracle extrinsics | `outputs/20261208-121937_clean_e1_oracle_extrinsics` |

The preliminary runs below came from a dirty tree (base 3b767fe).
Design and pre-registered rules: `docs/e1_h2h3_plan.md` (D6–D9, Sections 3.1 and 3.2).
Protocol: Eigen split, Garg crop, 1 < gt < 80 m, clip [1, 80], mean over frames.

## Runs

| Step | Run | Notes |
|---|---|---|
| E1-5a candidates (L3) | `outputs/20261208-112501_e1_candidates_eigen_l3` | 697 frames, 657 valid, 126,052 anchors; GT guard clean; 0009 identical to Phase 0 L3 |
| E1-5b anchor fits | `outputs/20261208-113614_anchor_fits` | candidate stage, GT guard clean; `selection.json` |
| E1-5b / E1-6 evaluation | `outputs/20261208-113710_e1_h2h3` | GT monodepth2 bitwise = gt_depths.npz for all 657 frames |
| (not used) | `outputs/20261208-113312_e1_h2h3` | Huber-only run, stopped before any result when OLS was added |
| (superseded) | `outputs/20261208-113120_anchor_fits` | Huber-only fits, superseded by -113614 |

## Estimator choice (GT-free, plan 3.2)

Neither estimator failed: no frame with `a <= 0`. The mean fraction of road pixels with
`raw − b <= 0` was 0.039 % for OLS and 0.036 % for Huber. Affine anchor 5-fold CV error was
0.0115 for OLS and 0.0103 for Huber, so Huber was chosen (relative difference 0.109).
The user confirmed Huber as primary. In this setup the OLS failure the user saw in February
was **not reproduced**; its cause is unknown.

## H2: the D6 verdict is that **no shift term is needed** (both estimators)

Primary: subset `all`, GT monodepth2, set `road_heldout`, 657 frames.

| Method | AbsRel | RMSE (m) | δ1 | Frames with failed pixels |
|---|---|---|---|---|
| scale_legacy (s_geo) | 0.0752 | 1.241 | 0.980 | 0 |
| scale_huber | 0.0736 | 1.226 | 0.980 | 0 |
| affine_huber | 0.0818 | 1.947 | 0.963 | 16 |
| scale_ols | 0.0743 | 1.234 | 0.979 | 0 |
| affine_ols | 0.0822 | 1.952 | 0.962 | 15 |
| oracle_scale_huber | 0.0312 | 0.968 | 0.993 | — |
| oracle_affine_huber | 0.0213 | 0.494 | 0.996 | — |

- Affine vs scale with anchor fits: Huber −11.1 % (affine is worse) and affine wins 43.1 % of
  frames; OLS −10.7 % and 43.7 %. The rule gives `shift_term_not_needed` for both.
- The result is the same for `excl_dev` (Huber −11.6 %), for camera-Z GT (−11.5 %) and on all
  standard_eigen pixels (−14.5 %).
- **Oracle (LiDAR-fitted, in-sample on road pixels):** affine beats scale by 31.8 % and wins on
  91 % of frames. On all pixels the gain is 15.3 % (monodepth2 GT) and 2.4 % (camera Z).

**Interpretation [inferred, not tested]:**
- DA V2's road-pixel disparity does carry a shift: the oracle shows it.
- The geometry anchors cannot estimate that shift. 60 % of the anchors lie at 8–12 m, so
  1/Z spans a narrow range and the intercept is poorly constrained.
- The anchors also carry their own errors (H3), and an affine fit absorbs them. This would
  explain why the GT-free anchor CV prefers affine (0.010 vs 0.018) while held-out LiDAR does
  not.

**Ratio vs depth:** per-frame Spearman ρ(r_i, z_geo) has median −0.35 and IQR −0.86 to +0.66,
so there is no consistent sign. Pooled r / frame median by depth bin is 1.001, 0.998, 0.995,
0.995, 1.005 and 1.036 (30–40 m). The affine `b/a` has median −0.0015 1/m and is positive in
42 % of frames.

## H3: anchor error is dominated by a per-recording-date bias

Primary: camera-Z GT (legacy_v1) at the exact anchor pixel. Coverage is 9.4 % (11,835 of
126,017 anchors in the 657 valid frames). Signed error is `(Z_geo − Z_lidar) / Z_lidar`:
median −1.95 %, median absolute 5.67 %, mean absolute 8.08 %.

| Date (drives) | Median signed error per drive |
|---|---|
| 2011_09_26 (21) | −0.5 % to −9.1 %, **all 21 negative** |
| 2011_09_28 (1) | +11.9 % |
| 2011_09_29 (1) | +7.5 % |
| 2011_09_30 (3) | +9.6 %, +14.0 %, +14.1 % |
| 2011_10_03 (2) | +5.3 %, +7.9 % |

- **By depth:** median signed −1.7 % (8–12 m), −2.9 %, −4.3 %, −0.4 %, +5.0 %, then +18.2 %
  (30–40 m). Median absolute error rises from 4.9 % to 19.1 %. Spearman ρ(|err|, Z) = 0.22.
- **By road-edge distance:** median absolute error is 7.4 % within 5 px of the edge and 3.8 %
  at more than 80 px. ρ = −0.14.
- **By lateral offset:** median absolute error is 5.1 % for |X| < 1 m and 7.4 % for |X| > 5 m.
- The monodepth2 GT (Velodyne x) shifts the median signed error to −4.25 %, as expected
  (+0.27 m).

**Interpretation [inferred]:**
- The sign flips with the calibration date, not with the scene. The fixed H = 1.65 m,
  pitch 0 (D9) is therefore wrong in a date-specific way: the effective height or pitch differs
  per recording day.
- The growth with depth fits a pitch error better than a height error: a height error gives a
  constant relative error, while a pitch error grows with depth.
- Not yet tested: fitting H and pitch per date from LiDAR (oracle) would show how much of the
  anchor error is extrinsic.

## E1-6b: oracle extrinsics (analysis only; plan Section 6)

Run: `outputs/20261208-115243_e1_oracle_extrinsics` (preliminary; clean: -121937, identical). Here (H, pitch)
is fitted with Huber to `1/Z_lidar = sin(φ)/H + cos(φ)/H · t` on the E1-5 anchors that have a
camera-Z LiDAR value. The candidate is then re-run with that camera on all 697 frames. In the
fixed level it reproduces every stored `s_geo` exactly; this is checked in code.

**Fitted extrinsics.** These are in-sample fits; the fixed extrinsics are H = 1.65 m, pitch 0°.

| Level | H (m) | pitch (°) | points |
|---|---|---|---|
| global | 1.712 | +0.20 | 11,835 |
| 2011_09_26 | 1.704 | −0.04 | 9,057 |
| 2011_09_28 | 1.793 | +1.77 | 561 |
| 2011_09_29 | 1.695 | +0.83 | 281 |
| 2011_09_30 | 1.691 | +1.10 | 1,375 |
| 2011_10_03 | 1.628 | +0.43 | 561 |

**H3 under the oracle cameras.** Anchor error against exact-pixel camera-Z LiDAR, subset `all`:

| Camera | median signed | median abs | mean abs | 30–40 m median signed |
|---|---|---|---|---|
| fixed | −1.95 % | 5.67 % | 8.08 % | +18.2 % |
| oracle_global | −0.68 % | 5.35 % | 7.92 % | +14.6 % |
| oracle_date | +0.10 % | 3.60 % | 5.64 % | +7.5 % |
| oracle_drive | +0.19 % | 3.39 % | 5.36 % | +8.7 % |
| oracle_date_lodo | +0.04 % | 3.70 % | 5.57 % | +8.9 % |

With a date-level camera the per-date sign pattern disappears: every date has a median signed
error within ±0.5 %. Leave-one-drive-out within a date is almost as good as the in-sample date
fit (3.70 % vs 3.60 %), so **the extrinsic error is a property of the recording date and
transfers to unseen drives of the same date**. This covers only the dates with at least 2
drives: 09_26, 09_30 and 10_03, 608 frames.
A positive bias at 25–40 m remains (+5 % to +9 %). Its cause is not identified [hypotheses:
road slope or non-planarity, segmentation near the far end of the road].

**H2 under the oracle cameras.** Road held-out AbsRel, GT monodepth2, subset `all`, paired with
the fixed camera on identical pixels:

| Camera | frames | scale_legacy | vs fixed | scale_huber | affine_huber | affine vs scale (Huber) | affine wins |
|---|---|---|---|---|---|---|---|
| fixed | 657 | 0.0752 | — | 0.0736 | 0.0820 | −11.4 % | 43 % |
| oracle_global | 657 | 0.0717 | −4.7 % | 0.0699 | 0.0753 | −7.7 % | 47 % |
| oracle_date | 657 | 0.0540 | −28.3 % | 0.0528 | 0.0542 | −2.6 % | 53 % |
| oracle_drive | 655 | 0.0521 | −30.9 % | 0.0511 | 0.0516 | −0.9 % | 59 % |
| oracle_date_lodo | 608 | 0.0543 | −26.3 % (fixed 0.0737) | 0.0532 | 0.0548 | −2.9 % | 50 % |

`excl_dev` gives the same picture (date level −28.0 %). With camera-Z GT the scale gains are
similar (date level −28.9 %), but affine remains worse by 7–8 %.

**Reading [inferred]:**
- Correct extrinsics remove about 28 % of the geometry candidate's road AbsRel, which is much
  more than anything the alignment model changes.
- A single global correction is not enough (−4.7 %), because the dates differ in different
  directions.
- Even with LiDAR-corrected extrinsics, the anchor-fitted shift term does not help: at best it
  ties with scale-only (oracle_drive −0.9 %). The LiDAR-fitted affine model still gains 32 %.
  So the anchors still cannot identify the intercept (narrow 1/Z range, residual far-range
  error), and the H2 verdict does not depend on the extrinsics error.

## Open points

- 0052: only 2 of 25 frames are valid (no geo points). The segmentation failure is not yet
  checked.
- No LiDAR value exists at 90.6 % of the anchors, so H3 statistics come from a 9.4 % sample.
