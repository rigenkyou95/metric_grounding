# E1-5 / E1-6 plan: H2 (disparity shift) and H3 (geometry anchor error)

Status: **decisions D6–D9 fixed by the user on 2026-12-08** (Section 5, D8 changed to a Huber fit,
specified in Section 3.1). E1-5a has been run; E1-5b and E1-6 had not been run when these
decisions were recorded.
Source of the hypotheses: CLAUDE.md Section 7; `docs/e1_plan.md` rows E1-5 and E1-6.

## 1. What exists and what is missing [verified in code]

- The geometry candidate (`geometry/{support,anchors,alignment,candidate}.py`, protocol
  `iet_kitti_v1`) reproduces the legacy method bitwise on 0005/0009 (Phase 0 L1–L3).
- `scripts/run_candidates.py` runs per *sequence* and stores only per-frame results
  (`candidate_per_frame.csv`, masks, relative depth). It has **no split mode** and **no
  per-anchor output**; both H2 and H3 need the per-anchor data.

## 2. Steps

| Step | Content | Stage |
|---|---|---|
| E1-5a | `run_candidates.py --level L3 --split eigen_test`: TwinLiteNet++ masks + DA-V2 rel (vits) + anchors for the 697 frames, under the GT guard. New output `anchors.csv` per drive: frame, x, y, z_geo, raw (DA-V2 output at the anchor), `retained` (IQR flag), plus the existing per-frame CSV. Unit test: per-anchor output reproduces the per-frame `s_geo`. Check: on 0009 frames, `s_geo` equals the Phase 0 L3 values for the same frames. | candidate (no GT) |
| E1-5b | H2 fits and evaluation (below). | evaluation |
| E1-6 | H3 per-anchor error analysis (below). | evaluation |
| E1-7 | Report, then clean re-run on the committed code (as for E1-4). | — |

## 3. H2 design

DA-V2 relative output `raw` is affine-invariant inverse depth. All models are fitted **per
frame on the geometry anchors of that frame only** (z_geo; no LiDAR), with `x = 1 / z_geo`,
`y = raw` at the anchor pixel:
- **scale_legacy** (current method): `Z = s_geo / raw`, `s_geo` from the frozen legacy
  estimator (median of ratios after IQR). Reference row.
- **scale_huber**: `raw = a·x` (through the origin), Huber fit (3.1).
- **affine_huber**: `raw = a·x + b`, Huber fit (3.1); `Z = a / (raw − b)`.
- The D6 rule compares **affine_huber with scale_huber** (same estimator, same anchors), so the
  difference is the model form only. scale_legacy vs affine_huber is reported as well.
- Anchors used by the Huber fits: every `ratio_valid` anchor of the frame (not only the
  IQR-retained ones). Reason: the IQR filter acts on the ratio `z_geo·raw`, which is constant
  only under the scale-only model; it would remove exactly the depth trend the shift term
  models. At least 8 anchors (protocol `min_ratios`), otherwise the fit is invalid.
- The fits are a candidate-stage step (`scripts/run_anchor_fits.py`, reads only the candidate
  run, under the GT guard) and are written before any LiDAR is opened.
- Oracle counterparts (`oracle_scale_huber`, `oracle_affine_huber`; analysis only): the same
  Huber fits to LiDAR depth on the frame's road pixels (separates model form from anchor error;
  in-sample on the road pixels, so an upper bound).
- Evaluation sets: (i) **road_heldout**: `standard_eigen` pixels inside the road mask, excluding
  the anchor pixels; (ii) **all** `standard_eigen` pixels. A pixel with `raw − b ≤ 0` has no
  affine depth: it is a failure at that pixel (standard_eigen rule, counted and reported, never
  filled); metrics use the pixels valid for every compared method. A fit with `a ≤ 0` is a frame
  failure, reported.
- Frames for the D6 rule: candidate valid and both Huber fits valid (a > 0).
- Correlation of `r_i = z_geo · raw` with depth: per-frame Spearman ρ(r_i, z_geo) over the
  ratio-valid anchors (and over the IQR-retained anchors), summarised over frames; pooled
  `r_i / median_frame(r)` per depth bin 8–12, 12–16, 16–20, 20–25, 25–30, 30–40 m.
- Subsets `all` and `excl_dev` as in E1-4.

### 3.1 Huber fit (D8), all constants fixed before any run

1. Initial high-breakdown fit: scale-only `a0 = median(y / x)`; affine: Siegel repeated-median
   line (`scipy.stats.siegelslopes`, method `hierarchical`).
2. Residual scale, computed **once** from the initial residuals and then held fixed:
   `sigma = 1.4826 · median(|r0 − median(r0)|)`; threshold `delta = 1.345 · sigma`
   (1.345 = the standard constant for 95 % efficiency under Gaussian noise; not tuned on data).
3. IRLS with weights `w = min(1, delta / |r|)` until the largest relative parameter change is
   < 1e-10, at most 200 iterations; non-convergence is recorded per frame.
4. If `sigma == 0` (at least half the initial residuals identical) the fit falls back to
   ordinary least squares and the frame is flagged `degenerate_scale`.
The same procedure is used for the oracle fits (with `x = 1 / z_lidar`).

### 3.2 OLS vs Huber, and how one is chosen (user, 2026-12-08)

User: "我在今年2月使用codex进行实验时在仿射拟合时使用最小二乘法出现了严重错误……我希望同时使用两种方法，
并比较其优势后选出最合适的方法". Both estimators are therefore run on the same anchors:
`*_ols` (ordinary least squares, `geometry/robust_fit.ols_fit`) and `*_huber` (3.1), each for the
scale-only and the affine model (four anchor fits per frame, plus `scale_legacy`).

The choice must not use the test LiDAR (CLAUDE.md Section 6), so it is made **only from
ground-truth-free quantities** computed in the candidate stage over all frames with a valid
candidate, and fixed before the LiDAR evaluation is opened:
1. **Robustness of the affine fit**: frame failures (no fit or `a <= 0`) and, per frame, the
   fraction of road-mask pixels with `raw − b <= 0` (no affine depth there), averaged over frames.
2. **Anchor cross-validation**: 5 interleaved folds over the anchors of a frame (fold = index
   mod 5 in the stored row-major order); fit on 4 folds, predict the held-out anchors,
   per-frame median of `|Z − z_geo| / z_geo` (a failure counts as infinite error).
Rule: an estimator is rejected if its affine fit has more frame failures than the other by
≥ 1 % of the frames, or a mean road-pixel failure fraction higher by ≥ 0.5 percentage points.
Otherwise the one with the lower mean (over frames) affine CV error is chosen; if the two
differ by < 1 % relative, Huber is chosen (the user's D8 choice). The chosen estimator is the
primary one for the D6 rule; the other is reported in full as secondary. LiDAR results do not
change the choice.

Outcome (run `outputs/20261208-113614_anchor_fits`, GT-free): no affine frame failures for either
estimator; Huber chosen by the rule (mean affine anchor CV error 0.0103 vs 0.0115 for OLS).
The user confirmed Huber as the primary estimator on 2026-12-08 ("使用huber规则"); OLS stays as
the secondary, fully reported estimator.

The run `outputs/20261208-113312_e1_h2h3` (Huber only) was stopped before it produced any
result when this section was added; it is not used.

## 4. H3 design

Per anchor (all anchors in 8–40 m, before and after the IQR flag): LiDAR depth at the **exact
anchor pixel** (D7); signed and absolute relative error `(Z_geo − Z_lidar) / Z_lidar` against
depth, image row, lateral offset from the lane centre / image centre, distance to the road-mask
boundary (distance transform), and per drive and recording date. Coverage (fraction of anchors
with a LiDAR value) is reported.

## 5. Decisions (fixed 2026-12-08)

User's answer: "D6H2沿用你的建议，D7 H3也按照你的推荐进行，D8 仿射拟合方法使用huber鲁棒拟合，但阈值应提前计算，
D9 几何参数按照最开始的固定外参计算。"
- D6: as recommended below. D7: as recommended. D8: **Huber fit with a threshold fixed in
  advance** (Section 3.1) instead of OLS. D9: fixed extrinsics H = 1.65 m, pitch 0, 8–40 m.

The options as proposed:

- **D6 H2 decision rule** (on held-out road pixels, primary GT, subset `all`).
  Recommended: *a shift term is needed* if the affine model lowers the mean held-out road
  AbsRel by **≥ 10 % relative** compared with scale-only **and** wins on **≥ 60 %** of the frames
  where both fits are valid; *not needed* if the improvement is **< 3 %** or affine is worse;
  in between, inconclusive. The oracle pair is reported, not used in the rule.
- **D7 LiDAR for H3 / GT definition.** Z_geo is camera Z by construction, while the E1 primary
  GT (monodepth2) is Velodyne x (≈ +0.27 m, measured in E1-1).
  Recommended: H3 primary = `legacy_v1` projection (camera Z, verified bitwise against the cached GT),
  monodepth2 as secondary; H2 primary = monodepth2 (consistent with E1-4), camera Z as secondary.
  Exact anchor pixels only, no interpolation.
- **D8 affine fit.** Recommended: ordinary least squares on the IQR-retained anchors (no new
  hyper-parameter). Alternative: a robust fit (Huber), which would add a threshold that must be
  fixed before the run.
- **D9 range.** Recommended: unchanged 8–40 m anchor range, H = 1.65 m, pitch 0
  (no pitch estimation in E1); H3 reports the error by drive to show slopes.

## 6. E1-6b oracle extrinsics (user: "我认为可以先做oracle分析", 2026-12-08)

Question: how much of the H3 anchor error, and of the H2 result, comes from the fixed
extrinsics (H = 1.65 m, pitch 0)? Analysis only; every quantity is named `oracle_*`. Written
before the analysis was run.

- **Fit.** With `t = (y − c_y) / f_y`, the Camera-Z road model is `1 / Z = sin(φ)/H + (cos(φ)/H)·t`,
  which is linear in t. Fit `1 / Z_lidar` on t with the Huber procedure of 3.1 (affine). Then
  `φ = atan2(c0, c1)` and `H = 1 / hypot(c0, c1)`. Points: anchors of the E1-5 run that have a
  camera-Z LiDAR value at the exact pixel.
- **Levels.**
  - `oracle_global`: one (H, φ) for all frames.
  - `oracle_date`: one per recording date (primary; the calibration unit of KITTI).
  - `oracle_drive`: one per drive.
  - `oracle_date_lodo`: per date, fitted on the *other* drives of that date. Only for dates with
    at least 2 drives; it shows whether a date-level calibration transfers to unseen drives.
- **Re-run.** The geometry candidate (unchanged code and protocol except `camera.cam_height_m`
  and `camera.pitch_deg`) is re-run on the stored masks and DA V2 output of the E1-5a run, for
  all 697 frames. The anchor fits are recomputed (scale_legacy, scale_huber, affine_huber).
- **Report, per level.**
  - The fitted (H, φ).
  - Frame validity versus the fixed extrinsics.
  - H3 anchor error against exact-pixel camera-Z LiDAR (coverage, median signed and absolute
    error, by date and depth bin).
  - H2 metrics on `road_heldout` (monodepth2 primary, camera Z secondary). These are computed on
    frames valid under both the fixed and the oracle extrinsics, with the fixed-extrinsics
    scale_legacy as the reference row.
  - The D6 numbers for affine_huber vs scale_huber, computed descriptively: they are not a
    decision, because the anchors are LiDAR-informed.
- **Caveats.**
  - `oracle_date` / `oracle_drive` / `oracle_global` are fitted in-sample: same frames and same
    anchor pixels as the error they are scored on.
  - The fit points exist only where the fixed extrinsics put the anchor in 8–40 m.
