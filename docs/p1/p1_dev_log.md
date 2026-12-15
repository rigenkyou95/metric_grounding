# P1 pilot development log (D-A26)

Every run and every choice of the P1 pilot on the development splits (DDAD dev, KITTI dev), in order.
Plan: `docs/p1/p1a_temporal_plan.md` (confirmed 2026-12-15). No test split is read in P1.

## 1. P1a implementation (2026-12-15)

Files: `src/metric_grounding/verify/temporal.py`, `src/metric_grounding/data/p1_guard.py`,
`scripts/run_p1a_temporal_signals.py`, `scripts/run_p1a_temporal_analysis.py`,
`configs/experiments/p1a_temporal.yaml`, `tests/test_p1a_temporal.py` (15 tests, all pass).

Implementation details fixed before any signal is evaluated (not stated in the plan text):
- T3 uses the population standard deviation (ddof = 0).
- Depth values are not clipped for the temporal signals; only finite, positive pixels in both frames are used.
- `T1_full` on DDAD is the whole image, on KITTI the Garg crop; `T1_roi` never uses a mask or the Garg crop.
- The gate table reports condition 3 for both datasets and gives two verdicts: reading A (condition 3 on DDAD
  dev, where D-A26.3 names the CI; KITTI reported) and reading B (condition 3 on both datasets). The user
  chooses the reading before the first analysis run.
- 2026-12-15, user choice before any signal run: **reading B** is binding (`gate.reading: B`). Condition 3 must hold
  on DDAD dev and on KITTI dev; the CI lower bound > 0.60 applies to DDAD dev only (D-A26.3 text). Reading A stays in
  `gate.json` for reference. Same day, user addition: under reading B condition 3 must be met by the same target
  variant on both datasets (`c3_same_variant_both`), no RGB-on-one / +K-on-the-other patchwork; KITTI CI reported only.
- T0 of the analysis: the baseline `b1_flip_median` AUROC on all frames must equal the R1 (DDAD,
  `20261215-025647`) and R2 dev (KITTI, `20261215-160359`) monitor values (|diff| <= 1e-12).

Smoke check (in process, no run directory, no labels read): DDAD scene 000000 frames 0-11 and KITTI drive
2011_09_28_drive_0001 frames 0-11, all 7 variants. Only the region pixel counts and Delta values were printed,
to check shapes and masks (DDAD ROI 20,086 px on the 304 x 484 grid; KITTI road ~77k px). No AUROC was computed.
Timing: about 0.25 s per DDAD frame for 7 variants with one worker (full DDAD dev about 27 min single worker),
about 0.2 s per KITTI frame.

Full test suite: one failure outside P1, `tests/test_e3_ddad_inference.py::test_guard_blocks_lidar_and_scene_json`.
It also fails without the P1 test file and passes when run alone (an earlier test module imports the
evaluation package, so the guard refuses to start): an ordering dependence that predates P1, not changed here.

## 2. P1a runs (2026-12-15, clean commit d2fbaa3)

- `outputs/20261215-211611_p1a_temporal_signals_ddad` (6 workers, about 6 min)
- `outputs/20261215-212229_p1a_temporal_signals_kitti` (4 workers, about 8 min)
- `outputs/20261215-213033_p1a_temporal_analysis` (T0 passed for all 14 baseline rows)

One configuration, run once; no signal, region or threshold was changed after seeing results. Gate D-A26.3 (reading B):
failed. Results: `docs/p1/p1a_temporal_results.md`.

## 3. Sigma direction check implementation (2026-12-15, plan `docs/p1/p1bc_plan.md` 1.2)

Files: `src/metric_grounding/eval/sigma_direction.py`, `scripts/run_p1_sigma_direction.py`,
`configs/experiments/p1_sigma_direction.yaml`, `tests/test_p1_sigma_direction.py` (9 tests).
Details fixed before the run (not stated in the plan text):
- Pixel pairing, s* and the r80 range are taken from the official R1 decomposition run `20261215-024406` (its GT run,
  all seven inference runs for the paired mask, E3 `paired_mask` / `frame_metrics`).
- `e_lin` uses clipped values: |p · median(g) / median(p) − g| with p, g clipped to [1, 80].
- Pooled decile curves and pooled segment medians come from 2-D histograms (sigma bins 0.01 on [−8, 8]; |log| error
  bins 0.01 on [0, 5]; metre error bins 0.1 on [0, 80], last bin open), medians interpolated inside a bin. Per-frame
  statistics are exact.
- Peak rule for the 0.05 sigma histogram: local maxima ≥ 5 % of the global maximum, separate only if the minimum
  between two is below 50 % of the smaller one. Monotonicity: number of sign changes of the decile medians.
- Verdict: plan 1.2 rule on the band medians of rho_lin (≥ 3 of 4 bands with median and scene-bootstrap CI on one side).
- T0: full-frame rho_log_s / rho_log_raw equal R1 `sigma_rho_scaled` / `sigma_rho_raw` (|diff| ≤ 1e-12).
Smoke check in process (scene 000000, frames 0–9, no run directory, only the T0 comparison printed): 40 values,
|diff| = 0; about 0.32 s per frame for both variants with one worker.

## 4. Sigma direction run (2026-12-15, clean commit 4d3aeab)

- `outputs/20261215-225647_p1_sigma_direction_dev` (6 workers, about 7 min; T0 passed, 25,400 values, |diff| = 0).
  One configuration, run once. Results: `docs/p1/p1_sigma_direction_results.md`.

## 5. P1b-lite (2026-12-15, GPU approved by the user)

- Code 34bdb47 (8 tests). Subset `outputs/20261215-231613_p1b_subset_prelim` (34bdb47): 600 DDAD / 280 KITTI frames.
- KITTI `outputs/20261215-231642_p1b_zoom_kitti_dev` (clean 34bdb47).
- The first DDAD start was refused before creating a run directory: the script required clean stored depth runs, and
  the E3 DDAD UniDepthV2 dev runs (20261213-031423, 044248) were run on a dirty tree (9245e49). Fix 4d0b048 (user
  "提交"): require completed only and record the stored runs' git state; T0 unchanged.
- DDAD `outputs/20261215-232236_p1b_zoom_ddad_dev` (clean 4d0b048). Analysis `outputs/20261215-233840_p1b_analysis`.
- T0 passed on all 1,760 frame-variant pairs. Kill rule: crop route killed (KITTI RGB |rho| 0.200 < 0.3, signs
  differ). One configuration, run once. Results: `docs/p1/p1b_lite_results.md`.

## 6. P1c (2026-12-16, GPU approved by the user)

- Code 2e3074f (10 tests; one needs einops and runs in mg-fm). Features run serially, GPU only:
  DDAD `outputs/20261216-000927_p1c_features_ddad_dev`, KITTI `outputs/20261216-005306_p1c_features_kitti_dev`
  (both clean 2e3074f, about 45 min and 17 min). T0 passed on 12,700 + 6,386 frame-variant pairs; GT guard blocked
  nothing.
- Analysis `outputs/20261216-011009_p1c_analysis` (clean 2e3074f, CPU, after the GPU runs). One configuration, run
  once. Pre-registered verdict: exploratory positive (UniDepthV2 +K; RGB negative).
- Post-hoc, not pre-registered and not a recorded run: within-scene AUROC of the +K primary score against the same
  200 permutations (fraction of null ≥ observed 0.165), per-drive AUROCs and DDAD CV R2 derived from recorded files.
  After review (user, 2026-12-16): the high null comes from the scene-length strata (a probe on "50-frame scene"
  alone gives KITTI +K within-scene 0.758), and the +K total is not mainly the struct head; Sections 3 and 5 revised.
  Results: `docs/p1/p1c_results.md`.
