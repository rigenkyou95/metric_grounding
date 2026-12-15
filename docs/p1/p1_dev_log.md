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
