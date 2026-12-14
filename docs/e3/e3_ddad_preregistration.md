# Pre-registration: E3-DDAD test run (C1–C4 on the 50 DDAD val scenes)

Status: **draft for approval** (2026-12-14). Becomes binding when committed after the user's approval
(decision D-A22). Test-scene entry points refuse to run unless this document is committed, unchanged,
on a clean tree, and the config below has the declared SHA256 (`src/metric_grounding/utils/prereg.py`).

config_sha256: b9694d66759857f65c122091a2c641e058a9e80f5089adf809f9f03f63163e07  configs/experiments/e3_ddad_v1.yaml

The config pins the constants file (`configs/experiments/e3_ddad_v1_constants.json`, SHA256
`60aec221…0c49`) and through it every number fixed on the development scenes.

## 1. What is tested

Plan: `docs/e3/e3_ddad_plan.md` (D-A21, amended). Claims C1–C4, rules in the config `rules` block,
applied by `scripts/run_e3_ddad_test_analysis.py` without any fitting on test data.

- **C1** frame-level failure prediction: a candidate in {S1, S3, S1+S3} reaches AUROC ≥ 0.70 with scene
  CI low > 0.60 and beats the best baseline (B1 median / p90, signed B2; best = highest test AUROC on
  the row) by ΔAUROC ≥ 0.05 with CI low > 0, on ≥ 3 of the 5 stable primary rows. WEAK / FAILS as config.
- **C2** UniDepthV2 σ (full-frame mean) does not rank failures: REPLICATED / CONTRADICTED / INCONCLUSIVE
  on UniDepthV2 + K and RGB-only, thresholds as config.
- **C3** the development ratio r predicts where S1 is a usable detector (r ≥ 1 → test S1 AUROC ≥ 0.70;
  r < 1 → < 0.65). Rule unchanged from D-A21 although the development scenes already disagree on two
  rows (DA-V2 r 1.14, S1 0.50; MoGe-2 + fov r 0.28, S1 0.75); this is stated here before the test run.
- **C4** risk-controlled acceptance with the frozen S1+S3 logistic score and the development CRC
  threshold (α = 0.05, scenes as units): per primary row, test mean scene loss ≤ α, one-sided 95 %
  scene-bootstrap upper bound ≤ α + 0.02, and accepted fraction ≥ best baseline's + 0.10 (each baseline
  with its own development CRC threshold). HOLDS on ≥ 3 of the 5 primary rows.
- Kill: C1 FAILS and C3 FAILS → re-plan the verifier line before any new dataset download.

Primary rows: UniDepthV2 + K, UniDepthV2 RGB-only, Depth Pro + f, MoGe-2 + fov, DA-V2 Metric (VKITTI
Small). Descriptive rows: Depth Pro w/o f, MoGe-2 w/o fov. A row is unstable if its test positive rate is
< 5 % or > 95 %; unstable rows count as not met for C1 and C4 and are skipped by C3.

## 2. Choices fixed on the development scenes (D-A22)

1. H for S1 = calibrated extrinsic z (the LiDAR road plane is ~4 % lower on dev; reported only).
2. C3 rule kept as written (see above).
3. C4 completed: score = S1+S3 logistic fitted on all development frames, frozen coefficients; margin
   judged per primary row, ≥ 3 of 5 rows (aligned with C1).
4. S5 descriptive only. S1 road grid stride 3. S2 road statistics at 1/4 resolution. Frames without a
   valid F1 plane are flagged (S1 = row max + 1, combo probability 1) and counted.
5. Labels: AbsRel (1 < gt < 80, clip [1, 80], paired pixels over all 7 variants) > development q80 of
   the variant. τ values in the constants file (e.g. UniDepthV2 + K 0.0843, Depth Pro + f 0.2312).

Development numbers that informed these choices are in `docs/e3/e3_ddad_dev_log.md`; a dry run of the
analysis on the development scenes (in-sample, 300 resamples) gave C1 HOLDS, C2 CONTRADICTED, C3 FAILS,
C4 HOLDS. These are not test results.

## 3. Procedure (run once)

On a clean commit containing this document:
1. `run_e3_ddad_road_masks.py --role test`, `run_e3_ddad_inference.py --role test` for the 7 variants
   (≈ 7 h GPU), `run_e3_ddad_signals.py --role test` (≈ 8 h CPU), each with `--preregistration
   docs/e3/e3_ddad_preregistration.md`;
2. `run_e3_ddad_eval.py` on the test inference runs with the existing GT run (E3D-1 passed);
3. `run_e3_ddad_test_analysis.py` → `verdicts.json`. Verdicts are reported as they come out, together
   with the descriptive rows, the 200 m sensitivity and fixed-τ labels.

If a run fails for a technical reason (crash, disk), it is resumed or repeated with the same config and
the failure is reported. Any change to the config or constants makes `e3_ddad_v2`, and both versions
are reported.

## 4. Provenance of the development inputs

Development runs were made on a dirty tree (preliminary) with code that is committed unchanged in its
logic (inference 979a249; signals, eval, freeze and analysis in the commit carrying this document). The
frozen constants were computed from them (`outputs/20261214-092228_e3_ddad_freeze_dev_prelim`).
