# E3-DDAD test results (frozen config e3_ddad_v1, pre-registration D-A22)

Official run on the clean commit `ed1b8ef` (dirty = false), 2026-12-14, run once.
Analysis: `outputs/20261214-231017_e3_ddad_test_analysis` (verdicts.json, auroc_table.csv); eval
`20261214-151723_e3_ddad_eval_test`; signals `20261214-152010_e3_ddad_signals_test` (guard: 0 blocked
opens, evaluation package not imported); inference `20261214-0940…1517_e3_ddad_<variant>_test`; masks
`20261214-093118_e3_ddad_road_masks_test`. Test = 50 DDAD val scenes, 3,950 CAMERA_01 frames, all
frames valid (≥ 50 paired pixels). CIs: scene cluster bootstrap, 10,000 resamples, seed 20261208.

## Verdicts [verified, as pre-registered]

| Claim | Verdict | Basis |
|---|---|---|
| C1 frame-level failure prediction | **HOLDS** | S3 and S1+S3 meet all criteria on 4 of 5 primary rows; S1 on 3 |
| C2 UniDepthV2 σ does not rank failures | **CONTRADICTED** | UniDepthV2 + K: σ AUROC 0.678 [0.569, 0.774] (RGB-only: 0.427 [0.292, 0.563]) |
| C3 r predicts where S1 works | **FAILS** | wrong on MoGe-2 + fov (r 0.28, S1 0.809) and DA-V2 (r 1.14, S1 0.534); right on the other 3 |
| C4 risk-controlled acceptance | **FAILS** | 2 of 5 primary rows (need 3); the risk bound held on every row, the efficiency margin did not |
| Kill (C1 FAILS and C3 FAILS) | not triggered | |

## Per primary row (label AbsRel > development q80)

| Variant | pos | S1 | S3 | S1+S3 | best baseline | C4 loss (up95) | accepted vs best baseline |
|---|---|---|---|---|---|---|---|
| UniDepthV2 + K | 0.240 | 0.529 | 0.491 | 0.532 | B1 p90 0.643 | 0.042 (0.063) | 0.189 vs 0.439 |
| UniDepthV2 RGB | 0.245 | 0.937 | 0.878 | 0.937 | B2 sat 0.530 | 0.027 (0.040) | 0.685 vs 0.352 ✓ |
| Depth Pro + f | 0.331 | 0.960 | 0.981 | 0.978 | B1 median 0.739 | 0.022 (0.032) | 0.624 vs 0.250 ✓ |
| MoGe-2 + fov | 0.171 | 0.809 | 0.893 | 0.887 | B1 median 0.559 | 0.011 (0.019) | 0.459 vs 0.535 |
| DA-V2 Metric | 0.326 | 0.534 | 0.870 | 0.865 | B1 p90 0.596 | 0.035 (0.058) | 0.500 vs 0.452 |

Descriptive rows: Depth Pro w/o f S1 0.969, S3 0.976, C4 0.617 vs 0.485; MoGe-2 w/o fov S1 0.937,
S3 0.921, C4 0.757 vs 0.511. S6 (focal consistency): UniDepthV2 RGB 0.925, MoGe-2 w/o fov 0.856,
Depth Pro w/o f 0.686. 12 frames per variant had no valid F1 plane and were flagged as the rule says.

Raw test accuracy (r80): UniDepthV2 + K AbsRel 0.069, RGB 0.118; Depth Pro + f 0.210, w/o f 0.288;
MoGe-2 + fov 0.150, w/o fov 0.259; DA-V2 0.187.

## Reading [inferred]

- Cross-model disagreement (S3) is the robust GT-free detector on DDAD: AUROC 0.87–0.98 on four of five
  primary rows, 0.24–0.35 above the best image / flip baseline. It does not work on the best model
  (UniDepthV2 + K), where nothing GT-free reaches 0.65 and its failures are not scale failures.
- C2 split: UniDepthV2's own σ does rank failures with K (0.68) but is inverted without K (0.43). The
  KITTI V0 finding (σ blind to frame failures) does not transfer as a general statement.
- C3: S1 detects failures through channels that r does not measure (MoGe-2 + fov fails affinely, so S1
  is a poor scale estimator but still flags it); and on DA-V2 it does not detect them despite r ≥ 1. The
  "geometry is a model-conditional verifier, predictable from r" claim is not supported.
- C4: conformal risk control with scenes as units kept the realised loss below α = 0.05 on all 7 rows
  (upper bounds ≤ 0.063, within α + 0.02); the claim failed on the pre-declared efficiency margin
  (MoGe-2 + fov: Laplacian baseline accepts more; DA-V2: +0.048 < 0.10; UniDepthV2 + K: worse).
- Positive rates on test (0.15–0.37) differ from the development 0.20, showing the shift between the
  train-split scenes and the val scenes; all rows stayed stable.
