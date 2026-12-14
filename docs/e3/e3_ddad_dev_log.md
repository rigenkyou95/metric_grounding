# E3-DDAD development log

Every run on the development scenes (75 train scenes, `configs/datasets/ddad_e3_scenes.yaml`)
and every choice made on them before the config freeze. Preliminary = run on a dirty tree.
No test-scene (val) frame has been processed by a method-side entry point.

## Runs (2026-12-12 / 13, preliminary)

| Run | Stage | Notes |
|---|---|---|
| `20261212-231909_e3d0_dimed_ddad_prelim`, `20261213-031309_e3d0_dimed_ddad_compare_prelim` | E3D-0 | DIMED DDAD table, 13 rows, all within tolerance (all_pass = true) |
| `20261213-004712_ddad_frames_prelim` | frame list | test 3,950 / development 6,350 frames (CAMERA_01, DGP sample order) |
| `20261213-004722_ddad_gt_prelim` | E3D-1 (eval side) | 3,950 val frames vs official gt_val: identical valid sets, max diff 3.9 mm (PNG 1/256 m quantisation); all pass |
| `20261213-0314..1404_e3_ddad_<variant>_dev` (7 runs) | E3D-2 | 7 variants x 6,350 frames, guard blocked 0 opens |
| `20261212-2329xx_e3_ddad_*_smoke3` | smoke | 3 frames, code check only |
| `20261213-153259_e3_ddad_road_masks_dev_prelim` | E3D-1b | TwinLiteNet++ road masks; 20 overlays inspected (`overlays_sheet.jpg`): drivable area correct, no ego hood; road fraction median 0.32 |
| `20261213-153712_oracle_ddad_height_check` | E3D-1b check (oracle, eval side) | every 10th dev frame (635): LiDAR road plane distance vs calibrated extrinsic z. log(H_lidar / H_cal) median -0.040 (p10 -0.079, p90 -0.006); one scene median -0.40 (not inspected yet). The calibrated H is ~6 cm (4 %) above the LiDAR road plane |
| `20261213-154735_e3_ddad_eval_dev_prelim` | eval | paired pixels over 7 variants, r80 and r200; no frame below 50 pixels |
| `20261213-155203_e3_ddad_signals_dev_aborted_stride2` | signals | stopped by me after 6 min: S1 at stride 2 took ~2.5 s per fit (4-5 h); no output used |
| `..._e3_ddad_signals_dev_prelim` | signals | S1 stride 3 |

## Choices made on the development side (none looked at a signal-vs-label result)

1. S1 road grid stride 3 (cost; ~60k points vs KITTI stride 1 ~88k). Decided from timing only.
2. S2 road statistics at quarter resolution (full-resolution sigma was not stored at inference).
3. S3 grid = V0 grid (Garg fractions of the frame). On DDAD the region starts ~120 px above the
   principal-point row, similar to KITTI.
4. H for S1 = calibrated extrinsic z. The LiDAR check above says it is ~4 % high on dev; whether to
   correct it (a dev-estimated constant) is a decision for the freeze.

## Development raw metrics (r80, 6,350 frames; descriptive)

| Variant | AbsRel | delta1 | median log bias | AbsRel after oracle scale | std log s* | AbsRel q80 |
|---|---|---|---|---|---|---|
| UniDepthV2 + K | 0.070 | 0.947 | -0.018 | 0.062 | 0.020 | 0.084 |
| UniDepthV2 RGB | 0.114 | 0.902 | -0.069 | 0.064 | 0.063 | 0.161 |
| Depth Pro + f | 0.172 | 0.675 | -0.146 | 0.082 | 0.113 | 0.231 |
| Depth Pro w/o f | 0.236 | 0.427 | -0.243 | 0.082 | 0.150 | 0.320 |
| MoGe-2 + fov | 0.152 | 0.776 | -0.041 | 0.144 | 0.063 | 0.180 |
| MoGe-2 w/o fov | 0.263 | 0.277 | -0.274 | 0.066 | 0.093 | 0.321 |
| DA-V2 Metric (VKITTI S) | 0.175 | 0.826 | +0.121 | 0.100 | 0.063 | 0.211 |

Note: MoGe-2 + fov barely improves with a per-frame oracle scale (0.152 -> 0.144) while MoGe-2
without fov does (0.263 -> 0.066): with the fov input its error on DDAD is not a scale error.
Not yet explained; to be checked before the freeze.

Check (30 random dev frames, median log(pred/gt) by GT depth band 1-10 / 10-20 / 20-40 / 40-80 m):
MoGe-2 + fov +0.195 / +0.003 / -0.121 / -0.251; MoGe-2 w/o fov -0.262 / -0.279 / -0.288 / -0.333;
UniDepthV2 + K -0.003 / -0.015 / -0.015 / -0.025. MoGe-2 without fov predicts f ~ 1525 px (p10-p90
1348-1676) against the calibrated ~2180 px, i.e. a much wider field of view, and its depth is
uniformly ~25 % short. With the true fov forced, the mean is right but depth is compressed (near
too far, far too near): the forced focal length changes MoGe's recovered shift, an affine error that
a per-frame scale cannot remove. Consistent with DIMED (MoGe-2 + K better in raw AbsRel on DDAD).
Read as a model property, not a pipeline error [inferred; the wrapper passes fov_x only, the
principal point offset (cx 928 vs W/2 968) is ~2 %].

Mechanism confirmed in the code (third_party/MoGe/moge/model/v2.py L292-304, L316-320): without
fov_x, MoGe-2 recovers focal and shift jointly from its point map; with fov_x, the focal is fixed
and only the Z shift is solved (`recover_focal_shift(..., focal=focal)`), then `Z += shift` and the
metric scale multiplies everything. MoGe-2's point map on DDAD implies a ~30 % shorter focal than the
calibration; forcing the calibrated focal makes the solver add a large shift. Least-squares fit
pred = a * gt + b on the same 30 frames (1 < gt < 80): MoGe-2 + fov a = 0.68, b = +5.0 m;
MoGe-2 w/o fov a = 0.68, b = +1.3 m. The +5 m offset is the forced-focal shift. Conclusion: with fov
the error is affine (offset + slope), not a scale; without fov it is mostly a global scale (the
wrong focal) and a per-frame scale removes most of it.

## Development analysis (`20261214-045118_e3_ddad_dev_analysis_prelim`, signals `20261213-155819_e3_ddad_signals_dev_prelim`)

Label AbsRel > dev q80 (positive rate 0.20 by construction); 6,350 frames per variant, F1 valid on
all of them. AUROC with scene-bootstrap 95 % CI (2,000 resamples; descriptive, in-sample).

| Variant | S1 | S3 | S1+S3 (LOSO) | best B1 | best B2 | S2 full mean | r (C3) |
|---|---|---|---|---|---|---|---|
| UniDepthV2 + K | 0.58 [0.50, 0.65] | 0.49 | 0.51 | 0.69 (p90) | 0.60 | 0.61 [0.52, 0.69] | 0.56 |
| UniDepthV2 RGB | 0.94 | 0.86 | 0.93 | 0.64 | 0.59 | 0.53 [0.43, 0.62] | 1.66 |
| Depth Pro + f | 0.91 | 0.94 | 0.94 | 0.67 | 0.54 | - | 1.80 |
| MoGe-2 + fov | 0.75 [0.67, 0.82] | 0.77 | 0.75 | 0.51 | 0.65 | - | 0.28 |
| DA-V2 Metric | 0.50 [0.41, 0.61] | 0.80 [0.73, 0.86] | 0.78 | 0.73 | 0.66 | - | 1.14 |
| Depth Pro w/o f | 0.94 | 0.96 | 0.97 | 0.54 | 0.56 | - | 2.38 |
| MoGe-2 w/o fov | 0.95 | 0.96 | 0.96 | 0.68 | 0.64 | - | 1.90 |

S6 (focal consistency): UniDepthV2 RGB 0.96, MoGe-2 w/o fov 0.93, Depth Pro w/o f 0.77.
S5 was NaN on the first frame of each scene and is not in this table.

CRC preview (alpha 0.05, 75 scenes, in-sample), accepted fraction S1+S3 vs best baseline:
UniDepthV2+K 0.15 vs 0.36; UniDepthV2 RGB 0.76 vs 0.28; Depth Pro+f 0.76 vs 0.32; MoGe-2+fov
0.45 vs 0.36; DA-V2 0.49 vs 0.45.

Observations for the freeze (no rule changed yet):
- C3 predictor misses on two primary rows already on dev: DA-V2 (r 1.14, S1 0.50) and MoGe-2 + fov
  (r 0.28, S1 0.75). r measures S1 as a scale estimator; MoGe-2 + fov fails affinely, so S1 is a
  poor estimator but still flags the frames.
- C4 is under-specified: "primary combined score" and the row set for the 0.10 margin are not fixed.
- UniDepthV2 + K: no GT-free signal reaches 0.70 on dev; its scale spread is small (std log s* 0.020).

## Freeze (D-A22, 2026-12-14)

- `20261214-092228_e3_ddad_freeze_dev_prelim`: constants (tau_q80, B2 signs, S1+S3 logistic, CRC
  thresholds, r) -> `configs/experiments/e3_ddad_v1_constants.json` (SHA256 60aec221…0c49).
- `20261214-092543_e3_ddad_test_analysis_dryrun_dev`: the test analysis run on development data
  (in-sample, 300 resamples) as a code check: C1 HOLDS, C2 CONTRADICTED, C3 FAILS, C4 HOLDS
  (rows UniDepthV2 RGB, Depth Pro + f, MoGe-2 + fov). Not a test result.
