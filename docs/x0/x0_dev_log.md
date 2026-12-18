# X0 development log

Plan: `docs/x0/x0_precheck_plan.md` v3 (D-A29). Config: `configs/experiments/x0_precheck.yaml`.
Every run of X0 is listed here, so the number of configurations tried is visible. All X0 data are development
data; no test split is opened.

## 2026-12-17: implementation (no run yet)

Files:
- `src/metric_grounding/verify/x0_corridor.py` (method side, no GT): corridor, robust near distance with the
  4 × 4 block rule, F1 plane with its normal, contact scan, d_contact, S_c / S_int / S_plane, affine expansion
  (Huber IRLS) and S_exp, within-group AUROC.
- `src/metric_grounding/eval/x0_eval.py` (evaluation side): LiDAR to camera (KITTI image_02, DDAD), LiDAR road
  plane with calibration fallback, d*, labels, corridor split, split conformal with +inf for missed frames,
  cluster bootstrap, gate verdicts, FoE groups.
- `scripts/run_x0_signals.py` (method stage, GT guard, one run per dataset) and `scripts/run_x0_eval.py`.
- Tests: `tests/test_x0_corridor.py`, `tests/test_x0_entries.py`.

Implementation choices that the plan does not fix (written before any run):
1. X0-b compares S_c and B_S1 on the frames where both are finite (`evaluation.auroc_set: common`); each score
   on its own frames is reported as well. The gate's positive count is the one of the common set.
2. KITTI curve strata (plan 2.1): |`m4_rot_y_deg`| of the gap-1 M4 row, bins [0, 0.25), [0.25, 0.5),
   [0.5, inf) degrees per frame; frames without a valid M4 are their own group.
3. P* pixel = (round(v), round(u)) of the LiDAR projection on both datasets (pixel-centre convention, as the
   v − 0.5 contact boundary). The DDAD GT maps truncate instead; P* is used only for the split and the LiDAR
   distinct-pixel count.
4. KITTI LiDAR in the image_02 camera frame: X2 = R_rect (R X_velo + T) + K⁻¹ p4 (`P_rect_02 = K [I | K⁻¹ p4]`),
   so d* is camera Z of image_02, not Velodyne x.
5. F1 stride as the reference runs: DDAD 3 (`run_e3_ddad_signals`), KITTI 1 (`run_fm_road_scale`); the
   evaluation stage compares the recomputed f1_s with those runs (descriptive check).
6. S_c = S_int + S_plane holds to 1e-12, not bit for bit (three separate logarithms).
7. Contact columns get two more reasons than the plan lists: `road_run_short` (road run < k) and
   `invalid_depth` (non-finite FM depth on a non-road pixel). Both make the column invalid, as in the plan.
8. LiDAR road plane: at least 50 points in the band, otherwise the calibration plane (counted).
9. Corridor split: among the FM points outside the corridor, "lateral_out" if |X| > 1.5 m is the majority,
   else "vertical_out" (height or Z range).
10. DDAD conformal halves: the 75 scenes permuted with seed 20261208, first 37 / last 38, then swapped.
11. X0-d: Spearman of S_exp against Δ_t per drive (n ≥ 10) and per FoE group (pooled over drives).
12. KITTI frames without a Velodyne scan are not evaluated (the method stage still runs on them).
13. `block_min_px = 4` is frozen as in plan 2.2, so a continuous 1-px-wide vertical line fills exactly 4 pixels
    of every 4 × 4 block it crosses and passes the block rule; a sparse 1-px edge does not. Plan Section 8 says
    a 1-px edge must not pass; the test follows the frozen constant (user review 2026-12-17).

User review of the implementation (2026-12-17), fixed before any run:
- The corridor split covers missed frames too (an obstacle flying out of the FM corridor often leaves it
  empty); `x0a_split.csv` has the groups all_dangerous (eval + missed), eval_only and missed_only.
- X0-c: rows per S_c stratum (t1, t2, t3, none) besides the total; `frac_d_safe_zero` (non-missed test frames
  with q = +inf); conservativeness median with +inf included and over finite values only.
- DDAD method-stage guard: every run under `outputs/` except this run, the frame list, the road masks and the
  seven depth runs is forbidden (the pattern list missed `r1_ddad_*`, `a0_*`, ...).
- Smoke inputs (`limit_groups > 0`) give the verdict `not_judged_smoke`; the evaluation reads only the
  development rows of `frames.csv`; the annotated depth zip is hashed into `input_sha256.json`;
  `contact_scan` finds the lowest window row per column with `np.maximum.at` (same result).

## Runs

### 2026-12-17: smoke runs at 4568f18 (clean), first two scenes / drives per dataset; not part of any verdict

| Run | Content | Result |
|---|---|---|
| `outputs/20261217-173819_x0_signals_kitti_dev_smoke` | KITTI 0005 + 0011, 387 frames × 7 variants, 2 workers | completed, 80 min; GT guard: nothing blocked, eval not imported |
| `outputs/20261217-185932_x0_signals_ddad_dev_smoke` | DDAD 000000 + 000002, 150 frames × 7 variants, 2 workers | completed, 18.5 min; GT guard clean |
| `outputs/20261217-191814_x0_eval_dev_smoke` | evaluation of the two smoke runs | **failed** while writing `manifest.json` (NaN in the summary, strict JSON); every other output was written. Fixed with `json_safe` |

Findings (kept as they are; the directories are not overwritten):
- F1 recomputation equals the reference runs exactly (DDAD 1,050 rows, KITTI 4 variants × 387 rows: validity
  mismatches 0, max |Δf1_s| 0.0). Epipoles identical over the 7 variants on all 3,193 KITTI frames.
- LiDAR evaluation plane: no fallback (150 DDAD, 387 KITTI frames). n_window_primary 5 / 25 / 50 %:
  DDAD 7.5 / 22 / 84, KITTI 6 / 13 / 17.
- Runtime: about 90 % of the method stage is the F1 LMedS median; KITTI 10–20 s and DDAD 11–13 s per frame
  (7 variants). Drives 0020 (1,104 frames) and 0042 (1,170) would bound the wall time to 4–6 h per worker,
  so the KITTI jobs are now blocks of at most 200 frames (`inputs.kitti.chunk_frames`, user approval).
- **Contact scan (v3):** on KITTI the occlusion branch abstained on 305 of the 346 dangerous frames
  (7 variants), on all 49 of the main variant (959 columns, none with contact: 952 "occluded", 7 scan limit). Cause (0005/0000000010, checked
  row by row): the road mask leaves about 38 rows below the car in which the FM depth ramps from about 17.9 m to
  about 12.9 m and falls below tau_occ. S_c abstention (frames with an obstacle): KITTI main 53.2 %, all 60.5 %
  (column outcomes: contact 37.3 %, occluded 54.2 %, scan limit 4.6 %, image bottom 3.6 %); DDAD main 22.7 %,
  all 25.9 % (contact 80.6 %, occluded 17.8 %).
- User decision (2026-12-17, option A, plan v4): non-road pixels are skipped; the v3 rule stays as control
  columns (`s_c_v3`, `s_c_v3_abstain`, `n_col_v3_*`); `contact_gap_px` is recorded. Thresholds of plan
  Sections 4 and 5 and `n_min_lidar = 5` unchanged.

### 2026-12-17/18: full runs at b46c7a2 (clean, plan v4), serial, 6 workers

| Run | Content | Result |
|---|---|---|
| `outputs/20261217-205106_x0_signals_kitti_dev` | KITTI 7 development drives, 3,193 frames × 7 variants, blocks of <= 200 frames | completed, 6.5 h; GT guard: nothing blocked, eval not imported |
| `outputs/20261218-031850_x0_signals_ddad_dev` | DDAD 75 development scenes, 6,350 frames × 7 variants | completed, 11.8 h; GT guard clean |
| `outputs/20261218-150839_x0_eval_dev` | evaluation of the two runs above | completed, 23 min; X0-a pass, X0-b fail (DDAD S_c 0.595) |

Results: `docs/x0/x0_precheck_results.md`. User review 2026-12-18: verdict accepted as pre-registered, X0 closed
under D-A27.5 (no mask change, no 2D detector, no threshold rescue). Corrections from that review: contact gaps
compared in angle (DDAD 80 / 2182 ≈ 0.037 rad, KITTI 28 / 721 ≈ 0.039 rad, so the mask margin does not explain the
difference); MoGe-2 ± fov direction checked against the R1 decomposition; boundary-grazing obstacles and rain in
DDAD scenes 000101 / 000124 / 000034 (P* |X| recomputed on the evaluation side, post hoc); the sc_tertiles
abstention stratum (d_safe = 0 for 13.4 % / 15.7 % of non-missed frames, total violation 6.5 % / 17.9 %).
