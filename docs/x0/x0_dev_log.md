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

(none yet: smoke runs on two scenes / drives per dataset after the user's review)
