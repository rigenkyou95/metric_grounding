# A0 pre-check development log (D-A28)

Every run and every choice of A0 on the development splits (DDAD dev, KITTI dev), in order.
Plan: `docs/a0/a0_precheck_plan.md` v2 (committed 6b1d6d3). No test split is read in A0.

## 1. Implementation (2026-12-16; pending user review, nothing run)

Files:
- config `configs/experiments/a0_precheck.yaml`;
- method side (GT guard): `src/metric_grounding/verify/epipolar.py`, `scripts/run_a0_epipolar_signals.py`;
- evaluation side: `src/metric_grounding/eval/a0_precheck.py`, `src/metric_grounding/data/kitti_annotated.py`,
  `scripts/run_a0_epipolar_eval.py`, `scripts/run_a0_hard_frames.py`;
- tests `tests/test_a0_epipolar.py` (11), `tests/test_a0_precheck.py` (13).

Implementation choices not spelled out in the plan (proposed; they stand once the user approves the code):

1. **|P| >= 10** (user 2026-12-16): E1, E4, P4 and the E2 diagnostic `abs_rel_oracle_s_wc` are computed only on
   frames with at least 10 paired points; the skipped non-abstained frames are counted per variant
   (`skipped_small_P` in `summary.json`).
2. **DDAD control fallback:** scene 000064 has 45 common hard frames and no frame below the q80 threshold
   (all 50 frames fail). Its control is drawn from its 5 non-hard frames and labelled `control_fallback`; the
   control medians are reported without it (`control`) and with it (`control_with_fallback`). All other
   35 scenes have regular controls.
3. **P2 variant:** P2 is judged on UniDepthV2+K (as P1, P3, P4); all variants are reported.
4. **P3 margin:** the +0.10 margin over `b1_flip_median` is required for both the pooled and the within-drive
   value. P3 = undecidable (None) when fewer than 4 drives pass the inclusion rule and the pooled part holds.
5. **Top 10 %:** the `ceil(0.1 n)` largest values (stable sort). "Mass" = sum of |g| over the top set.
6. **I2:** a top point counts as bleeding if it is a discontinuity point and gt / (s* pred) > 1.25 (both clipped
   to [1, 80]).
7. **KITTI pixel sets:** V_raw is the R2 paired mask (Garg crop, 1 < gt < 80, all 7 variants finite and > 0);
   V_ann uses the same crop and prediction validity with the annotated map. Hence the I4 denominator equals the
   R2 `abs_rel_scale`; the run checks this (and s* on DDAD vs R1) to 1e-9 and stops otherwise.
8. **Pose:** if OpenCV returns stacked essential matrices, the first is used. Well-conditioned = RANSAC inlier,
   both triangulated depths positive, parallax >= 1 deg.
9. **Stored geometry:** per-point files only for the primary gap 2; gaps 1, 3, 5 give A2 and the descriptive
   pooled E2 only.
10. **Flow median check:** the method run recomputes the median |flow| of every pair and stops if it differs
    from `pairs.csv` by more than 1e-3 (relative); the smoke test gave 4.3e-4 px (CSV rounding).

Smoke test (scratch directory, no run directory, not a result): 8 frames of 0020 through the signal and
evaluation workers, 3 KITTI and 1 DDAD frame (not in the sample) through the A0-1 workers.
- Integrity: R2 / R1 AbsRel and s* recomputed with difference 0.0.
- Panels: about 1.3 MB (KITTI) and 2.3 MB (DDAD) each.
- T0-ann on 3 frames of 0020 (first version, |log(ann / raw)| < 0.01): 16.6 % at shift (0, 0), 22.2 % at
  (-1, -1). The user identified two causes (2026-12-16), see Section 2.

## 2. Revision after the user's review (2026-12-16; pending user review, nothing run)

Cause of the misleading T0-ann (user's diagnosis, verified):
- `data/gt_monodepth2.py` L60–61 writes a point projected at (u, v) to (round(u) - 1, round(v) - 1), so raw[y, x]
  corresponds to ann[y + 1, x + 1];
- `data/gt_monodepth2.py` L8: the raw GT stores the Velodyne x coordinate, the annotated depth stores camera Z.
  The difference is a lever-arm offset of about -0.3 m (about 2 % at 15 m, above the old 1 % tolerance).

Changes:
11. **T0-ann** (`alignment_stats`, `best_alignment`): for each shift, the hit count, the median of (ann - raw)
    and the agreement |ann - raw - median| < 0.05 m after removing that frame offset. The best shift is the one
    with the highest de-biased agreement (ties: more agreeing pixels). It is cross-checked with the hit-count
    argmax. Expected shift (1, 1) (config `ann_shift`). Unless both pick it, I4b and I4b_nb are blanked in
    `kitti_i4_per_frame.csv`, `indicators_sample.csv` and `summary.json`, and I4_inter / delete_effect are
    flagged `pairing_unverified`.
12. **`i4_family`**: I4 unchanged (two independent pixel sets, maps unshifted). I4b, I4_inter and delete_effect
    pair raw[y, x] with ann[y + 1, x + 1]; raw pixels whose aligned position leaves the image are dropped from
    these. New control **I4b_nb**: a raw pixel counts as deleted only if no annotated value > 0 lies in the
    3 x 3 window around the aligned position (tolerates a 1-px jitter of the multi-frame annotation).
    I4_inter still compares camera Z with Velodyne x (the about -0.3 m offset is not removed there).
13. **E3 partition:** `share_low_parallax` = RANSAC inliers that are not well-conditioned (parallax < 1 deg or a
    non-positive triangulated depth). With `share_wc`, `share_outlier` and `share_inconsistent` the four shares
    are disjoint and sum to 1 on H (tested).
14. **E4:** `E4_ann_ratio_median_structure_fail` is reported next to `E4_ratio_median_structure_fail`.

Smoke test of the new T0-ann (scratch, not a result): 3 annotated frames (20, 60, 90) of each of the 7 dev
drives.

| Drive | hits (1,1) / (0,0) | median(ann - raw) at (1,1) | agreement (1,1) | (0,0) | (-1,-1) |
|---|---|---|---|---|---|
| 0005 | 1.56 | -0.291 m | 0.681 | 0.286 | 0.246 |
| 0011 | 1.20 | -0.308 m | 0.470 | 0.338 | 0.175 |
| 0095 | 1.27 | -0.299 m | 0.551 | 0.297 | 0.205 |
| 0001 | 1.32 | -0.337 m | 0.582 | 0.310 | 0.207 |
| 0026 | 2.72 | -0.272 m | 0.814 | 0.557 | 0.238 |
| 0020 | 1.16 | -0.354 m | 0.392 | 0.332 | 0.212 |
| 0042 | 1.15 | -0.318 m | 0.350 | 0.278 | 0.199 |

On every drive, both the de-biased agreement and the hit count pick (1, 1); pooled: not blocked.

## 3. Official runs (2026-12-16)

| Run | Commit | Status | Note |
|---|---|---|---|
| `outputs/20261216-140823_a0_hard_frames_dev` | a4a5a02 (clean) | failed | 102 panels and per-frame computation finished; the summary step raised `KeyError: 'i4_I4'` for sampled KITTI frames without an annotated map (first / last 5 frames of a drive). Kept, not used. |
| `outputs/20261216-141248_a0_epipolar_signals_dev` | a4a5a02 (clean) | completed | 89,404 rows; GT guard: no blocked open, evaluation package not imported |
| `outputs/20261216-142421_a0_epipolar_eval_dev` | a4a5a02 (clean) | completed | verdict fail (P1 met; P2, P3 within-drive, P4 not met) |
| `outputs/20261216-142718_a0_hard_frames_dev` | 79933f1 (clean) | completed | official A0-1 run; T0 max diff 0.0 (3,225 frames); T0-ann best shift (1, 1), not blocked |
| `outputs/20261216-151112_a0_leverarm_diag_dev` | 2c87923 (clean) | completed | post-hoc lever-arm diagnostic on the A0-1 run (not part of the verdict); I4 integrity max diff 0.0 (3,123 frames) |
| `outputs/20261217-161627_a0_coding_merge_prelim` | 95fbc33 + uncommitted merge script (dirty) | completed | preliminary blind-coding merge; superseded by the clean re-run below |
| `outputs/20261217-162759_a0_coding_merge_dev` | 9160451 (clean) | completed | official blind-coding merge; summary and merged_codes.csv identical to the preliminary run |

Fix (user approval 2026-12-16): `scripts/run_a0_hard_frames.py` L490 reads `r.get(k, "")` instead of `r[k]` in the
sample-indicator summary (missing values are skipped by the median). Nothing else changed; A0-1 is re-run on the
new clean commit.

## 4. Blind coding (2026-12-16 / 17)

- Claude coded all 102 panels without opening `sealed_groups.csv`; the file was sealed before the user's codes
  arrived (SHA256 `917c118f...`, `docs/a0/coding/a0_claude_codes_102.csv`).
- The user coded the 26-frame subset independently (`docs/a0/coding/a0_user_codes_26.csv`; line endings converted
  from CRLF to LF, content unchanged).
- `scripts/run_a0_coding_merge.py` reads both code sets, then unseals the groups, computes agreement (effective
  class, Cohen kappa) and class shares, and applies the plan-3.5 rule. Results: `docs/a0/a0_precheck_results.md`.
