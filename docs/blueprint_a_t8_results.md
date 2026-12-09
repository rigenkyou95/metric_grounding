# T8 results: flow-plane estimator M4, E-A2 and E-A3

Status: **preliminary** (dirty working tree, base 81e64b3). Every number below comes from the
runs in Section 1. The official record will be a clean re-run on a commit, after the user's
review. The KITTI-fine-tuned secondary row and the descriptive gap sweep on test are still
pending (Section 6).
Labels: [verified] = checked in a run listed here; [declared] = fixed in the config before the
run; [descriptive] = no hypothesis attached; [inferred] = reading of the numbers, not tested.

Plan: `docs/blueprint_a_plan.md` Section 5 (E-A2, E-A3) and Section 8 (T8). Experiment config:
`configs/experiments/e_a2_e_a3_flow_plane.yaml` v1 (SHA256 `63973c3c…fdc6`). It was written
before any T8 run. Frozen method config: `configs/methods/flow_plane_v1.yaml` (SHA256
`110750f2…003a`), decision D-A14.

## 1. What was added and run

Code:
- `src/metric_grounding/geometry/flow_plane.py`: M4 from the stored T7 grid correspondences.
  - Road selection and flow gates.
  - Homography → (R, T/H, pitch, roll) of frame t, from pair (t − gap, t), so it is causal.
  - E-A3 helpers: plane depth, epipolar distance, static-point triangulation, and a Huber fit
    whose Siegel start is capped at 2,000 points.
- `geometry/homography.py`: `skew_batch` replaces a per-point Python loop in
  `transfer_jacobian`. Output is element-wise identical (test). It is about 3× faster.
- `scripts/run_flow_plane.py`: method stage with the GT guard in every worker process. It has
  a development grid mode and a frozen mode, the frozen mode with the E-A3 rows.
- `scripts/run_e_a2_e_a3_eval.py`: evaluation, the selection rule, HA2 and the E-A3 rule.
- Tests: `tests/test_flow_plane.py` (12) and `tests/test_e_a2_e_a3_eval.py` (7). Exact synthetic
  recovery of pitch, roll, R and T/H. Outlier rejection, degeneracy, gates, masks, epipolar
  gate and static depths, the capped Huber fit, the selection rule and the D6 rule. Full suite
  (mg-repro): 303 passed, 11 skipped.

Runs (all completed; GT guard: no blocked open, evaluation code not imported):

| Split | Stage | Run |
|---|---|---|
| dev | grid, 96 candidates (12,695 pairs × 24 per gap) | `outputs/20261209-095015_flow_plane_grid_dev` |
| dev | selection | `outputs/20261209-115230_e_a2_select_dev` |
| dev | frozen M4 + E-A3 rows | `outputs/20261209-115337_flow_plane_dev` |
| dev | E-A2 / E-A3 evaluation | `outputs/20261209-120234_e_a2_e_a3_eval_dev` |
| test | frozen M4 + E-A3 rows, run once | `outputs/20261209-121745_flow_plane_test` |
| test | E-A2 / E-A3 evaluation | `outputs/20261209-130058_e_a2_e_a3_eval_test` |

All development runs are listed in `docs/blueprint_a_dev_log.md`, smoke runs included.

## 2. Development selection (D-A14) [verified]

The rule was declared in config v1. Stratum: dev frames t ≥ 5 with O2 ok and OXTS speed
> 2 m/s, 2,884 frames. Eligible configurations have coverage ≥ 0.95. The objective is the
pooled median |pitch error|. The tie band is 0.01°, broken by the largest per-date bias.

Result:
- 27 of 96 candidates were eligible.
- Chosen: **gap 1, eroded_ts (5 px), cycle ≤ 0.5 px, no uncertainty gate**. Objective 0.216°,
  coverage 0.980.
- Every gap-1 configuration was within 0.216–0.258°.
- Gap 2: at best 0.29° (coverage 0.84–0.87, not eligible); its three eligible
  configurations reach 0.34–0.38°.
- Gap 3: never eligible (coverage ≤ 0.87); at best 0.31°.
- Gap 5: never eligible (coverage ≤ 0.65).
- Without a cycle gate, larger gaps break down, with dates biased by several degrees.

[inferred] Longer baselines do not help here. Flow quality on the road (occlusion, texture,
motion blur) degrades faster than the baseline gain.

## 3. E-A2: flow-plane pitch against O2

Frozen M4 configuration. HA2 stratum: frames t ≥ 1 with O2 ok and OXTS speed > 2 m/s.

| | dev (7 drives) | **test (28 drives)** |
|---|---|---|
| frames in stratum / valid M4 | 2,908 / 2,849 | 16,762 / 16,254 |
| coverage | 0.980 | **0.970** |
| median \|pitch error\| | 0.216° | **0.313°** (CI 0.267–0.351) |
| median signed pitch error | +0.071° | +0.128° (CI 0.086–0.179) |
| 90th percentile \|pitch error\| | — | 1.35° |
| median \|roll error\| | 0.46° | 0.58° |
| largest \|per-date bias\| | 0.36° (09_29, 22 frames) | **0.689°** (09_29) |

CI = cluster bootstrap over drives, 10,000 resamples, seed 20261208, percentile 95 %.

Per-date test bias (median signed pitch error):

| Date | Frames / valid | Median | Median \|e\| |
|---|---|---|---|
| 09_26 | 7,002 / 6,685 | +0.141° (CI 0.073–0.191) | 0.270° |
| 09_28 | 78 / 78 | −0.119° (one drive) | 0.233° |
| 09_29 | 562 / 550 | **+0.689°** (one drive) | 0.768° |
| 09_30 | 3,864 / 3,782 | +0.121° (CI −0.051–0.148) | 0.322° |
| 10_03 | 5,256 / 5,159 | +0.077° (CI 0.062–0.170) | 0.354° |

**HA2 does not hold** under the declared rule. The median 0.313° is above 0.3°, and the 09_29
bias of 0.689° is above 0.2°. Four of five dates are within ±0.15°.

**The kill / re-plan criterion is not triggered.** The median is 0.313°, below 0.6°. By plan
Section 5, the flow term therefore stays a full measurement in M5. It is not reduced to
temporal coupling.

Breakdowns on test [descriptive]:
- By OXTS speed, median |pitch error|:
  - 0–2 m/s: 1.37° (valid on 792 of 1,918 frames);
  - 2–5 m/s: 0.67°;
  - 5–10 m/s: 0.32°;
  - 10–20 m/s: **0.215°**;
  - above 20 m/s: 0.19° (70 frames).
  This is the P6 degeneracy (short baseline) seen on real data.
- By |yaw rate| (speed > 2 m/s):
  - below 2°/s: 0.28°;
  - 2–5°/s: 0.34°;
  - 5–10°/s: 0.36°;
  - above 10°/s: 0.64°.
- Eigen-697 frames in the stratum (599, 586 valid): 0.272°. Its per-date bias reaches 1.38° on
  a date with only a few Eigen frames.
- Translation check (|T/H| against the OXTS distance between t − 1 and t, speed > 2 m/s):
  - with |t| × 1.65: median ratio 0.978, median |log ratio| 0.052;
  - with the O2 height: 0.985.
  - The flow homography's translation is therefore consistent with the vehicle motion to
    about 2 % in the median.
- Invalid M4 frames on test (whole drives, all speeds), out of 18,894:
  - too few correspondences after the gates: 739;
  - small translation (stops): 674;
  - no admissible decomposition: 340;
  - no pair (first frame of a drive): 28;
  - too few inliers: 3.

[inferred] The error falls with speed, which fits the formal model. The 09_29 test drive
(2011_09_29_drive_0071) has the same sign of bias as the 09_29 dev drive (+0.36° / +0.51°).
That suggests something systematic for that date, such as road slope or curvature against the
locally planar O2 corridor, or the calibration, rather than noise. This was not tested.

## 4. E-A3: does the shift help once the pitch comes from flow? [verified]

Rule (E1 D6, declared): the affine fit is "needed" if the mean all-pixel held-out AbsRel
improves by ≥ 10 % relative and the affine fit wins on ≥ 60 % of the frames. It is "not
needed" if the improvement is < 3 % or the affine fit is worse. GT is monodepth2. The pixels are
the standard_eigen GT mask minus the fit pixels. Each pair is scored on the intersection of its
valid pixels.

| | Frames | Scale AbsRel | Affine AbsRel | Improvement (CI) | Affine wins (CI) | Verdict |
|---|---|---|---|---|---|---|
| **E-A3a** road anchors (test) | 16,796 | 0.1382 | 0.1424 | −3.0 % (−5.1 to −0.4 %) | 0.535 (0.50–0.59) | **affine not needed** |
| **E-A3b** + static points (test) | 16,796 | 0.1492 | 0.1943 | −30.2 % (−40.3 to −23.8 %) | 0.294 (0.26–0.35) | **affine not needed** |
| E-A3a (dev) | 2,897 | 0.1303 | 0.1390 | −6.7 % | 0.492 | not needed |
| E-A3b (dev) | 2,897 | 0.1359 | 0.1748 | −28.6 % | 0.337 | not needed |

Secondary results [descriptive]:
- Camera-Z GT gives the same verdicts (−3.6 % and −32 %).
- On road held-out pixels, E-A3a is "inconclusive": +5.1 %, wins 0.60. E-A3b is "not needed".
- Per date, E-A3a is negative on all five dates (−1 % to −12 %), and E-A3b on all five
  (−22 % to −72 %).
- Eigen-697: −0.7 % and −32 %.

Descriptive table. Test, monodepth2, all held-out pixels, identical pixels per frame,
16,760 frames:

| Row | AbsRel | RMSE (m) | δ1 |
|---|---|---|---|
| M0 (fixed H, pitch 0) | 0.1550 | 5.77 | 0.829 |
| M2 (single-frame depth plane, E-A1) | 0.1362 | 5.53 | 0.849 |
| M4 scale (road anchors, flow plane) | 0.1391 | 5.29 | 0.831 |
| M4 + static scale | 0.1510 | 5.07 | 0.803 |
| M4 P5 scale (M2 fit, flow normal) | 0.1363 | 5.52 | 0.849 |
| oracle_frame_plane_scale (O2 plane, same anchors) | 0.1216 | 5.34 | 0.867 |
| oracle_frame_scale (O3, in-sample) | 0.1266 | 5.56 | 0.857 |

Affine group (16,711 frames): M4 affine 0.1369, M4 + static affine 0.1913, M4 P5 affine
0.1375, **oracle_frame_plane_affine 0.1086** (its scale counterpart is 0.1173), O3 affine 0.1013.

Reading [inferred]:
- **With the flow pitch, the shift still does not help.** The shift fitted on road anchors
  takes noise out of the extrapolation, as F3 found with the fixed pitch.
- The static triangulated points make it clearly worse. They are about 7,700 per frame,
  against about 2,200 road anchors. Their depth errors grow with Z², and they carry the M4
  translation error as well.
- With the **LiDAR plane**, the affine fit does gain 7 % over scale-only (0.1086 vs 0.1173). So
  the shift is real, as F3 also found. But the plane must be more accurate than the flow plane
  (about 0.3° median) for it to be identifiable. This agrees with E-A0 / D-A10, where the
  Cramér–Rao std of b exceeded its typical size. M5 v1 without δ stays as decided.
- **The M4 scale is not better than M2.** On all pixels it is 0.1391 vs 0.1362; on road
  held-out pixels it is 0.078 vs 0.058. The P5 scale equals M2 almost exactly (0.1363). The
  reason: the DA V2 scale from the road plane is fixed mainly by the plane coefficient c_y
  (a ≈ H c_y / n_y), and n_y ≈ 1 for any small pitch. The flow pitch therefore helps the scale
  little in a single frame. Its value for M5 lies in the pitch and roll state and in the
  temporal coupling, not in the one-frame scale.

## 5. Cost [verified]

Measured on CPU, numpy with one BLAS thread per process:
- M4: median 347 ms per frame on test. RANSAC (500 iterations) dominates.
- E-A3 rows: 782 ms per frame. The stride-1 M2 fit and the static points dominate.
- Test method stage: 2,587 s wall with 10 processes.
- Evaluation with the O3 affine fits: about 1 h.

## 6. Pending

- **KITTI-fine-tuned SEA-RAFT secondary row (D-A2)**: `run_flow.py --split test --secondary
  --gaps 1 --no-dense`. Two attempts failed with CUDA out of memory, at about 2,000 and 8,000
  of 18,866 pairs. Both ran in parallel with CPU stages that held 8.7 GB of the 15.8 GB system
  RAM. [hypothesis: system memory pressure under WDDM, not the GPU itself, which used 1–3 GB of
  12 GB.] The failed run directories `outputs/20261209-115337_flow_secondary_kitti_test_g1` and
  `outputs/20261209-120848_flow_secondary_kitti_test_g1` and their logs
  (`outputs/t8_flow_secondary_test_attempt{1,2}_oom.log`) are kept. A third attempt runs
  alone. Then: M4 on it (`run_flow_plane.py --flow-run … --no-e-a3`) and E-A2.
- **Descriptive gap sweep on test** (gaps 2, 3, 5 with the frozen gates,
  `--gap-override`, M4 only). It answers the plan's "report against frame gap". It is labelled
  descriptive and cannot change the frozen gap.
- **Official record**: clean re-run of every run of Section 1 on a commit, after the user's
  review.
