# T5 results: E-A1 single-frame depth-plane on Eigen-697

Status: **official record = clean re-run at commit 0138478** (Section 7). Its data files are
byte-identical to the preliminary dirty-tree runs (base 0c2cf6a) listed in Section 1, so every
number in this document holds unchanged.
Labels: [verified] = checked in this run; [declared] = fixed in the config before the run;
[descriptive] = no hypothesis attached; [post hoc] = analysis chosen after seeing results;
[hypothesis] = not tested.

Experiment config: `configs/experiments/e_a1_depth_plane.yaml` (version 1, written before the
first E-A1 run on test data; SHA256 in both run manifests). Plan: `docs/blueprint_a_plan.md`
Section 5 (E-A1); decisions D-A9 (M2-McC), D-A10 (notation), D-A11 (threshold 0.0646 and
the 3-D-plane date oracle).

## 1. Runs

| Stage | Run | Notes |
|---|---|---|
| Method (GT guard) | `outputs/20261208-184855_plane_estimates_e_a1` | 697 frames. M2 valid on 677, M2-band on 656, M2-McC on 678. No blocked open attempt, evaluation code not imported. Median CPU time per frame: M2 229 ms, M2-band 104 ms, M2-McC 1.44 s. |
| Evaluation | `outputs/20261208-191120_e_a1_eval` | Reproduction checks R1–R3 passed (below); `summary.json`, `per_frame_metrics.csv`, `per_frame_geometry.csv`, `checks.json` |
| Dev debug (0005) | `outputs/20261208-184341_dev_plane_estimates_0005` | Sign-convention check only; listed in `docs/blueprint_a_dev_log.md` |

Inputs (official clean runs, hashed in `input_sha256.json`): E1-5 candidates
`-120834_clean_e1_candidates_eigen_l3`, E1-6b `-121937_clean_e1_oracle_extrinsics`, E1 H2/H3
`-121103_clean_e1_h2h3`, D-A11b extrinsics `-180236_oracle_plane_extrinsics`, O2
`-172458_clean_oracle_plane_test`, GT cache `-171014_clean_gt_cache`.

**Reproduction checks [verified]** (`checks.json`, all exact float equality):
- R1: 3,485 E1-6b rows (5 camera levels × 697 frames). Every value matches: s_geo, anchor
  Huber fits, all monodepth2 / camz metrics, common pixel counts and mask SHA256.
- R2: 1,314 E1 oracle fits (657 frames × 2 GT definitions): (a, b, n) match.
- R3: M0 `s_geo` matches the stored E1-5 value on all 697 frames.

## 2. Methods and pixel sets [declared]

- **M2**: every road-mask pixel → Huber plane fit `raw = c·r` → `decompose_b0` with b = 0 and
  H = 1.65 m → depth `a · D_rel`, `a = H|c|`. Needs at least 2,000 road pixels (the E-A0
  value).
- **M2-band** [descriptive]: M2 on the rows whose nominal road depth (H 1.65 m, pitch 0) lies
  in 8–40 m.
- **M2-McC** [descriptive, D-A9]: same pixels. Points `X = D_rel · r`, LMedS plane (1,000
  samples, seed 0 per frame), one Rousseeuw refinement step, `s = H / c`.
- Oracles: O1 = the four E1-6b levels; the three D-A11b `*_plane3d` levels; O2 per frame in
  M0 (`oracle_frame_plane_m0`), O2 height in M2 (`_m2h`), and O2 normal + height in P5
  (`_p5_scale`, `_p5_affine`); O3 = `oracle_frame_scale` / `_affine` (E1 definition).
- Primary pixel set `road_heldout` = GT mask ∩ road mask minus the anchor pixels of the five
  E1-6b camera levels (the E1-6b set). Scale-only rows are scored on identical pixels.
  Secondary sets: `road_heldout_allanchors` (also minus the plane3d and O2-in-M0 anchors) and
  `all` (every standard_eigen pixel). Affine rows are a separate group.

## 3. HA1a: **holds** [verified against the declared rule]

Primary: road held-out, GT monodepth2, scale group, subset `all`, the 657 frames F_A where
M0 and O1-date are both valid. M2 is valid on all 657, so no fallback was needed.

| Row | AbsRel | RMSE (m) | δ1 | Gap closed vs O1-date | vs plane3d-date |
|---|---|---|---|---|---|
| M0 (fixed H 1.65, pitch 0) | 0.0753 | 1.250 | 0.980 | 0 | 0 |
| **M2** | **0.0574** | 1.178 | 0.982 | **0.84** | 1.17 |
| M2-band | 0.0560 (655 fr.) | 1.201 | 0.979 | 0.91 | 1.26 |
| M2-McC | 0.0576 | 1.169 | 0.983 | 0.83 | 1.16 |
| oracle_global | 0.0718 | 1.250 | 0.981 | 0.17 | 0.23 |
| oracle_date (O1) | 0.0541 | 1.039 | 0.988 | 1 | 1.38 |
| oracle_drive | 0.0522 (655) | 1.026 | 0.988 | 1.10 | 1.51 |
| oracle_date_lodo | 0.0544 (608) | 1.028 | 0.989 | 0.96 | 1.34 |
| oracle_date_plane3d | 0.0600 | 1.048 | 0.987 | 0.72 | 1 |
| oracle_drive_plane3d | 0.0586 | 1.036 | 0.987 | 0.79 | 1.09 |
| oracle_date_lodo_plane3d | 0.0598 (608) | 1.037 | 0.987 | 0.69 | 0.97 |
| oracle_frame_plane_m0 (O2 in M0) | 0.0503 (653) | 0.935 | 0.991 | 1.16 | 1.61 |
| oracle_frame_plane_m2h (O2 H in M2) | 0.0550 (654) | 1.189 | 0.984 | 0.94 | 1.30 |
| oracle_frame_plane_p5_scale | 0.0554 (654) | 1.192 | 0.985 | 0.92 | 1.27 |
| oracle_frame_scale (O3) | 0.0312 | 0.969 | 0.993 | 2.08 | 2.88 |

Rows with fewer frames are compared with M0 on their own frames (M0 is 0.0737 on the 608
LODO frames). Gap fractions above 1 mean the row is better than the reference oracle.

- **Rule:** M2 0.0574 ≤ 0.0646. The hypothesis holds.
- **Cluster bootstrap over 28 drives** (10,000 resamples, seed 20261208):
  - M2 AbsRel CI [0.0496, 0.0685]. The upper end lies above the threshold. The declared rule
    uses the point estimate, but the margin is not statistically secure.
  - M2 − M0 CI [−0.0255, −0.0102], which excludes 0.
  - Gap fraction vs O1-date: 0.84, CI [0.54, 1.10].
- **The result is robust to the secondary choices:**
  - `road_heldout_allanchors`: identical to four decimals;
  - `excl_dev`: M2 0.0576 vs M0 0.0754;
  - camz GT: M2 0.0527 vs M0 0.0712 and O1-date 0.0507;
  - affine group (pixel intersection): M2 0.0575 vs M0 0.0751.
- **All standard_eigen pixels [descriptive]:** M0 0.1447, M2 0.1363, M2-McC 0.1359, O1-date
  0.1333, plane3d-date 0.1323.
- **M0 and O1-date differ slightly from F1.** Here they are 0.07533 and 0.05407. On the E1-6b
  pixel sets the same frames give 0.07525 and 0.05397, and R1 reproduces those exactly. In
  E1-6b each level was scored on the pixels where its affine anchor fit was also valid. Here
  scale rows are scored without that restriction.

**Per date** (road held-out AbsRel, F_A) [descriptive; 5 dates, two with one drive]:

| Date (drives, frames) | M0 | M2 | M2-McC | O1-date | plane3d-date | O2 in M0 |
|---|---|---|---|---|---|---|
| 09_26 (21, 486) | 0.0734 | 0.0597 | 0.0599 | 0.0542 | 0.0604 | 0.0504 |
| 09_28 (1, 25) | 0.1114 | 0.0541 | 0.0540 | 0.0641 | 0.0658 | 0.0664 |
| 09_29 (1, 24) | 0.0787 | 0.0441 | 0.0436 | 0.0577 | 0.0705 | 0.0429 |
| 09_30 (3, 73) | 0.0814 | 0.0512 | 0.0517 | 0.0527 | 0.0591 | 0.0526 |
| 10_03 (2, 49) | 0.0654 | 0.0520 | 0.0518 | 0.0476 | 0.0488 | 0.0408 |

On 09_26, where the fixed camera is closest to correct, M2 gains least. On the four other
dates M2 matches or beats the date oracles.

## 4. HA1b: **fails** under the declared rule [verified]

Declared rule:
- y = φ_M2 − φ_O2;
- x = η = H_O2 · b/a, with (a, b) from the camz oracle affine fit;
- OLS with intercept, 674 frames;
- the hypothesis holds iff the cluster-bootstrap 95 % CI of the slope contains 1 and
  Spearman ρ ≥ 0.3.

| Quantity | Value |
|---|---|
| OLS slope | **0.104**, CI [0.095, 0.834] (1 is outside) |
| Spearman ρ | 0.80 (≥ 0.3) |
| Theil–Sen slope [declared descriptive] | 0.85 |
| R² (OLS) | 0.29 |
| Median y / median x | −0.11° / −0.015° |

**Verdict: HA1b fails, because the slope CI excludes 1.** By plan Section 5 this would be
read as "the pitch error is not mainly the shift confound".

**Why the OLS slope is 0.10 [verified on the per-frame file]:**
- One frame, 0086/0000000466, has x = 93.6°. Its camz oracle affine fit is degenerate
  (a = 2.88, b = 2.89, against a ≈ 45 elsewhere).
- M2 also fails on that frame (pitch 6.8°, roll 26°).
- The next most extreme x values are within ±3.1°.
- That single point fixes the OLS slope. Without it the OLS slope is 0.84, and without drive
  0086 it is 0.75 [post hoc]. Bootstrap replicates that leave out drive 0086 therefore give
  slopes near 0.75–0.85, which explains the asymmetric CI.
- The declared rule has no leverage or outlier guard, and that was a weakness of the rule.
- [post hoc, not a verdict] OLS without the 1 % most extreme x gives a slope of 0.76.

**What the declared descriptive rows show:**
- Every variant has the same pattern: Theil–Sen 0.84–0.90 and ρ 0.74–0.82, while the OLS
  slope is pulled toward 0. The variants are monodepth2 oracle, H 1.65, M2-band and M2-McC.
- [inferred] The ranking of frames agrees strongly with the P1 prediction, and the robust
  slope lies near 1 but below it. This does not replace the failed rule.

**A second finding, about the size of the shift:**
- With camera-Z GT, the median oracle b/a is almost 0: the median η is −0.015°. With
  monodepth2 GT it is −0.32°, which is the value E-A0 used.
- The monodepth2 depth is Velodyne x, about 0.27 m larger than camera Z. That offset alone
  produces a negative b/a [inferred].
- The M2 pitch error is accordingly small: median −0.11°, median |error| 0.27°. The P1
  prediction from E-A0 was −0.32°.
- [hypothesis] The E-A0 "typical |b|" input to the kill criterion (D-A10) was inflated by the
  same offset. This does not change D-A10, which has been applied.

## 5. Pitch and roll against O2 [descriptive]

| Method | frames | pitch median error | median abs | roll median error | median abs |
|---|---|---|---|---|---|
| M2 | 674 | −0.11° | 0.27° | −0.38° | 0.59° |
| M2-band | 653 | −0.19° | 0.30° | −0.40° | 0.60° |
| M2-McC | 675 | −0.09° | 0.29° | −0.39° | 0.57° |

- Per-date pitch bias of M2: 09_26 −0.09°, 09_28 −0.07°, 09_29 **−0.54°**, 09_30 −0.17°,
  10_03 −0.18°.
- The roll bias is largest on 09_26 (−0.49°).
- The roll bias has the same sign as on dev drive 0005, where M2 roll median is 0.27° and O2
  is 0.94°. Its cause is not identified [hypothesis: lateral asymmetry of the DA V2 output or
  of the road mask].

## 6. Reading [inferred unless marked]

- **Single-frame depth-plane already captures most of the extrinsic error.** M2 removes 84 %
  of the M0 → O1-date gap on road pixels. The M2 − M0 CI excludes 0.
- **M2 scale does not depend on pitch.** `a = H|c|` and |c| ≈ a_true/H_true whatever the
  pitch (P3). The gain therefore comes mainly from no longer using the fixed-pitch anchor
  geometry.
- **Oracle extrinsics barely help M2.** With the O2 height the AbsRel goes from 0.0574 to
  0.0550; with the O2 normal and height in P5 it is 0.0554. The remaining M2 error is
  therefore not extrinsic. It is in the DA V2 road output itself, for example non-planarity or
  the shift. Note the large gap to O2 in M0 (0.0503) and to O3 (0.0312).
- **M2 and M2-McC are equivalent on these data.** The scores are 0.0574 vs 0.0576, with nearly
  identical pitch, roll and per-date numbers. Fitting in inverse-depth space brings no measured
  advantage over the McCraith-style depth-space fit. For the contribution claims
  (`docs/blueprint_a_related_work.md` Section 4) this means M2 alone is not a contribution.
- **HA1b failed as declared.** The robust descriptive statistics point the other way, but
  under the pre-registered reading the P1 confound is not established as the main cause of the
  M2 pitch error. With camz GT the typical shift is small, so the M2 pitch error is small too.

## 7. Official record

Clean re-run at commit 0138478 (both manifests `dirty: false`, experiment config SHA256
`156e618c…6cfa`); log `outputs/t5_clean_0138478.log`.

| Stage | Clean run (official) |
|---|---|
| Method (GT guard: no blocked open attempt) | `outputs/20261208-192723_clean_plane_estimates_e_a1` |
| Evaluation (R1–R3 passed) | `outputs/20261208-194859_clean_e_a1_eval` |

Byte-identical to the preliminary runs: `per_frame.csv` and `input_sha256.json` of the method
stage; `per_frame_metrics.csv`, `per_frame_geometry.csv`, `summary.json` and `checks.json` of the
evaluation. The evaluation's `input_sha256.json` differs only in the path of the method run it
consumed.
