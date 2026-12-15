# P1c: frozen UniDepthV2 feature probes (DDAD dev -> KITTI dev, exploratory)

Status: **verified result, exploratory** (2026-12-16). Plan `docs/p1/p1bc_plan.md` Section 3, D-A27. Development
data only. Exploratory because the probe was designed after P1a, its training labels come from ground truth, and
KITTI dev was already used in R2 and P1a (plan 3.5). A positive result here only justifies a new pre-registration
on an unseen dataset; it is not a finding.

Runs (all completed on clean commit 2e3074f):
- DDAD dev features `outputs/20261216-000927_p1c_features_ddad_dev`: 75 scenes, 6,350 frames x 2 variants;
  median 0.183 s per frame-variant;
- KITTI dev features `outputs/20261216-005306_p1c_features_kitti_dev`: 7 drives, 3,193 frames x 2 variants;
  median 0.149 s;
- analysis `outputs/20261216-011009_p1c_analysis` (CPU, about 9.5 min including 2 x 200 permutations).

T0: the depth from the feature pass is byte-identical to the stored depth on every frame and variant
(DDAD 12,700 / 12,700 against the E3 float16 npz, KITTI 6,386 / 6,386 against the E1 float32 npy). GT guard: no
blocked open attempt in either feature run.

Features: decoder `depth_features` (`proj_latents_16`), C = 512, mean and std over valid cells (1,024 values).
DDAD grid 44 x 70, no padding, 3,080 valid cells. KITTI grid 35 x 88, 27 valid rows, 2,376 valid cells (all five
KITTI image sizes). Cropping removes the padded cells, but padding still reaches the valid cells through attention;
this cannot be removed and applies to every KITTI number below.

## 1. Pre-registered verdict (plan 3.3, 3.4): **exploratory positive (UniDepthV2 +K only)**

Primary score total = (exp(y_scale) − 1) + exp(y_struct), KITTI dev q80 label, 3,193 frames:

| Variant | positives | AUROC [drive bootstrap 95 % CI] | b1_flip_median | margin | within-scene | criteria 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| RGB | 639 | 0.364 [0.190, 0.657] | 0.581 | −0.217 | 0.423 | no / no / no |
| +K | 639 | **0.743** [0.659, 0.913] | 0.545 | **+0.198** | **0.733** | yes / yes / yes |

Controls:
- B2 probe (same pipeline on the three B2 image statistics), primary score: RGB 0.226 (within 0.375), +K 0.390
  (within 0.627). Neither passes, so the +K pass is not "explained by image statistics".
- Scene-block label permutation null (200, stratified by scene length, lambda reselected each time), pooled AUROC of
  the primary score: RGB null median 0.379, q95 0.643, observed 0.364 (fraction of null ≥ observed 0.56);
  +K null median 0.494, q95 0.729, observed 0.743 (fraction ≥ observed **0.03**, i.e. 6 of 200).

By the declared rule (one variant meets all three criteria and its B2 probe does not), P1c is **exploratory
positive**. The RGB row is negative and ranks failures in the wrong direction (AUROC below 0.5).

## 2. All heads on KITTI dev (AUROC / within-scene AUROC)

| Variant | Features | scale | struct | direct | total |
|---|---|---|---|---|---|
| RGB | features | 0.348 / 0.390 | 0.466 / 0.603 | 0.471 / 0.476 | 0.364 / 0.423 |
| RGB | B2 | 0.227 / 0.376 | 0.233 / 0.387 | 0.226 / 0.374 | 0.226 / 0.375 |
| +K | features | 0.594 / 0.390 | 0.622 / 0.759 | 0.685 / 0.729 | 0.743 / 0.733 |
| +K | B2 | 0.613 / 0.377 | 0.389 / 0.627 | 0.393 / 0.627 | 0.390 / 0.627 |

Drive-bootstrap CIs for every row are in `scores.csv`. Only the +K total meets all three criteria.

## 3. Regression transfer (lambda chosen on DDAD only)

| Variant | Head | lambda | DDAD CV R2 (derived) | KITTI R2 vs DDAD mean predictor | KITTI Spearman with target |
|---|---|---|---|---|---|
| RGB | scale | 1e4 | 0.880 | −5.01 | −0.220 |
| RGB | struct | 1e4 | 0.470 | −6.74 | +0.119 |
| RGB | direct | 1e4 | 0.798 | −0.12 | +0.030 |
| +K | scale | 1e5 | 0.022 | −0.17 | +0.201 |
| +K | struct | 1e4 | 0.441 | −1.32 | +0.052 |
| +K | direct | 1e4 | 0.356 | −0.39 | +0.254 |

"DDAD CV R2" = 1 − (minimum pooled CV MSE in `heads.csv`) / (variance of the DDAD target); derived after the run
from recorded files. The B2 probes reach DDAD CV R2 between −0.03 and +0.03 for every head.

Every feature head has a **negative** KITTI R2: on KITTI the DDAD mean predicts the target values better than any
probe. The features predict the DDAD targets well in-domain (RGB scale 0.88), but the values do not transfer to
KITTI; only a frame ranking survives, and only for +K. For +K the scale head is close to the intercept on DDAD
(lambda at the top of the grid, CV R2 0.02), but on KITTI it still contributes to the total about as much as the
struct head (derived from `kitti_predictions.csv`): the standard deviation of expm1(feat_scale) over the 3,193
frames is 0.0058, about 70 % of that of exp(feat_struct) (0.0081). Its per-drive mean is highest on 0042 (0.0207;
the other six drives 0.0093–0.0151), the drive with 399 of the 639 positives (62 %), where feat_struct has its
lowest mean (−3.255). This between-drive offset compensates the low struct prediction on 0042 and lifts the pooled
AUROC from 0.622 (struct alone) and 0.594 (scale alone) to 0.743 (total). The +K total is therefore not driven
mainly by the struct head; part of its pooled AUROC is a drive-level offset of the scale head.

## 4. Per-drive breakdown (derived from `kitti_predictions.csv`, descriptive)

AUROC of each score within a drive (q80 positives in brackets):

| Drive | +K total | +K struct | +K b1 | RGB total | RGB struct | RGB b1 |
|---|---|---|---|---|---|---|
| 09_26 0005 | – (0) | – | – | 0.005 (6) | 0.381 | 0.975 |
| 09_26 0011 | 0.909 (16) | 0.806 | 0.509 | 0.900 (2) | 0.684 | 0.961 |
| 09_26 0095 | – (0) | – | – | 0.066 (2) | 0.780 | 0.517 |
| 09_28 0001 | – (0) | – | – | – (0) | – | – |
| 09_29 0026 | – (0) | – | – | 0.918 (3) | 0.933 | 0.809 |
| 09_30 0020 | 0.848 (224) | 0.823 | 0.545 | 0.644 (200) | 0.776 | 0.524 |
| 10_03 0042 | 0.657 (399) | 0.718 | 0.502 | 0.296 (426) | 0.504 | 0.457 |

For +K, 623 of 639 positives are in 0020 and 0042, so the pooled and within-scene AUROCs are essentially those two
drives. The +K total median per drive lies between 0.056 and 0.059 in all seven drives.

## 5. Post-hoc check: within-scene AUROC against the same permutation null (not pre-registered)

Not part of the plan; computed after the verdict with a scratch script that reuses the analysis code and the same
200 permutations (seed 20261208), for +K only. It is not a recorded run (no manifest); the pooled column reproduces
the recorded null exactly (0.03), which checks the script.

| +K score | observed | null median | null q95 | fraction of null ≥ observed |
|---|---|---|---|---|
| total, pooled | 0.743 | 0.494 | 0.729 | 0.030 |
| total, within-scene | 0.733 | 0.626 | 0.787 | **0.165** |
| struct, pooled | 0.622 | 0.508 | 0.739 | 0.190 |
| struct, within-scene | 0.759 | 0.625 | 0.782 | 0.120 |

Probes trained on scene-shuffled DDAD labels already reach a median within-scene AUROC of 0.63 on KITTI +K, i.e.
above the 0.60 threshold of criterion 3, so the observed within-scene ranking (0.733) is not distinguishable from
this null.

Why the null sits high (user's analysis, 2026-12-16; checked by me on the recorded files with a scratch script, no
manifest): the permutation is stratified by scene length, so every permuted label keeps the difference between
the 23 fifty-frame and the 52 hundred-frame DDAD scenes, and that difference is systematic. Means, 50-frame vs
100-frame scenes: B2 Laplacian variance 129.3 vs 100.6 (+28 %); +K structure error log `abs_rel_oracle_s` −2.682
vs −2.900; RGB scale error |log s*| 0.132 vs 0.076 (RGB structure −2.640 vs −2.889). A ridge probe trained only on
the binary label "scene has 50 frames" (same CV and lambda grid) reaches on KITTI +K a within-scene AUROC of
**0.758** (pooled 0.564), and on KITTI RGB 0.732 (pooled 0.508). The high within-scene null (0.626) and the low
pooled RGB null (0.379) therefore come mainly from this between-stratum confound kept by the stratified
permutation, not from a generic property of ridge fits. Two consequences:
- the stratified permutation is not a no-information null for these labels; it keeps the length-stratum signal;
- a DDAD feature direction that separates 50- from 100-frame scenes (which differ in texture, i.e. appearance)
  already orders KITTI +K frames inside 0020 and 0042 by failure as well as the trained probe does. The within-scene
  ranking of the +K probe may therefore reflect this appearance-correlated direction rather than learned failure
  information (not tested further).

The pooled AUROC of the +K total is above the recorded null (0.03), but the margin is small (0.743 vs q95 0.729),
and part of it is the between-drive offset of the scale head on 0042 (Section 3). Whether that offset reflects the
different intrinsics of the 09_30 and 10_03 drives (+K features depend on K) is a hypothesis, not tested.

## 6. Reading

- The pre-registered verdict is **exploratory positive** for UniDepthV2 +K and negative for RGB.
- The diagnostics weaken it: (a) the within-scene criterion is met by the stratified null and by a probe trained
  only on DDAD scene length (an appearance-correlated label); (b) no head transfers its values (all KITTI R2 < 0);
  (c) the RGB probe ranks in the wrong direction; (d) the positives sit in two drives, and part of the pooled
  AUROC is a drive-level offset of the scale head on 0042; (e) one model only.
- Under plan Section 4, a positive only justifies re-pre-registering on an unseen dataset (D-A26.1 R3', nuScenes
  first, download and disk approved separately), and does not change the failed P1a gate. Whether the evidence
  above is strong enough to open R3' is the user's decision.
- No further variants, feature layers, heads, poolings or criteria were tried (plan Section 4).
