# V0: geometry as a verifier, gate result on the development drives (D-A20)

Status: **official record.** Code, config and decision D-A20 committed as cdf1695; every run was
re-run on clean commit cdf1695 (manifests: dirty = false). All result files of the clean runs are
byte-identical to the preliminary runs on the dirty tree at 75dd2d9
(`outputs/v0_clean_cdf1695_compare.txt`; exceptions by design: the inference timing column
`seconds`, and the zip timestamps of the `sigma/*.npz` files, whose arrays are identical).
Development drives only (7 drives, 3,193 frames); no Eigen-test drive was read; no M5 output was
read. Labels: [verified] = checked in a run listed here; [declared] = fixed in the config before
any V0 computation; [inferred] = reading of the numbers, not tested.

Config: `configs/experiments/v0_verifier_gate.yaml`, status fixed (option A chosen by the user on
2026-12-11; decision-rule edits accepted and inference approved on 2026-12-12, before any V0
computation). Committed SHA256 `0522257…20c0`; the preliminary runs recorded `2ab6a116…76fe`,
the same content with CRLF line endings (D-A20).

## 1. Question

Without ground truth at test time, does the road-plane consistency signal of D-A16b predict
whether a metric foundation model fails on a frame, and does it add information beyond the
model's own uncertainty output? (`docs/research_statement.md`, sub-question 1: reliability.)

## 2. Data inventory [verified]

- Frame-level raw AbsRel (`f0_AbsRel`, standard_eigen: monodepth2 GT, Garg crop, 1 < gt < 80,
  clip [1, 80]) and the F1 road-plane scale `s_f1` for UniDepthV2 RGB-only, UniDepthV2 + K,
  Depth Pro + f and MoGe-2 + fov: D-A16b evaluation `outputs/20261210-220758_clean_fm_road_scale_eval_dev`
  (4 × 3,193 frames; no frame has fewer than 50 GT pixels).
- F1 has no valid plane on one frame only, `2011_09_26_drive_0005_sync/0000000056`, for all four
  models. It is excluded and listed (Section 4.5).
- UniDepthV2's uncertainty output had not been stored (the E1 wrapper keeps depth only). It was
  re-inferred (Section 3.2).
- Full-size float32 depth is stored for all four models, so S3 could be computed.

## 3. Signals [declared]

None of the signals uses GT, LiDAR, OXTS or the position of GT pixels. They are computed in a
method-side stage under `GroundTruthGuard` (no blocked access, evaluation package not imported,
in every V0 method run) and joined with the targets only in the evaluation entry point.

### 3.1 Definitions

- **S1 road inconsistency:** |log s_F1|, the single-frame F1 scale of D-A16b (LMedS road plane
  in the model's own back-projected depth, s = 1.65 / c).
- **S2 model uncertainty (UniDepthV2 only):** UniDepthV2 returns `confidence = exp(σ)`, where σ
  is trained to regress the metric log-depth error |log Z − log Z*| (arXiv 2502.20110v2,
  Sec. III-E, Eq. 5) [verified, paper and code]. Larger σ is meant to be more expected error.
  Four features: mean and 90th percentile of σ, on the full frame and on the TwinLiteNet++ road
  mask (the mask F1 uses).
- **S3 cross-model disagreement (descriptive):** on a fixed grid (Garg region, stride 8 px,
  offset 4 px; predictions clipped to [1, 80] m), the median of |log(D_a / D_b)| for every pair;
  S3 of model a is the median of its three pair values.

### 3.2 Runs

| Stage | Official run (clean cdf1695) | Preliminary run (dirty, 75dd2d9) |
|---|---|---|
| UniDepthV2 σ, RGB-only, default setting | `outputs/20261212-115649_clean_v0_unidepth_none_default_dev` | `20261212-031822_prelim_…` |
| UniDepthV2 σ, + K, default setting | `outputs/20261212-120559_clean_v0_unidepth_kitti_default_dev` | `20261212-032728_prelim_…` |
| UniDepthV2 depth + σ, RGB-only, resolution_level 9 | `outputs/20261212-121436_clean_v0_unidepth_none_res9_dev` | `20261212-033603_prelim_…` |
| UniDepthV2 depth + σ, + K, resolution_level 9 | `outputs/20261212-122246_clean_v0_unidepth_kitti_res9_dev` | `20261212-034412_prelim_…` |
| F1, RGB-only, level 9 | `outputs/20261212-123112_clean_v0_fm_road_scale_none_res9_dev` | `20261212-035512_prelim_…` |
| F1, + K, level 9 | `outputs/20261212-174849_clean_v0_fm_road_scale_kitti_res9_dev` | `20261212-045317_prelim_…` |
| standard_eigen evaluation, level 9 | `outputs/20261212-184509_clean_v0_res9_eval_dev` | `20261212-055118_prelim_…` |
| signals S1 / S2 / S3 | `outputs/20261212-184623_clean_v0_signals_dev` | `20261212-055223_prelim_…` |
| analysis | `outputs/20261212-184709_clean_v0_analysis_dev` | `20261212-055255_prelim_…` |

The clean chain was interrupted once, during the second level-9 F1 run, when the session that
had started it ended; that run directory (`20261212-132750_clean_v0_fm_road_scale_kitti_res9_dev`)
has no manifest and is not used. The chain was resumed from that stage on the same clean commit
(`outputs/v0_clean_cdf1695_resume.sh`).

- **Same forward pass [verified]:** in the default setting, the re-inferred depth equals the
  D-A16b depth byte for byte on all 3,193 frames of both configurations, so S2 belongs to exactly
  the depth that was evaluated.
- **resolution_level is a no-op on full KITTI frames [verified]:** the level-9 depth is also
  byte-identical to the default depth on all 3,193 frames of both configurations. A 1242 × 375
  frame is padded to the aspect-ratio bound 2.5 (1242 × 496 = 616,032 px), which exceeds
  `pixels_max` = 600,000, so the default bounds [200k, 600k] and the level-9 bounds [560k, 600k]
  resize to the same size. The 35 % scale difference found in E2-0 (`docs/e2_0_results.md` 4.3)
  is specific to the 750 × 375 view (281k px, kept by the default bounds, upsampled at level 9).
  Consequences: the level-9 rows of this report are exact copies of the default rows, the V0
  verdict cannot be setting-dependent, and E1 / D-A16b full-frame UniDepthV2 results are not
  affected by the missing `resolution_level`. E1 runs on cropped or other views are not covered by
  this check.

## 4. Results [verified]

Primary row [declared]: UniDepthV2 RGB-only, τ = 0.10. AUROC: larger signal = predicted failure;
CI = cluster bootstrap over the 7 drives (10,000 resamples, seed 20261208), descriptive.
LODO = leave-one-drive-out logistic regression, AUROC of the pooled out-of-fold probabilities.
Frames: 3,192 per row (the F1-invalid frame excluded).

### 4.1 Decision

| Setting | AUROC(S1) | 95 % CI | ΔAUROC (S2+S1 vs S2) | CI of Δ | Verdict |
|---|---|---|---|---|---|
| default | 0.629 | 0.470 – 0.706 | +0.011 | −0.049 – +0.038 | **NO_GO** |
| resolution_level 9 | 0.629 | 0.470 – 0.706 | +0.011 | −0.049 – +0.038 | NO_GO |

Rule as written (D-A20d): AUROC(S1) < 0.65 and the CI contains 0.5, so NO_GO. The two settings
agree (they are the same data, Section 3.2), so the final verdict is **NO_GO**.

### 4.2 UniDepthV2 RGB-only (primary model), all τ

| τ | positive rate | S1 | S2 full mean | S2 full p90 | S2 road mean | S2 road p90 | S3 | LODO S1 | LODO S2 | LODO S2+S1 | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 0.353 | 0.629 (0.470–0.706) | 0.342 | 0.334 | 0.218 | 0.225 | 0.714 (0.523–0.840) | 0.264 | 0.754 | 0.765 | +0.011 |
| 0.15 | 0.054 | 0.722 (0.466–0.955) | 0.325 | 0.302 | 0.179 | 0.189 | 0.762 (0.542–0.999) | 0.392 | 0.758 | 0.765 | +0.007 |
| q80 = 0.117 | 0.200 | 0.626 (0.455–0.705) | 0.324 | 0.307 | 0.186 | 0.197 | 0.729 (0.503–0.898) | 0.271 | 0.786 | 0.788 | +0.003 |

No row has a positive rate below 5 % (τ = 0.15: 5.4 %, close to the limit). Spearman with
frame AbsRel: S1 +0.27, S2 −0.28 (full mean) to −0.57 (road p90), S3 +0.41.

S1 within each drive (τ = 0.10; AUROC of S1 on that drive's frames): 0005 0.32, 0011 0.48,
0095 0.64, 09_28/0001 0.65, 09_29/0026 0.45, 09_30/0020 0.55, 10_03/0042 0.64. Positive rate per
drive: 0.02 to 0.60 (10_03: 0.60, 1,170 frames). Per date, S1 AUROC 0.45 to 0.65.

### 4.3 Descriptive rows, τ = 0.10 (S1 and S3 AUROC with CI)

| Model | positive rate | S1 | S3 | LODO S2 / S2+S1 |
|---|---|---|---|---|
| UniDepthV2 + K | 0.778 | 0.519 (0.279–0.704) | 0.766 (0.562–0.905) | 0.634 / 0.565 |
| Depth Pro + f | 0.755 | **0.798 (0.693–0.936)** | 0.675 (0.462–0.763) | — |
| MoGe-2 + fov | 0.952 (unstable: < 5 % negatives) | 0.423 (0.239–0.570) | 0.746 (0.654–0.801) | — |

At τ = q80 (positive rate 0.20 by construction): UniDepthV2 + K S1 0.538, S3 0.741; Depth Pro
S1 **0.937 (0.919–0.983)**, S3 0.941; MoGe-2 S1 0.444, S3 0.735. Full tables:
`auroc_table.csv` of the analysis run.

### 4.4 Risk–coverage (mean AbsRel of the accepted frames)

| Model | ordering | coverage 0.5 | coverage 0.8 | AURC |
|---|---|---|---|---|
| UniDepthV2 RGB-only | no rejection | 0.0946 | 0.0946 | 0.0946 |
| | S1 | 0.0874 | 0.0904 | 0.0885 |
| | S2 full mean | 0.1007 | 0.0965 | 0.1026 |
| | S1+S2 (LODO probability, τ = 0.10) | 0.0803 | 0.0882 | 0.0821 |
| | oracle (true AbsRel) | 0.0715 | 0.0827 | 0.0720 |
| Depth Pro + f | no rejection | 0.1636 | 0.1636 | 0.1636 |
| | S1 | 0.1144 | 0.1307 | 0.1200 |
| | oracle | 0.0982 | 0.1261 | 0.1021 |

Figures: `docs/figures/v0_risk_coverage_unidepth_v2_vitl_none.png`,
`docs/figures/v0_risk_coverage_depth_pro_kitti.png` (all six in the analysis run's `figures/`).

![UniDepthV2 RGB-only](figures/v0_risk_coverage_unidepth_v2_vitl_none.png)
![Depth Pro](figures/v0_risk_coverage_depth_pro_kitti.png)

### 4.5 Excluded frame

`2011_09_26_drive_0005_sync/0000000056` (no valid F1 plane): raw AbsRel 0.096 (UniDepthV2
RGB-only, not a failure at τ = 0.10), 0.108 (UniDepthV2 + K), 0.221 (Depth Pro), 0.175 (MoGe-2).
One frame: no failure rate is computed.

## 5. Reading [inferred]

- **On the primary row, the road plane is not a usable frame-level failure detector.** S1 has a
  pooled AUROC of 0.63, but within single drives it is 0.32 to 0.65, and a leave-one-drive-out
  model of S1 alone is worse than chance (0.26): leaving out 10_03, the drive with 60 % failures,
  flips the fitted slope. The pooled signal is mostly a difference between drives, not a
  frame-level warning. This is consistent with D-A16b, where the road scale of this model had
  about 3 % noise, as large as the spread of the oracle scale it should track.
- **Where the model's scale error is large and varies from frame to frame, the same signal works
  well.** For Depth Pro, S1 reaches AUROC 0.80 at τ = 0.10 and 0.94 at q80 (CIs above 0.69), and
  rejecting half of the frames by S1 lowers the mean AbsRel from 0.164 to 0.114. This matches
  D-A16b (correlation 0.91 between road scale and oracle scale for Depth Pro). So "geometry as a
  verifier" is not rejected in general; on these drives it holds for a model with gross,
  frame-varying scale failures and fails for a well-scaled model. Whether that is a property of
  the model or of these 7 drives is not tested.
- **UniDepthV2's uncertainty points the wrong way at frame level.** Its σ is trained to predict
  the metric log error, yet frames with larger mean σ have *lower* AbsRel (AUROC 0.18 to 0.34 in
  the declared direction). A drive-level confound is one candidate cause (the drive with the most
  failures, 10_03, has the lowest median σ on the road); a per-pixel check of σ against the
  actual log error was not part of V0. The logistic regression learns the sign, which is why
  "S2 alone" reaches 0.75 out of fold; a deployed monitor would have to learn that sign on
  labelled data, which is itself a finding about using this output as a confidence.
- **Cross-model disagreement (S3) is the most consistent signal** (AUROC 0.67 to 0.77 at
  τ = 0.10 on all four models, 0.73 to 0.94 at q80). It was declared descriptive and is not part
  of the verdict; it uses only model outputs, so it is a candidate signal for the E3
  predictability layer (D-A19c), together with S1 for models of the Depth Pro type.
- **Limits:** 7 development drives that were also used to tune M5 v1; drive-clustered CIs are
  descriptive; one dataset; G4 (D-A19d) is not done, so none of this is a novelty claim.

## 6. Code and tests

- `src/metric_grounding/models/fm_unidepth_unc.py` (UniDepthV2 depth + σ, optional
  `resolution_level`; the E1 wrapper is unchanged), `src/metric_grounding/verify/signals.py`
  (method side), `src/metric_grounding/eval/verifier_stats.py`.
- `scripts/run_v0_unidepth.py` (byte-identity check against D-A16b), `scripts/run_v0_signals.py`
  (GT guard), `scripts/run_v0_analysis.py`; the level-9 F1 and evaluation use the unchanged D-A16b
  scripts and `configs/experiments/fm_road_scale_check.yaml` (the D-A16b decision they print is not
  used).
- `tests/test_v0_verifier.py` (19 tests: signals, Garg grid equal to the evaluation crop, AUROC
  with ties against a pairwise count, bootstrap reproducibility, LODO out-of-fold property,
  risk-coverage, verdict order, an end-to-end synthetic analysis).
- Drivers (git-ignored): `outputs/v0_prelim.sh` (preliminary with `P=prelim`, clean with
  `P=clean`), `outputs/v0_clean_cdf1695_resume.sh`, comparison `outputs/v0_compare_prelim_clean.py`.
