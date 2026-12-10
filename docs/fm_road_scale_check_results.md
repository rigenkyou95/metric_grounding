# Metric-FM road-scale check (D-A16b): results on the development drives

Status: **official record**. Code committed as 60891a0; every run was re-run on clean commit
60891a0 (manifests: dirty = false). The clean runs are byte-identical to the preliminary runs
(including all 12,772 FM depth files) except the inference timing column `seconds`
(`outputs/t9_clean_60891a0_compare.txt`). Development drives
only (7 drives, 3,193 frames); no Eigen-test drive was read. Labels: [verified] = checked in a
run listed here; [declared] = fixed in the config before the run; [inferred] = reading of the
numbers, not tested.

Config: `configs/experiments/fm_road_scale_check.yaml` v1, status fixed (approved by the user on
2026-12-10 before any run; SHA256 `9d7d4472…14dc`, recorded in every method run). The only edit
after approval was a YAML structure fix (model list moved under `models.list`) before the first
run, with no value changed.

## 1. Code and runs

- `src/metric_grounding/geometry/fm_road_scale.py`: F1 (LMedS road plane on the FM's own
  back-projected metric depth, M2-McC rules, s = 1.65 / c) and the causal series F1 (hold) / F2
  (expanding median of log s). Tests: `tests/test_fm_road_scale.py` (3: exact recovery of s,
  pitch and roll with 10 % outliers; determinism; causality of F1 / F2).
- `scripts/run_fm_road_scale.py` (method stage, GT guard in every worker) and
  `scripts/run_fm_road_scale_eval.py` (evaluation side; checks every FM depth file against the
  SHA256 recorded by the method run).

| Stage | Official run (clean 60891a0) | Preliminary run |
|---|---|---|
| FM inference, UniDepthV2 RGB-only | `outputs/20261210-171550_clean_fm_unidepth_v2_vitl_none_dev` | `20261210-105259_fm_unidepth_v2_vitl_none_dev` |
| FM inference, UniDepthV2 + K | `outputs/20261210-172357_clean_fm_unidepth_v2_vitl_kitti_dev` | `20261210-110059_…` |
| FM inference, Depth Pro + f | `outputs/20261210-173203_clean_fm_depth_pro_kitti_dev` | `20261210-110859_…` |
| FM inference, MoGe-2 + fov | `outputs/20261210-175748_clean_fm_moge2_vitl_kitti_dev` | `20261210-113409_…` |
| F1 / F2, UniDepthV2 RGB-only | `outputs/20261210-180647_clean_fm_road_scale_unidepth_v2_vitl_none_dev` | `20261210-114305_…` |
| F1 / F2, UniDepthV2 + K | `outputs/20261210-190835_clean_fm_road_scale_unidepth_v2_vitl_kitti_dev` | `20261210-124627_…` |
| F1 / F2, Depth Pro | `outputs/20261210-200923_clean_fm_road_scale_depth_pro_kitti_dev` | `20261210-134633_…` |
| F1 / F2, MoGe-2 | `outputs/20261210-210958_clean_fm_road_scale_moge2_vitl_kitti_dev` | `20261210-144609_…` |
| evaluation, all four | `outputs/20261210-220758_clean_fm_road_scale_eval_dev` | `20261210-160733_…` (primary only: `20261210-124536_…`) |

GT guard: no blocked access and no evaluation import in any inference or method run. F1 found a
valid plane on 3,192 of 3,193 frames for every model.

## 2. Results [verified]

All-pixel AbsRel, `standard_eigen` (monodepth2 GT, Garg crop, 1 < gt < 80, clip [1, 80]),
identical pixels per frame; g = relative gain over raw; CI = cluster bootstrap over the 7 drives
of mean(raw − Fk) (descriptive with 7 drives).

| Model | raw | F1 | F2 | oracle_frame | oracle_drive | g_F1 | g_F2 | dates improved (better of F1/F2) |
|---|---|---|---|---|---|---|---|---|
| **UniDepthV2 RGB-only (primary)** | **0.0946** | 0.0940 | 0.0957 | 0.0842 | 0.0910 | +0.6 % (CI −0.011…+0.007) | −1.2 % | 1 / 5 |
| UniDepthV2 + K | 0.1297 | 0.0988 | 0.0979 | 0.0881 | 0.0928 | +23.8 % | +24.5 % (CI +0.001…+0.040) | 4 / 5 |
| Depth Pro + f | 0.1636 | 0.1134 | 0.1421 | 0.0865 | 0.1316 | +30.7 % (CI +0.032…+0.060) | +13.1 % | 5 / 5 |
| MoGe-2 + fov | 0.1596 | 0.2465 | 0.2614 | 0.0866 | 0.0968 | −54.5 % | −63.8 % | 1 / 5 |

Decision rule as written [declared]: primary g_max = +0.6 % (0 < g < 5 %) → **WEAK**. Non-primary
rows with g ≥ 5 %: UniDepthV2 + K, Depth Pro.

Scale diagnostics (log s, robust std = 1.4826·MAD):

| Model | median s_F1 / s_oracle | corr(log s_F1, log s_oracle) | robust std of log(s_F1/s_oracle) | robust std of log s_oracle | median \|pitch\| / \|roll\| of the F1 plane |
|---|---|---|---|---|---|
| UniDepthV2 RGB-only | 0.996 / 0.990 | 0.45 | 0.031 | 0.033 | 0.64° / 0.49° |
| UniDepthV2 + K | 1.113 / 1.104 | 0.09 | 0.032 | 0.032 | 0.62° / 0.61° |
| Depth Pro + f | 1.074 / 1.123 | 0.91 | 0.049 | 0.094 | 1.13° / 0.91° |
| MoGe-2 + fov | 0.914 / 1.152 | 0.35 | 0.181 | 0.048 | 3.17° / 0.53° |

Per date (AbsRel raw → better of F1/F2): UniDepthV2 RGB-only 09_29 0.093 → 0.125 (worse),
10_03 0.112 → 0.102 (better); UniDepthV2 + K and Depth Pro improve on 09_26, 09_28, 09_30, 10_03.
Full tables in `summary.json` of the evaluation run.

## 3. Reading [inferred]

- The road-plane scale removes a **bias**: where the raw scale is clearly off (UniDepthV2 with
  K: median oracle scale 1.10; Depth Pro: 1.12 and a strongly frame-varying error), F1/F2 recover
  most of it. For Depth Pro, the road scale tracks the frame-to-frame scale error closely
  (correlation 0.91).
- It does **not** add information to a model that is already well scaled: for UniDepthV2
  RGB-only the road-scale error (0.031 in log) is as large as the spread of the oracle scale it
  should track (0.033). The road plane fitted in the FM's own depth carries about 3 % scale noise,
  which sets a floor.
- No corrected row beats the best raw model on these drives (UniDepthV2 RGB-only 0.0946; best
  corrected 0.0979). A method claim "road geometry improves the state of the art of zero-shot
  metric depth on KITTI" is not supported by this check.
- MoGe-2: the F1 plane is tilted by a median 3.2° in pitch, so its road surface is not a plane
  of the expected orientation in MoGe-2's depth with the fov input. One untested candidate cause
  is that MoGe-2 receives only fov_x (principal point at the image centre) while F1 back-projects
  with the true K. Not investigated (descriptive row).
