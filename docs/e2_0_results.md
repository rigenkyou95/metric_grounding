# E2-0: reproduction of arXiv 2611.20518 (DIMED) Table F.2 on KITTI

Status: **official record**. Code committed as 2bf185a; every run was re-run on clean commit
2bf185a (manifests: dirty = false). All 17 per-image result files of the clean run are
byte-identical to the preliminary runs (dirty tree at dbf46fd), and the GT-source summary is
identical. Run paths below are the official runs; preliminary runs are listed in Section 6. Labels: [verified] =
checked in a run listed here; [declared] = fixed in the config before the run; [inferred] =
reading of the numbers, not tested.

Decisions: D-A18.2 (annotated GT download after a size report), D-A18.4 (models). Approval of
downloads, the `mg-dimed` environment (on E:, user's request) and the pass criteria: user,
E2-0 thread, 2026-12-11.

## 1. What was reproduced, and how

- Paper: Jiang et al., "What the Averages Hide: Monocular Metric Depth Models Still Fail in
  Everyday Scenes, Mostly on Scale", arXiv 2611.20518v1. Table F.2: KITTI, 652 images.
- The authors released their code and per-image results ("DIMED"); found 2026-12-11:
  - code `antigravity-tech/DIMED` @ `1aa54d8` (MIT): `eval/scripts/eval_depth.py` and one adapter
    per model; MoGe's data loader and metric code are imported unmodified;
  - per-image results: Hugging Face dataset `hljiang/DIMED` @ `4e0fb8cb`,
    `results/main/<run>/KITTI.jsonl` (one record per image: s* = median(gt / pred), metric δ1 /
    Rel, n_pix, …). Their `results.json` KITTI summaries equal Table F.2 for all six rows used
    here [verified].
- Benchmark: Hugging Face `Ruicheng/monocular-geometry-evaluation` @ `574610d7`, `KITTI.zip`
  (248,798,343 B, SHA256 = Hub LFS oid `598d2c9a…001a`) [verified]. 652 frames, 28 drives (the
  Eigen-test drives). The MoGe loader reprojects each frame to a 750 × 375 view with the
  principal point at the centre.
- Code pins: DIMED 1aa54d8; MoGe 74fbce0 (full clone, includes `moge/test`); UniDepth 8d8cfe4;
  ml-depth-pro 9e65e4d. The last three are the same commits as our `third_party/` copies. The
  three model weights are our E1 files, whose Hugging Face revisions equal the Hub HEAD on
  2026-12-11 (SHA256 `ba73d3de…` UniDepthV2-L, `3eefd4ab…` MoGe-2-L, `3eb35ca6…` Depth Pro).
- Environment `mg-dimed` (`E:\venvs\mg-dimed`): Python 3.10.11, torch 2.9.1+cu128,
  torchvision 0.24.1, numpy 2.2.6, opencv-python-headless 4.11.0.86, utils3d_moge @ 62f09d5,
  pipeline @ 1c51139 (`docs/envs/mg-dimed.freeze.txt`, build script
  `docs/envs/build_mg-dimed.sh`). Deviation from DIMED: Python 3.10 instead of 3.11 (only 3.10
  is installed here) [declared; no numerical effect expected, inferred].
- GPU: RTX 4070 12 GB, driver 621.40.

Pass criteria [declared, `configs/experiments/e2_0_dimed_repro.yaml`], per model evaluation:
|ours − Table F.2| ≤ 0.003 for δ1, Rel, bias, dispersion and abs. error, and the 99th
percentile over the 652 images of |ln s*_ours − ln s*_DIMED| ≤ 0.01. Bias = mean ln(1/s*)
(positive = depth too large).

Config edits after approval: only descriptive rows were added (DA-V2 Metric, fp16 rows, E1-wrapper
rows), each before any run of it; the six pass rows, the reference values and the tolerance are
unchanged.

## 2. Result: Table F.2 is reproduced [verified]

Run `outputs/20261211-181224_clean_e2_0_dimed_repro` (all 17 evaluations), comparison
`outputs/20261211-193628_clean_e2_0_dimed_compare`. Ours (Table F.2):

| Evaluation | δ1 | Rel | bias | disp. | abs. err | max \|diff\| | p99 \|Δln s*\| | max \|Δln s*\| | n_pix equal | |
|---|---|---|---|---|---|---|---|---|---|---|
| MoGe-2 w/o K | 0.636 (0.636) | 0.179 (0.179) | −0.198 (−0.198) | 0.103 (0.103) | 0.199 (0.199) | 0.0005 | 0.0014 | 0.0085 | 652/652 | PASS |
| MoGe-2 with K | 0.936 (0.936) | 0.087 (0.087) | −0.000 (−0.000) | 0.050 (0.050) | 0.036 (0.036) | 0.0005 | 0.0011 | 0.0025 | 652/652 | PASS |
| UniDepthV2 w/o K | 0.954 (0.954) | 0.086 (0.086) | +0.038 (+0.038) | 0.073 (0.073) | 0.064 (0.064) | 0.0004 | 0.0027 | 0.0075 | 652/652 | PASS |
| UniDepthV2 with K | 0.977 (0.977) | 0.060 (0.060) | +0.025 (+0.025) | 0.033 (0.033) | 0.034 (0.034) | 0.0005 | 0.0003 | 0.0022 | 652/652 | PASS |
| Depth Pro w/o K | 0.383 (0.383) | 0.235 (0.235) | −0.265 (−0.265) | 0.154 (0.154) | 0.268 (0.268) | 0.0004 | 0.0001 | 0.0004 | 652/652 | PASS |
| Depth Pro with K | 0.888 (0.888) | 0.108 (0.108) | −0.020 (−0.020) | 0.137 (0.137) | 0.088 (0.088) | 0.0005 | 0.0001 | 0.0004 | 652/652 | PASS |

"max |diff|" is the largest of the five differences to the table (the table is rounded to three
decimals). The number of valid pixels per image is identical to the authors' for every image
of every evaluation, so the loader, the view reprojection and the GT masks are the same
[verified]. The remaining per-image s* differences (median 3e-5 to 2e-4 in ln s*) are of the
size expected from a different torch / CUDA build [inferred].

A smoke run of MoGe-2 with K before the preliminary run (`outputs/20261211-112305_e2_0_dimed_smoke`)
gave the same numbers.

## 3. The MoGe KITTI ground truth is the official annotated depth [verified]

`scripts/check_e2_0_gt_source.py`, run `outputs/20261211-193634_clean_e2_0_gt_source`. Each of
the 652 `depth.png` (MoGe log encoding) was compared with the official KITTI depth-completion
annotated map (`data_depth_annotated.zip`, 14,241,086,697 B, SHA256 `09c94ef5…f5a`, read from the
zip without extraction):

- every frame has an annotated map; 491 are in the depth-completion `train` split, 161 in `val`;
- the valid-pixel masks are identical on all 652 frames;
- depth values agree to within one step of MoGe's 16-bit log encoding (max |ratio − 1| = 5.6e-5;
  1.00 ± 0.005 steps on every frame);
- median GT density 15.6 % of the full 1242 × 375 frame.

This settles the [推测] in `docs/literature/lit_scan_20261210.md` §1.1: the benchmark uses the
Uhrig et al. annotated (accumulated, filtered) depth, not single-scan Velodyne. Side fact: 491
Eigen-test frames have annotated maps in the depth-completion *train* split, so any model trained
on KITTI depth completion has seen GT of these frames [verified for the file split; which models
did so is not checked here].

## 4. Descriptive rows (no reference, no pass criterion)

### 4.1 DA-V2 Metric (E1 model, VKITTI Small)

MoGe's own adapter (`baselines/da_v2_metric.py`) with one change (checkpoint path as an option;
`scripts/e2_0_adapters/da_v2_metric.py`), w/o K only (the model takes no intrinsics):
δ1 0.872, Rel 0.105, bias +0.001, dispersion 0.074, abs. error 0.048, failure rate 2.6 %
[verified]. It is trained on Virtual KITTI, a synthetic replica of KITTI scenes, so its small
bias here is not a zero-shot property [inferred].

### 4.2 fp16 instead of fp32 [verified]

DIMED runs MoGe-2 and Depth Pro in fp32 (no `--fp16` in `run.sh`; adapter default). Rows
`*_fp16` of the official run, compared per image with DIMED's fp32 results of the same model:

| Evaluation | δ1 | bias | disp. | p99 \|Δln s*\| | max \|Δln s*\| |
|---|---|---|---|---|---|
| MoGe-2 w/o K, fp16 | 0.634 | −0.199 | 0.103 | 0.0019 | 0.0035 |
| MoGe-2 with K, fp16 | 0.936 | −0.000 | 0.050 | 0.0015 | 0.0022 |
| Depth Pro w/o K, fp16 | 0.385 | −0.264 | 0.154 | 0.0022 | 0.0032 |
| Depth Pro with K, fp16 | 0.888 | −0.020 | 0.137 | 0.0018 | 0.0030 |

fp16 moves s* by at most 0.35 % per image and the dataset means by ≤ 0.002. This corrects
`lit_scan_20261210.md` §1.3 item 8, which says both protocols use fp16: DIMED uses fp32 [verified,
code]; the effect is negligible either way.

### 4.3 Our E1 inference wrappers on the same views [verified]

`scripts/e2_0_adapters/e1_wrappers.py` runs `src/metric_grounding/models/fm_*.py` unchanged, with
their E1 settings (MoGe-2 and Depth Pro fp16; UniDepthV2 without `resolution_level`; uint8 input),
on the same 652 views through the same loader and metrics. Rows `e1w_*` of the official run,
compared with DIMED's per-image results of the same model:

| Evaluation | δ1 | bias | disp. | bias − table | median \|Δln s*\| | p99 \|Δln s*\| | max \|Δln s*\| |
|---|---|---|---|---|---|---|---|
| MoGe-2 w/o K | 0.634 | −0.199 | 0.103 | −0.001 | 0.0005 | 0.0019 | 0.0035 |
| MoGe-2 with K | 0.936 | −0.000 | 0.050 | −0.000 | 0.0005 | 0.0015 | 0.0022 |
| UniDepthV2 w/o K | 0.915 | +0.010 | 0.102 | **−0.028** | 0.018 | **0.306** | 0.345 |
| UniDepthV2 with K | 0.976 | +0.018 | 0.034 | −0.007 | 0.008 | 0.038 | 0.071 |
| Depth Pro w/o K | 0.385 | −0.264 | 0.154 | +0.001 | 0.0005 | 0.0022 | 0.0032 |
| Depth Pro with K | 0.888 | −0.020 | 0.137 | +0.000 | 0.0004 | 0.0018 | 0.0030 |

- MoGe-2 and Depth Pro: our wrappers give the authors' s* to within the fp16 effect of 4.2. Per
  image, the e1w rows equal the DIMED-adapter fp16 rows exactly for Depth Pro (|Δln s*| = 0) and to
  ≤ 0.0011 for MoGe-2 (uint8 input), so our wrappers are validated on this view [verified].
- MoGe-2 Rel is `inf` in these rows: our wrapper keeps MoGe's `apply_mask=True` (masked pixels
  = inf), while the MoGe / DIMED evaluation uses `apply_mask=False`. 0.007 % of the GT pixels (87
  images) are affected; δ1, s* and the scale statistics are unaffected (median). E1 excluded
  non-finite predictions from its valid pixels, so E1 is not affected beyond those pixels
  [verified for this view].
- **UniDepthV2: our E1 setting differs materially.** Without K the per-image s* differs by up to
  35 % (p99 31 %), and the dataset bias by −0.028; with K by up to 7 % (p99 3.8 %) and −0.007. The
  only differences from the DIMED adapter are `resolution_level` (DIMED 9 = the MoGe-2 evaluation
  setting; our wrapper leaves it unset, so UniDepth uses its default pixel bounds and warns) and
  the uint8 rounding, which is negligible for the other two models. So the difference is the
  resolution setting [inferred; a one-row check with `resolution_level` = 9 in our wrapper would
  confirm it].

## 5. Reading for G1 / b3 [inferred unless stated]

- Our inference pipeline reproduces the authors' numbers for MoGe-2 and Depth Pro on their view,
  and for UniDepthV2 once its resolution setting matches. b3 (E1: with K, UniDepthV2 / Depth Pro /
  MoGe-2 8–14 % too shallow on the full frame) therefore does not come from an inference error in
  MoGe-2 or Depth Pro. For UniDepthV2 with K, the resolution setting moves the 2:1-view bias by
  only 0.007, far less than 8 %. For UniDepthV2 RGB-only results of E1 (H1 headroom, D-A16b
  primary row), the resolution setting is a real protocol choice: on this view it changes the
  dispersion of ln s* from 0.073 to 0.102.
- Remaining differences between E1-4b's 2.0 crop (with K: s = 1.011 / 1.052 / 1.035 for UniDepthV2
  / Depth Pro / MoGe-2, median over frames of per-frame s) and E2-0 (with K: exp(−bias) = 0.975 /
  1.020 / 1.000): GT (single-scan Velodyne x vs annotated camera Z, ≈ 0.02 from E1's diagnostic),
  evaluation region (Garg crop, 1–80 m clip vs the whole view), statistic (median vs mean of
  ln s*), and the view (E1-4b crops the full frame without recentring the principal point). The
  signs and sizes are consistent with the lit-scan explanation (input view first, GT second), but
  this decomposition has not been run.
- Next (E2-1) can now use one validated pipeline: the DIMED loader / metrics for the 2:1 view and
  the annotated GT for full-frame inputs. UniDepthV2's `resolution_level` must be fixed
  explicitly in every E2 / E3 protocol.

## 6. Code, tests and the official record

- `configs/experiments/e2_0_dimed_repro.yaml` (sources, pins, evaluations, Table F.2 values,
  tolerance); `configs/paths.yaml` section `e2_0`.
- `scripts/download_e2_0_data.sh` (pinned downloads with hash checks), `scripts/run_e2_0_dimed.py`
  (checks the external repositories are clean at the pinned commits and the zip hash; runs DIMED's
  `eval_depth.py` per evaluation; manifest with output hashes), `scripts/compare_e2_0_dimed.py`
  (provenance check of the consumed files; pass criteria; per-image CSV),
  `scripts/check_e2_0_gt_source.py`, `scripts/e2_0_adapters/{da_v2_metric,e1_wrappers}.py`.
- `src/metric_grounding/eval/dimed_compare.py`; tests `tests/test_dimed_compare.py` (4 tests:
  summary definitions incl. population std and bias sign, filename pairing, pass / fail).
- Environment files: `docs/envs/mg-dimed.freeze.txt`, `docs/envs/build_mg-dimed.sh` (wandb and
  pillow_heif were added after the first build because UniDepth's utils and `depth_pro/__init__`
  import them; no effect on the DIMED Depth Pro adapter, which bypasses that import).
- Data on E: (not in git): `E:\research\datasets\moge_eval` (zip + extracted `eval/KITTI`),
  `E:\research\datasets\dimed_results`, `E:\research\datasets\kitti_depth_annotated` (zip only,
  14.2 GB). External clones: `E:\research\external\{DIMED,MoGe,UniDepth,ml-depth-pro}`.
- Official record (clean 2bf185a): `outputs/20261211-181224_clean_e2_0_dimed_repro`,
  `outputs/20261211-193628_clean_e2_0_dimed_compare`, `outputs/20261211-193634_clean_e2_0_gt_source`.
- Preliminary runs (dirty tree at dbf46fd; byte-identical per-image results):
  `outputs/20261211-113758_e2_0_dimed_repro_prelim` (6 pass rows + DA-V2 Metric; compare
  `20261211-140638_e2_0_dimed_compare_prelim`), `20261211-140648_e2_0_dimed_fp16_prelim` (compare
  `20261211-142151_…`), `20261211-142945_e2_0_dimed_e1w_prelim` (compare `20261211-144744_…`),
  `20261211-122807_e2_0_gt_source_prelim`. Failed attempts, not results: `20261211-112749_…`
  (wandb missing), `20261211-142156_…` (pillow_heif missing).
- Run time: Depth Pro fp32 took 6,952 s (w/o K) in the preliminary run, when the process held
  11.0 GB dedicated + 1.2 GB shared GPU memory (spilled beyond the 12 GB card) [verified]; in the
  official run it took 1,127 s and 1,155 s. Why the first run spilled is not known.

Not done in E2-0a: the other 8 architectures of Table F.2 (Metric3D-v2, DA3METRIC, MoGe-3,
MetricAnything ×2, FoundationGeo, UniK3D, DepthVLM); weights sizes to be reported first (D-A18.4).
