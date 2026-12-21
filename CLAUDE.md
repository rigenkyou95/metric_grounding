# CLAUDE.md — metric_grounding

## 1. Project purpose

`metric_grounding` is a PhD research project (Li Yanqiao, Tokushima University, B1 Lab).

Working title: **Geometry-Grounded Metric Scale for Monocular Driving Video.**

Core question of the PhD (anchor since 2026-12-11, `docs/research_statement.md`, D-A19):

> When does a monocular-camera AI system have enough confidence to support real use in the
> physical world? (sub-questions: reliability, operational boundaries, standards)

Current working hypothesis (not a result): **geometry as a verifier, not a corrector**. Without
ground truth at test time, can independent geometric and consistency signals tell whether a
monocular metric-depth estimate can be trusted, with statistically valid guarantees?

Earlier formulation (Phase 0 to Blueprint A, kept for context): can explicit road geometry
provide metric-scale information that monocular depth models lack, and how should the two be
combined?

Long-term goal: a top-venue (CVPR/ICCV/ECCV-level) paper. Therefore **correctness and
traceability of every number matter more than speed or code volume.**

Completed: Phase 0 (reproduction), E1 (headroom and alignment-model study on KITTI),
Blueprint A (closed and frozen, D-A17), E2-0 (DIMED protocol reproduction), V0 (verifier gate,
NO_GO) and G4 (literature check). Current stage: **E3-DDAD**, failure predictability of metric
foundation models on DDAD (see Section 7 and `docs/e3/e3_ddad_plan.md`). Only what Section 7
lists as existing is implemented. Do not assume later work items exist.

## 2. Communication and working rules

- Communicate with the user in **Chinese**. Code, comments, docstrings, commit messages,
  config keys and file names are in **English**.
- Work in small, verifiable steps. Inspect before changing. Propose a plan and wait for
  approval before: large refactors, deleting files, downloading large datasets (>5 GB),
  installing/upgrading CUDA/PyTorch, creating or modifying Python environments, or anything
  touching the legacy project.
- **Never fabricate** results, metrics, file contents, or claims that something was run.
  If a run was not executed, say so. If a number cannot be reproduced, report the gap.
- When the paper description, legacy code, and new code disagree, **stop and report the
  conflict** with file/line references. Do not silently pick one.
- Distinguish clearly in reports: verified result / preliminary result / hypothesis / plan.
- Prefer simple, readable implementations over clever ones. Add a unit test for every
  geometric or metric function (projection, depth conversion, crop, metrics).
- Changes to this file are proposed as a diff and applied only after user approval.
- **Research anchor:** `docs/research_statement.md` states the core question of the PhD (when a
  monocular-camera AI system is trustworthy enough for real use) and its three sub-questions
  (reliability, operational boundaries, standards). Every stage-level decision (new blueprint,
  pivot, paper target, choice of E3 candidate problems) is checked against it, and the check is
  recorded in `docs/decisions.md`: whether the decision serves the core question, and which
  sub-question it serves (D-A19).
- A direction that only reduces error and does not answer "when can the output be trusted" is
  labelled **off the main line (偏离主线)** in that record, with the reason why it is still worth
  doing.

## 3. Relationship to the legacy project

- Legacy project: `highway_perception_v2` (published as an IET Intelligent Transport Systems
  paper, ITS-2026-07-0488, accepted). Path on this machine (verified 2026-11-24):
  `E:\detected sys\highway_perception_v2`. KITTI raw data: `E:\detected sys\dataset\KITTI\raw`.
- The legacy repo is a **read-only reference**. Never modify, move, or commit to it unless the
  user explicitly asks in that session.
- Code may be ported into this repo, but every ported function must be re-tested here.
- Legacy results (CSVs) may be used **only as reproduction targets**, never mixed into new
  result tables.
- The revised IET manuscript (PDF in `docs/`) describes the legacy method and protocol. The
  paper is accepted; this project does not revise it. For **reproduction**, the post-review
  legacy code (Section 3.1) is authoritative wherever it is more specific than the paper text.
- Full audit: `docs/legacy_audit.md`.

### 3.1 Legacy code versions

- **The local files on this machine are authoritative.** The legacy git history is stale
  (last commit `19532f6`, 2026-06-15) and is not maintained; do not rely on git for the legacy
  project, except as a marker of the pre-review state.
- That last commit is the **pre-review** version: both pipelines use `H / tan(theta)` with a
  `y < c_y + 4` filter, and the video pipeline aligns the raw (disparity-like) DA V2 output
  without inversion. Never use it as a reference.
- The current local files contain the **post-review** changes (inverse depth, Camera-Z, added
  KITTI scripts). All revision-stage experiments recorded their source hashes (Section 3.3);
  this is the version that produced the revised paper's numbers. Identify legacy code by
  file path + SHA256, not by git commit.

### 3.2 Legacy protocol details not stated in the paper text (verified 2026-11-24)

These must be reproduced exactly, and described accurately when the legacy method is used as a
baseline in new work:
- Crop is the **Garg crop** (`eval_kitti_geometry_anchor.py` L107–114); the paper calls it
  "standard Eigen crop".
- gt and predictions are clipped to [1, 80] m before metrics (L144–145).
- The KITTI candidate evaluation uses plain central-band sampling (L188–245), **without** the
  Gaussian lane weighting and hood-prior suppression described in paper Sections 3.2/3.5.
  The legacy KITTI geometry candidate is therefore a simplified variant of the full method.

### 3.3 Reproduction targets

- Per-frame reference (primary): `outputs/kitti/revision_2026/reproducibility_verified/`
  (`{0005,0009}/candidate_per_frame.csv`, `paired_per_frame.csv`, `masks/*.npz`).
  Its parameters were declared as a new reproduction protocol; it matches the historical
  results in frame sets and, after rounding, in all Table 3 values.
- Summary reference (secondary): `outputs/kitti/revision_2026/{0005,0009}_m1_vs_metric_paired/`
  (origin of the published Table 3; per-frame `s_geo` is not bitwise reproducible, max
  abs diff 0.21, because historical masks were not stored).
- The legacy working tree used for all revision experiments has
  `eval_kitti_geometry_anchor.py` SHA256 `083ff751…0a70` and
  `test_full_system_video_scale_stable.py` SHA256 `1fa46fe5…c8aa` (CRLF working-tree files).

### 3.4 Weights (verified SHA256)

- DA V2 relative: `models/ckpts/depth_anything_v2/depth_anything_v2_vits.pth`
  = **Depth Anything V2 Small (vits)**; legacy code calls it "Tiny". SHA256
  `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378` (matches the official
  Hugging Face file). Whether the cached KITTI npy were produced with it is not yet verified.
- TwinLiteNet++ road: `models/ckpts/twinlitenetpp_geodepth/twinlitenetpp_da_best.pth`,
  SHA256 `2f4474557a48c20a149875dc1fefe15ee1355da97c91ed4357b3bf143ce4eb71`.
- TwinLiteNet++ lane: `models/ckpts/twinlitenetpp_geodepth/twinlitenetpp_lanegeo_best.pth`,
  SHA256 `333e2e7939ea1aae5f6b0f42f12a20a6eccbcbc37ea87caee557319960aa0429`.
- **Warning:** `checkpoints/twinlitenetpp_geodepth/` contains files with the same names but
  different hashes. Do not use them.
- DA V2 Metric baseline: cached predictions only; generation script and command are missing.

### 3.5 Do not port

- `auto_select_rel_mode` and `--rel-mode auto` (they choose depth vs inverse using LiDAR).
- Legacy CLI defaults of `eval_kitti_geometry_anchor.py` (e.g. `--scale-min-anchor-z 10`);
  take every parameter from the frozen protocol config instead.

## 4. Environment

- **Windows 11** (build 26200; Python reports it as "Windows-10"). The user works in **cmd**
  (not PowerShell): give cmd-compatible commands.
  GPU **single NVIDIA RTX 4070 (12 GB)**, driver 621.01 (verified 2026-11-24). System memory
  16 GB: a CPU evaluation running in parallel with GPU work (e.g. optical flow) has caused CUDA
  OOM; do not run them in parallel.
- Disk: all research data, caches and new environments go on **E:**; D: is only for paper
  writing material (the existing `D:\venvs\*` stay where they are). No external disk before
  April 2027 (D-A18.6); deleting any cache needs the user's separate approval.
- Legacy venv (frozen reference, **do not modify**): `D:\venvs\dl` — Python 3.10.11,
  torch 2.2.2+cu121, CUDA 12.1, cuDNN 8801, numpy 1.26.4. It has both opencv-python 4.7.0.72
  and opencv-python-headless 4.11.0.86 installed; cv2 4.11.0 is the one imported.
- Project environments (created; freezes in `docs/envs/`; do not modify without approval):
  - `mg-repro` (`D:\venvs\mg-repro`): matches the legacy venv (Python 3.10.11, torch 2.2.2+cu121,
    torchvision 0.17.2) with **exactly one** OpenCV package, version pinned. The pinned
    version is decided empirically by comparing segmentation masks with the stored masks.
    OpenCV pinned to opencv-python-headless 4.11.0.86 (2026-12-04: re-run masks bitwise
    identical to the reference for all 601 frames).
    Locked since the Blueprint A freeze (`env/mg-repro.lock`); not modified.
  - `mg-fm` (`D:\venvs\mg-fm`): metric foundation models (torch 2.5.1+cu124); kept separate
    from `mg-repro`.
  - `mg-dimed` (`E:\venvs\mg-dimed`): DIMED (arXiv 2611.20518) pipeline for E2-0 / E3D-0
    (Python 3.10.11, torch 2.9.1+cu128; `docs/envs/mg-dimed.freeze.txt`,
    `docs/envs/build_mg-dimed.sh`).
- Design all experiments for one 12 GB GPU: batch size 1 inference is fine; avoid full
  dataset training unless approved.
- Use `pathlib` everywhere; no hard-coded absolute paths in code — paths go in config files.

## 5. Geometry and depth conventions (must stay consistent)

- Camera frame: +Z forward along the optical axis. Image y increases downward.
- Pitch φ: **positive = camera rotated downward**.
- Ray angle: `alpha_i = atan((y_i - c_y) / f_y)`, viewing angle below horizon `theta_i = phi + alpha_i`.
- Road-plane anchor depth along camera Z (Camera-Z projection):
  `Z_geo_i = H * cos(alpha_i) / sin(phi + alpha_i)`.
  Discard points with `theta_i <= 0.5°`, non-finite depths, and depths outside the sanity
  range (0.5, 200] m, before applying the anchor range.
  (At pitch = 0 this equals the older `H / tan(theta)`; at non-zero pitch they differ.)
- Anchor range default: 8–40 m (inclusive).
- Depth Anything V2 **relative** output is disparity-like (affine-invariant inverse depth).
  Legacy alignment uses `D_rel = 1 / clip(D_raw, 1e-6)` and a single multiplicative scale:
  `r_i = Z_geo_i / (D_rel_i + eps)` with eps = 1e-8 in the KITTI pipeline (the legacy video
  pipeline uses 1e-6), IQR filter with k = 1.5 (numpy linear percentiles; if IQR < 1e-12 keep
  all), `s_cand = median(retained r_i)`.
  The minimum number of ratios is checked **both before and after** the IQR filter.
  Whether a single scale is a correct model is itself hypothesis H2 — do not "fix" it silently.
- KITTI candidate support sampling (legacy): rows from the bottom up to 0.45·H, step 8 px;
  central band = 0.50 × drivable-row width around the lane median (or row centre if < 2 lane
  pixels); step 12 px; minimum row width 20 px. No hood or lane weighting.
- All depths in metres.

## 6. Evaluation protocol (KITTI) and anti-leakage rules

- Sequences for reproduction: `2011_09_26_drive_0005_sync`, `2011_09_26_drive_0009_sync`.
  Extension for E1/H1: KITTI Eigen test split (697 frames).
- Reference depth: LiDAR points projected with official KITTI calibration. Two projections
  are implemented and named explicitly:
  - `legacy_v1` (Phase 0 only): rounded pixel coordinates without the −1 offset, depth = Z in
    the rectified cam0 frame, nearest point wins per pixel.
  - `monodepth2` (E1 primary): the standard Eigen-benchmark ground-truth generation.
  Their difference is measured on 0005/0009 before E1 uses either.
- Crop: **Garg crop** (rows 0.40810811–0.99189189·H, cols 0.03594771–0.96405229·W), which the
  IET paper calls "Eigen crop". The true Eigen crop is implemented as a config option.
  Reports must state "Eigen split, Garg crop".
- Valid reference depth: strictly 1 < gt < 80 m; finite positive predictions; a frame needs
  at least 50 valid pixels.
- Before metrics, both gt and predictions are clipped to [1, 80] m, identically for every
  method including oracles. Per frame, also record the fraction of predicted pixels clipped
  at the lower and at the upper bound.
- Metrics per frame, then arithmetic mean over frames:
  AbsRel = mean(|pred - gt| / gt); RMSE = sqrt(mean((pred - gt)^2));
  δ1 = fraction with max(pred/gt, gt/pred) < 1.25.
- Paired comparisons use **identical frames and identical valid pixels** for all methods.
- KITTI geometry config for reproduction: H = 1.65 m, pitch = 0°, 8–40 m, min 8 valid ratios.
- **LiDAR (Velodyne) and OXTS (GPS/IMU) are never used inside any estimation method.** They
  are used only for evaluation and for explicitly labelled oracle analyses (e.g. per-frame
  oracle scale, LiDAR road plane), which must be named `oracle_*` in code and outputs.
  Evaluation-side uses of OXTS (travelled distance, validation of `T/H`) live only in
  evaluation entry points. The single exception is the explicitly named `odo_*` variant
  (method M6): it may read vehicle speed from OXTS, only when enabled by `--odo`, and is always
  reported as a separate, labelled row, never as the RGB-only method.
- Supervised training (alpha'-0 and later, D-A31.4, D-A34): labels for training a learned head
  may be derived from LiDAR or dense synthetic depth of the **training rigs** only, by a separate
  label entry point on the evaluation side. Labels of a held-out (target) rig are used only for
  its k calibration scenes and for evaluation, never for training, early stopping or
  hyper-parameter choice. At test time the method reads no LiDAR, OXTS or GT: every method-side
  inference entry point (feature caching, head inference) runs under the GT guard; the training
  entry point reads labels and is listed separately in the run's manifest.
- Candidate generation and evaluation are separate entry points, and the candidate stage must
  not be able to open ground-truth files.
- When fitting alignment models from anchors (H2), fit on anchors only and evaluate on held-out
  pixels. Never select thresholds or hyper-parameters on test results and then report them as
  test performance.
- No future-frame information in any causal/streaming method: the output at frame t depends on
  frames <= t only, guarded by a test that changing frames > t leaves it bitwise unchanged.
- Must be verified before E1 results are produced:
  - whether 0005/0009 (used for development) belong to the Eigen test split;
  - for every foundation model, whether its training data include KITTI; report it.

### 6.1 Stage A additions: sequence protocol and development/test separation

- Protocol: `kitti_seq_v1` (`configs/protocols/kitti_seq_v1.yaml`, frozen once created);
  it inherits the crop, depth range, clipping and paired-pixel rules above.
- Splits (decision D-A1):
  - **Test:** the 28 Eigen-test drives, all frames, including **0009**.
  - **Development:** 0005 plus Eigen-train drives (at least one per recording date, two for
    09_26). 0009 was a development sequence in Phase 0/E1; in stage A it is test data and is
    not used for tuning.
- Every tuned constant (noise levels, gates, frame gap, smoothing constants, thresholds) is
  chosen on development drives only. Test drives are run once per frozen configuration.
- Every development run is listed in `docs/blueprint_a_dev_log.md`, so the number of
  configurations tried is visible.
- Before any test-drive run of the main filter (M5), the method config
  (`configs/methods/selfcal_v1.yaml`) is frozen and its SHA256 is written into a
  pre-registration document, committed after user approval. A later change creates a new
  version (`selfcal_v2.yaml`, ...), and all versions run on test drives are reported.
- Hypothesis thresholds (HA1–HA6) and kill / re-plan criteria are those of
  `docs/blueprint_a_plan.md` Section 5; the user may edit them only until the first result of
  the experiment concerned exists.
- Frames without a Velodyne scan are not evaluated, but causal methods still run through them.
- Statistics: cluster bootstrap over drives (10,000 resamples, fixed seed) is the primary
  uncertainty estimate; paired differences on identical pixels; a per-date breakdown is always
  reported, and with only 5 dates, date-level claims are descriptive.
- Every method entry point runs under the GT guard, which must refuse Velodyne, OXTS and GT
  files (the `--odo` exception above opens OXTS speed only).

### 6.2 E3-DDAD additions (D-A21, D-A22)

- Data: DDAD front camera (`CAMERA_01`) only, Range-downloaded to `E:/research/datasets/ddad`
  (`configs/paths.yaml`, key `e3_ddad`).
- Splits: **test** = the 50 official val scenes (000150–000199); **development** = 75 train
  scenes, a seeded random sample stratified by length (`configs/datasets/ddad_e3_scenes.yaml`).
  DDAD has no per-scene location label; location breakdowns are descriptive and labelled as
  inferred.
- Evaluation: 1 < gt < 80 m with clip [1, 80] is primary, ≤ 200 m is a sensitivity row. Primary
  failure label: AbsRel above the per-variant 80th percentile of raw AbsRel on the development
  scenes; τ = 0.10, 0.15 and δ1 < 0.5 are descriptive.
- Claims C1–C4 and the kill rule are fixed in `configs/experiments/e3_ddad_v1.yaml` (frozen,
  constants in `e3_ddad_v1_constants.json`) and pre-registered in
  `docs/e3/e3_ddad_preregistration.md`. A change makes `e3_ddad_v2`, and every version run on
  test scenes is reported.
- Every `--role test` entry point calls `utils/prereg.py`, which refuses to start unless the
  pre-registration is committed, the config hash matches and the **working tree is clean**.
  While a test pipeline is running, do not modify tracked files (including this file): later
  stages would refuse to start.
- Method-side DDAD entry points run under the GT guard with the lists of
  `data/ddad_guard.py` (LiDAR, scene JSON / poses, `ddad.json`, official `gt_val`, evaluation
  runs). Development runs and choices are logged in `docs/e3/e3_ddad_dev_log.md`.

## 7. Stages

### Completed
- **Phase 0** (reproduction): L1, L2, L3 and `legacy_v1` GT passed bitwise;
  `docs/phase0_acceptance.md`. Targets kept for regression tests:
  0005: 146 valid frames, AbsRel 13.63 %, RMSE 6.00 m, δ1 86.51 %;
  0009: 443 valid frames, AbsRel 12.28 %, RMSE 6.28 m, δ1 88.66 %.
- **E1** (H1, H1b, H2, H3 and oracle extrinsics): `docs/e1_4_results.md`,
  `docs/e1_crop_ablation.md`, `docs/e1_5_6_results.md`; official records are clean re-runs
  (latest commit f9ea919). Key facts carried into stage A are listed in
  `docs/blueprint_a_plan.md` Section 1 (F1–F4).
- **Blueprint A** (T0–T9 and the metric-FM road-scale check D-A16b): closed and frozen, see
  "Blueprint A freeze" below. Results `docs/blueprint_a_t*_results.md`,
  `docs/fm_road_scale_check_results.md`; overview `docs/summary_20261210.md`.
- **E2-0** (reproduce arXiv 2611.20518 Table F.2 on KITTI): passed; `docs/e2_0_results.md`,
  official record 75dd2d9. Finding: our E1 UniDepthV2 wrapper leaves `resolution_level` unset.
- **V0** (geometry-as-verifier gate on KITTI development drives, D-A20): **NO_GO** (S1 AUROC
  0.629, CI contains 0.5); `docs/v0_verifier_gate_results.md`, commits cdf1695 / 29bd510.
- **G4** (uncertainty, failure prediction, runtime monitoring, conformal prediction for
  monocular depth): `docs/g4_related_work.md` (9245e49, f14d4ae). Novelty claims follow its
  Section 7.

### Current stage: E3-DDAD (failure predictability)
- Plan `docs/e3/e3_ddad_plan.md` (D-A21 and addendum), frozen config and pre-registration
  (D-A22), rules in Section 6.2.
- Done: data acquisition (0cf30c9); E3D-0 DIMED reproduction on the MoGe DDAD subset (76c2364);
  E3D-1 LiDAR GT matches the official `gt_val` (979a249); development inference, signals and
  analysis (996b1fa); freeze and pre-registration (ed1b8ef).
- Test run (single, at ed1b8ef, finished 2026-12-14): C1 **HOLDS**, C2 **CONTRADICTED**,
  C3 **FAILS**, C4 **FAILS**; kill not triggered. `docs/e3/e3_ddad_results.md` (c4af0c8), analysis
  `outputs/20261214-231017_e3_ddad_test_analysis`.
- Variants: UniDepthV2-L ± K, Depth Pro ± f, MoGe-2-L ± fov, DA-V2 Metric VKITTI Small.
- Next stages (E2-1 to E2-3, further E3 datasets KITTI / nuScenes / AV2, CVPR 2028 decision in
  mid-February) are defined in `docs/glossary.md` and `docs/replanning_blueprint_a.md`; they are
  plans, not decisions.

### Blueprint A (closed; rules kept for its frozen files)
- Plan: `docs/blueprint_a_plan.md` v2 (accepted 2026-12-08); decisions D-A1–D-A18 in
  `docs/decisions.md`. Work items T0–T9 each ran in their own thread.
- Several threads share one working tree: each thread changes only the files of its own work
  item.
- Gates:
  - the HOLD state machine port (T4) must reproduce the legacy seven-video record (tolerance
    fixed before the run) before the main evaluation (T10) (D-A3);
  - pre-registration and frozen config before any M5 test-drive run (Section 6.1);
  - the kill / re-plan criteria of plan Section 5 are applied as written.
- Scope: KITTI only until T10; a second dataset is decided after E-A4 (D-A8).
- Optical flow: SEA-RAFT with a checkpoint not fine-tuned on KITTI (D-A2); the KITTI-fine-tuned
  checkpoint is reported once as a secondary row. Weights hash in `docs/weights.md` and its
  training data recorded, as for the foundation models.
- Storage (D-A7): DA V2 raw output in float32; flow as sparse correspondences; all in
  `outputs/` on E:; every GPU stage checks free disk space before it starts.

### Blueprint A freeze (D-A17c, 2026-12-10)
- Blueprint A is closed; final state tagged `blueprint-a-final`. Re-plan:
  `docs/replanning_blueprint_a.md`; terms: `docs/glossary.md`.
- Blueprint A files are frozen in place (not moved, not edited): `selfcal/`, `flow/`,
  `analysis/`, the stage-A modules of `geometry/` and `data/`, and the stage-A entry points.
  New code may import them read-only; a needed change goes into a new file with its own test.
- The `mg-repro` environment is locked (`env/mg-repro.lock`) and is not modified.

### Historical E1 definitions (kept for reference)

#### Phase 0 — rebuild and reproduce
Reproduce IET paper Table 3 geometry-candidate results:
- 0005: 146 valid frames, AbsRel 13.63 %, RMSE 6.00 m, δ1 86.51 %
- 0009: 443 valid frames, AbsRel 12.28 %, RMSE 6.28 m, δ1 88.66 %
Acceptance, in levels:
- L1 (cached masks, cached DA V2 npy, cached GT npy): per-frame `s_geo`, validity and
  `mask_sha256` identical to the primary reference for all 601 frames; per-frame metrics within 1e-9.
- L2 (re-run segmentation): identical valid-frame sets; AbsRel within ±0.1 percentage points.
- L3 (re-run DA V2 inference): report max abs difference from the cached npy; full-chain
  AbsRel within ±0.1 percentage points.
- Regenerated `legacy_v1` GT must be bitwise identical to the cached GT npy.
If not reproduced, debug before E1. The temporal state machine is not part of Phase 0.

#### E1 hypotheses (pre-declared thresholds)
- **H1 headroom**: For metric FMs (UniDepthV2, MoGe-2, Depth Pro, DA-V2 Metric), compare raw vs
  per-frame oracle scale vs sequence-level oracle scale. If per-frame oracle reduces AbsRel of
  the best model by < ~15 % relative, scale correction has little headroom.
- **H1b time variation**: If the sequence-level oracle captures most of the per-frame oracle
  gain, the error is mostly a constant bias (one-off calibration suffices).
- **H2 disparity shift**: On road pixels, compare scale-only `d = a/Z` vs affine `d = a/Z + b`
  (fit on anchors, evaluate held-out); check correlation of `r_i` with depth.
- **H3 geometry error structure**: per-anchor `|Z_geo - Z_lidar| / Z_lidar` vs depth, image row,
  lateral position, distance to mask boundary.

#### Temporal state machine (now work item T4)
- Port only before any temporal claim, and only after it reproduces
  the legacy seven-video results (`outputs/fusion/revision_2026/cross_scene_reproducibility_verified/`,
  video script SHA256 `1fa46fe5…c8aa`, parameters at L3458–3466).

## 8. Reproducibility requirements

Every experiment run writes to `outputs/<YYYYMMDD-HHMMSS>_<name>/` containing:
- `manifest.json`: git commit hash + dirty flag, full command line, resolved config, SHA256 of
  every model checkpoint, dataset/frame list hash, Python/PyTorch/CUDA/driver versions, OpenCV
  version, GPU name, random seed, start/end time.
- `config.yaml` snapshot, per-frame CSV, per-anchor CSV where applicable, and a log file.
A result without a manifest is not a result. Never overwrite a previous run directory.

Provenance chain: a run that consumes another run records in its manifest the input run
directory, the SHA256 of that run's `manifest.json`, and a SHA256 list of the consumed files
(`input_sha256.json`). Evaluation entry points refuse inputs whose hashes do not match.

Official results are re-run on a clean commit; runs on a dirty tree are preliminary.
Nothing is committed without the user's explicit "提交" (exception: commits that only update
result-path records in docs need no separate confirmation). `git push` is run by the user in
cmd; Claude does not push. Remote: private GitHub repository `rigenkyou95/metric_grounding`.

## 9. Repository layout (existing; "A" = Blueprint A, frozen; "E3" = E2-0 / V0 / E3 additions)

```
metric_grounding/
  CLAUDE.md
  README.md
  configs/
    protocols/        # frozen protocols, e.g. iet_kitti_v1.yaml
    methods/          # A: frozen method configs, e.g. selfcal_v1.yaml
    experiments/      # per-experiment configs; E3: e3_ddad_v1.yaml (frozen) + constants
    datasets/         # E3: ddad_e3_scenes.yaml (scene split)
  docs/               # IET revised manuscript PDF, legacy_audit.md, weights.md, decisions.md,
                      # research_statement.md, glossary.md; e3/ (plan, dev log, pre-registration);
                      # envs/ (environment freezes)
  env/                # mg-repro.lock
  src/metric_grounding/
    data/             # KITTI loaders, LiDAR projection (monodepth2); A: sequences, oxts (eval only);
                      # E3: ddad*, ddad_guard
    models/           # wrappers: segmentation (TwinLiteNet++), DA V2, metric FMs
    geometry/         # anchors, support sampling, alignment; A: plane, homography, triangulation
    flow/             # A: SEA-RAFT wrapper, sparse correspondences
    selfcal/          # A: state, measurements, iterated EKF, baselines, causal runner
    analysis/         # A: observability (Jacobian rank, Fisher information)
    legacy_v1/        # bit-compatible legacy code (candidate depth, LiDAR projection; A: HOLD)
    eval/             # metrics, crops (garg, eigen), protocols, oracles; A: oracle plane, temporal;
                      # E3: ddad_gt, dimed_compare, verifier_stats, crc
    verify/           # E3: test-time verifier signals (S1 road inconsistency, ...)
    utils/            # manifest, logging, io, hashing, GT guard; E3: prereg (test-run gate)
  scripts/            # entry points: run_candidates.py, run_eval.py, compare_legacy.py
  tests/              # pytest unit tests
  third_party/        # Depth-Anything-V2 (e5a2732), UniDepth, MoGe, ml-depth-pro; A: SEA-RAFT
  outputs/            # git-ignored
  data/               # git-ignored; symlinks or config paths to datasets
  weights/            # git-ignored; record hashes in docs/weights.md
```

Git: commit small, descriptive commits. Never commit datasets, weights or outputs.
Legacy CSV paths live in config files; legacy files are never copied into this repo.
