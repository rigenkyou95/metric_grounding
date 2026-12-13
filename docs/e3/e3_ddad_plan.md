# E3-DDAD plan: frame-level failure atlas and predictability layer on DDAD (draft for approval)

Status: **accepted 2026-12-12 (D-A21, user reply "全部接受": all items of Section 10 as
recommended; decision rules of Section 7 fixed).** Written 2026-12-12; the original draft note
follows.

**Amended 2026-12-12 (D-A21 addendum in `docs/decisions.md`):** download by Range requests
(option C'), development = **75** train scenes chosen by seed and stratified by scene length (no
per-scene location label exists, so location stratification and the per-location breakdown are
dropped; descriptive inferred groups only). Where the text below differs, the addendum wins; the
original text is kept for the record.

Draft note: nothing executed. Written 2026-12-12. No data downloaded, no inference run,
no code written. Every item marked **[decision]** needs the user's answer; the decision rules of
Section 7 are fixed only after the user accepts them, and before any DDAD result exists
(pre-registration style, as D-A20). Downloads (Section 3) and inference (Section 5) each need a
separate approval.

Labels: **[verified]** = checked on 2026-12-12 (source given); **[inferred]** = my estimate or
reading, not tested; **[unchecked]** = must be verified in the first step that touches it.

Inputs read for this plan: `docs/research_statement.md`, `docs/decisions.md` (D-A18–D-A20),
`docs/replanning_blueprint_a.md`, `docs/glossary.md`, `docs/v0_verifier_gate_results.md`
(29bd510), `docs/g4_related_work.md` (9245e49, plus the 2611.13769 full read added on
2026-12-12), `docs/fm_training_data.md`, `docs/literature/lit_scan_20261210.md` 1.1.

---

## 1. Question and place in the research statement

> On a second driving dataset, which test-time observable signals predict frame-level metric
> failure of metric depth foundation models, for which models, and can a frame acceptance rule
> with explicit risk control be built from them?

Check against `docs/research_statement.md` (D-A19a): serves the core question.
Sub-question 1 (**reliability**): which signals predict failure, and does the model's own
confidence do so. Sub-question 2 (**operational boundaries**): the failure atlas (where and for
which model failures occur) and the model-conditional usefulness of geometry (C3).
Sub-question 3 (**standards**): the risk-controlled acceptance rule (C4). The oracle ladder
(Section 6.3) is descriptive atlas content; no correction method is developed here, so nothing in
this plan is "off the main line".

What V0 leaves open, and what DDAD can answer [verified, V0 report]:
- V0 had 7 KITTI development drives; every CI was descriptive. DDAD val has 50 scenes, so
  scene-clustered CIs become informative [inferred].
- S1 (road plane) was NO_GO for UniDepthV2 RGB-only but AUROC 0.80 / 0.94 for Depth Pro. DDAD
  tests whether this model dependence replicates (C3). DIMED reports Depth Pro with K about
  45 % too shallow on DDAD and UniDepthV2 with K about 7.6 % too shallow (lit scan 1.1,
  Table F.5) [verified from the paper, not reproduced by us].
- UniDepthV2 σ ranked frames in the wrong direction (C2); one dataset only.
- S3 (cross-model disagreement) was the most consistent signal (AUROC 0.67–0.77), declared
  descriptive in V0; here it becomes a primary signal (G4 recommendation 1).

## 2. Dataset facts [verified 2026-12-12 unless marked]

Source: `https://github.com/TRI-ML/DDAD` README (commit 0c3f814) and HTTP HEAD requests.

| Item | Value |
|---|---|
| Content | 6 global-shutter cameras, 1936 × 1216, 10 Hz, 360°; Luminar-H2 LiDAR aggregated to one point cloud, range up to 250 m; intrinsics and extrinsics per sensor; vehicle frame origin on the ground below the rear axle |
| Train | 150 scenes, 12,650 samples (SF 1,900, ANN 6,450, DET 400, Japan 3,900) |
| Val | 50 scenes, 3,950 samples (SF 1,050, ANN 1,950, Japan 950); scenes of 50 or 100 frames (5 or 10 s) |
| Test | 3,080 images, intrinsics only; GT withheld (challenge server). Not used. |
| `DDAD.tar` (train + val, one file) | 275,266,242,560 B (256.4 GiB), S3, Last-Modified 2020-10-13; README md5 `c0da97967f76da80f86d6f97d0d98904` |
| `gt_val.zip` (official front-camera val GT depth of the challenge) | 329,910,921 B |
| MoGe benchmark `DDAD.zip` (HF `Ruicheng/monocular-geometry-evaluation` rev 574610d7) | 596,996,821 B, LFS SHA256 `4c02d129…8392`; 1,000 images "uniformly selected from the original validation set", ego vehicle cropped out; MoGe config 1400 × 700 (`configs/eval/benchmarks/ddad.json`) |
| DIMED per-image DDAD results (HF `hljiang/DIMED` rev 4e0fb8cb) | `results/main/<run>/DDAD.jsonl`, e.g. 792,623 B for `unidepth_v2_withK` |
| Licence | CC BY-NC-SA 4.0 (research use; no redistribution of derived data outside these terms) |
| Loader | official: TRI `dgp` library. Plan: our own minimal reader of the scene JSON, calibration JSON, PNG and LiDAR files, so no new environment is needed [inferred; file formats **unchecked**] |

Zero-shot status (papers' LaTeX sources in `E:\research\external\papers`) [verified]:
UniDepthV2 training list (23 datasets, 2502.20110 `sections/4_experiments.tex` L9) has no DDAD
(DDAD is a zero-shot test set there, L11); Depth Pro lists DDAD as "Testing"
(2410.02073 `tab_supp/datasets.tex` L36–38); MoGe-2 uses DDAD as an evaluation benchmark
(2507.02546 `sec/4_experiments.tex` L17, L35) and the training table has no DDAD entry
(grep of `sec/X_supp.tex`; to re-read Table A.1 row by row before reporting); DA-V2 Metric was
fine-tuned on Hypersim / VKITTI2 only. Side finding for the later E3 datasets: UniDepthV2 trained
on **Argoverse2 and Waymo**, and MoGe-2's training table lists Argoverse2 and Waymo (`X_supp.tex`
L59, L71) [verified], so Argoverse 2 is **not** zero-shot for these two models.
`docs/fm_training_data.md` gets a DDAD column when E3D-1 starts.

## 3. Data acquisition and disk (E:, 662 GB free on 2026-12-12) [decision]

Only the front camera (`CAMERA_01`) is used: it is the forward-looking driving view, and the
official val GT and the MoGe subset are front-camera [inferred for the MoGe subset; **unchecked**].

| Step | What | Traffic | Stored on E: | Approval |
|---|---|---|---|---|
| D1 | MoGe `DDAD.zip` + DIMED DDAD jsonl for the 6 reproduction rows | ≈ 0.6 GB | ≈ 0.6 GB (+ unzipped ≈ 0.6 GB) | needed |
| D2 | `gt_val.zip` (projection check) | 0.33 GB | 0.33 GB | needed |
| D3 | `DDAD.tar` streamed through a filter that keeps only, for the selected scenes, `CAMERA_01` images, LiDAR, calibration and scene JSON, and `ddad.json` | **275 GB** | **30–60 GB** [inferred: ≈ 3.5 MB PNG + ≈ 2–4 MB LiDAR per sample × ≈ 7,000 samples; measured on the first scene and reported] | needed |

D3 options:
- **(A, rec.) Stream with a resumable filter.** A Python script reads the tar over HTTP, extracts
  only the kept members and logs the byte offset of each member header; after an interruption it
  restarts with an HTTP Range request at the last logged header (the lab PC is sometimes shut down).
  Peak disk use = kept files only. The full tar never exists on disk, and the md5 of the whole
  file is computed on the stream (MD5 over the bytes as they pass).
- (B) Download the whole tar (275 GB), check the md5, extract the kept members, then delete the
  tar (deletion needs your separate approval, D-A18.6). Peak ≈ 330 GB.
- (C) Range-probe the tar layout first (a few MB) and fetch only the byte ranges of the selected
  scenes. Least traffic, but depends on the member order inside the tar, which is unknown.

Download time is not measured: at 30 MB/s D3 takes ≈ 2.5 h, at 10 MB/s ≈ 7.6 h [inferred].

Scenes kept:
- **Test = all 50 val scenes (3,950 frames).** Comparable with ZeroDepth, UniDepthV2 and DIMED
  (which all report on val).
- **Development = 40 train scenes**, stratified by location (SF 10, ANN 12, DET 8, Japan 10),
  chosen by a fixed seed from `ddad.json` before any image is looked at. ≈ 2,700–3,200 frames
  [inferred]. All tuning, the τ quantiles (Section 6.2) and the C3 predictor (Section 7) use
  development scenes only.

Model outputs (Section 5) are the larger part of the disk budget [decision]:
- **(A, rec.) float16 full-resolution depth** (`npz`, 4.7 MB / frame / variant): 7 variants ×
  ≈ 7,000 frames ≈ **230 GB**. float16 has a relative step of 4.9e-4, so AbsRel changes by at most
  ≈ 5e-4 [inferred], far below τ. This departs from D-A7 (float32 for DA V2 raw output in stage A).
- (B) float32 full resolution: ≈ 460 GB, leaves ≈ 150 GB for nuScenes / Argoverse 2.
- (C) float32 for the primary rows only, float16 for the rest.

Under A the total is ≈ 270–300 GB, leaving ≈ 360 GB of E: for later E3 datasets.

Memory (16 GB RAM) and GPU (RTX 4070, 12 GB): everything is per frame; no step holds more than
one frame of all models (≈ 7 × 19 MB float32 at evaluation time). GPU stages run alone, never in
parallel with multi-worker CPU stages (`long-runs` rule after the 2026-12-09 OOM). Depth Pro is
run in fp16 if fp32 spills GPU memory (E2-0: fp16 effect ≤ 0.35 % per image) [decision, default:
the same precision as in E1 / D-A16b, with fp16 only after a reported spill].

## 4. Gates before any DDAD signal is computed

- **E3D-0 (inference reproduction on DDAD).** With the E2-0 pipeline (`E:\venvs\mg-dimed`, MoGe
  loader, DIMED adapters) reproduce DIMED Table F.5 on the MoGe DDAD subset for the six rows
  MoGe-2 / UniDepthV2 / Depth Pro × with / without K. Pass = the E2-0 criteria (per-image
  agreement and table values within the E2-0 tolerance, `configs/experiments/e2_0_dimed_repro.yaml`).
  Then the same check for our own E1 wrappers on the same 1,000 images (as E2-0 did for KITTI),
  including UniDepthV2 `resolution_level` (1400 × 700 = 980k px exceeds `pixels_max`, so the
  E2-0 35 % effect should not occur [inferred]). Fail → stop and report.
- **E3D-1 (GT projection).** Our LiDAR-to-`CAMERA_01` projection (depth = camera Z) on the val
  scenes against the official `gt_val.zip`. Pass = identical valid-pixel sets on ≥ 99.9 % of the
  pixels of every frame and max |Δdepth| ≤ 1 cm [proposed tolerance, decision]. Fail → stop.
- **E3D-1b (method-side inputs).** TwinLiteNet++ road masks on `CAMERA_01` (resized input; no
  retraining) inspected on 20 development frames; camera height H and pitch from the calibrated
  extrinsics (the vehicle-frame origin is on the ground, so H = camera z) [inferred; the pose
  convention is **unchecked**]. Calibration is available at test time in a deployed car, so it is
  allowed method-side; LiDAR and ego poses are not.

## 5. Models and inference (E3D-2) [decision for the list; D-A18.4 asks for E1 models + DIMED models]

First pass, ViT-L-level public weights as in E1 / V0, full `CAMERA_01` frame as input:

| Variant | Role |
|---|---|
| UniDepthV2-L + K | primary |
| UniDepthV2-L RGB-only | primary for C2 (V0 primary row) |
| Depth Pro + f | primary |
| MoGe-2-L + fov | primary |
| DA-V2 Metric (VKITTI Small, E1 weights) | primary (no camera input) |
| Depth Pro w/o f, MoGe-2-L w/o fov | descriptive |

The other DIMED architectures (Metric3D-v2, DA3METRIC, UniK3D, MoGe-3, …) are a second pass after
a weight-size and environment report. Metric3D-v2 is excluded on DDAD anyway: it trained on DDAD
(2502.20110 Table 1b caption) [verified].

Per frame and variant, method side, under `GroundTruthGuard`: depth (Section 3 format), predicted
intrinsics where the model gives them, UniDepthV2 σ (quarter resolution float16, as V0), and one
extra forward pass on the horizontally flipped image (only its frame statistics are stored, B1).

GPU time [inferred from D-A16b on KITTI: UniDepthV2 ≈ 0.15 s, Depth Pro ≈ 0.5 s, MoGe-2 ≈ 0.5 s
per frame; DDAD frames are larger but models resize internally]: ≈ 7,000 frames × 7 variants ×
2 passes ≈ **6–10 h**, run in stages of one variant, development scenes first.

## 6. Signals, labels and metrics [declared once approved]

### 6.1 Signals (none uses LiDAR, ego pose or GT pixel positions)

| ID | Signal | Status |
|---|---|---|
| S1 | road-plane consistency \|log s_F1\|, F1 of D-A16b unchanged (LMedS plane in the model's back-projected road depth, s = H / c), H from calibration | primary |
| S3 | cross-model disagreement: on a fixed grid (stride 8 px, offset 4 px, predictions clipped to the evaluation range) median \|log(D_a / D_b)\| per pair; S3 of a = median over the other primary architectures (one variant each, with camera input: UniDepthV2 + K, Depth Pro + f, MoGe-2 + fov, DA-V2) | **primary** (upgraded from V0) |
| S2 | UniDepthV2 native σ: mean and p90, full frame and road mask (as V0) | primary for C2 |
| S6 | intrinsics consistency \|log(f_pred / f_cal)\| for variants that predict intrinsics (UniDepthV2 RGB-only, Depth Pro w/o f, MoGe-2 w/o fov) | secondary |
| S5 | temporal consistency, causal: \|log s_F1(t) − median of log s_F1 over frames t−5…t−1\| | descriptive |
| B1 | pixel-uncertainty baseline aggregated to frame: flip consistency, median and p90 of \|log D − log flip(D_flip)\| (training-free TTA disagreement, the type of Landgraf 2025 / GrUMoDepth) | baseline |
| B2 | trivial image baseline: mean luminance, Laplacian variance, fraction of saturated pixels | baseline |
| B0 | S2 aggregation = the "pixel uncertainty aggregated to frame" baseline for UniDepthV2 | baseline |

Combinations: logistic regression with leave-one-scene-out (and leave-one-location-out) folds, as
V0's LODO, for S1+S3, S2+S1, S2+S3, all.

### 6.2 Failure labels

Evaluation protocol `ddad_e3_v1` (frozen with the config): `CAMERA_01` full frame, our GT
(after E3D-1), no crop beyond invalid GT, frame needs ≥ 50 valid pixels, paired pixels across
variants, metrics as CLAUDE.md 6.
- Range [decision]: **(A, rec.) primary 1 < gt < 80 m, both clipped to [1, 80]** (same τ meaning
  as KITTI V0, cross-dataset comparable); 1 < gt ≤ 200 m as declared sensitivity (the DDAD
  standard). (B) 200 m primary.
- Label [decision]: **(A, rec.) primary = AbsRel > τ_q80, τ_q80 = per-variant 80th percentile of
  raw AbsRel on the development scenes** (stable positive rate ≈ 20 % for every model, which V0
  lacked: MoGe-2 had 95 % positives at τ = 0.10, and Depth Pro on DDAD would fail almost
  everywhere at 0.10 given its −0.375 bias). Descriptive: τ = 0.10, 0.15, and DIMED's δ1 < 0.5.
  (B) fixed τ = 0.10 primary, as V0.
- A row is "unstable" if < 5 % of its test frames are positives or negatives (V0 rule).

### 6.3 Atlas (descriptive, needs GT, evaluation side only)

Per variant: raw AbsRel / δ1 / log-scale bias; oracle ladder raw → per-frame scale → per-frame
affine → per-depth-band scale (bands 1–10, 10–20, 20–40, 40–80 m) → per-region scale (road / not
road, image thirds) → residual; strata: location, depth band, scene, speed bin from ego poses
(evaluation side only), and panoptic classes where DDAD val provides labels [**unchecked** which
frames have them].

### 6.4 Statistics

AUROC (larger = predicted failure, direction declared per signal), risk–coverage curves and AURC,
accepted-frame mean AbsRel at coverage 0.5 / 0.8. CIs: cluster bootstrap over the 50 test scenes,
10,000 resamples, seed 20261208. Per-location breakdown always reported; 3 val locations, so
location-level statements are descriptive. Paired ΔAUROC on identical frames.

## 7. Decision rules for C1–C4 (proposed; fixed only after your acceptance) [decision]

Primary label (6.2 A), test = 50 val scenes, run once per frozen config. "Primary rows" = the
five primary variants of Section 5. Thresholds follow the V0 scale (0.65 / 0.60) where possible.

- **C1. Frame-level failure prediction benchmark.** HOLDS if at least one GT-free signal or
  pre-declared combination reaches, on ≥ 3 of the 5 primary rows, AUROC ≥ 0.70 with CI lower bound
  > 0.60, **and** beats the best of B1 / B2 on that row by paired ΔAUROC ≥ 0.05 with a CI that
  excludes 0. WEAK if AUROC ≥ 0.70 on ≥ 3 rows but the baseline margin fails. FAILS otherwise.
  (FAILS still yields a published negative benchmark; it removes C1 as a headline claim.)
- **C2. Native confidence does not rank frame-level failures.** For UniDepthV2 + K and RGB-only,
  S2 full-frame mean in the declared direction: REPLICATED if AUROC ≤ 0.55 with CI upper bound
  < 0.60 on both rows; CONTRADICTED if AUROC ≥ 0.60 with CI lower bound > 0.50 on either row;
  otherwise INCONCLUSIVE. Plus a declared development-side check: per-pixel Spearman of σ with
  \|log D − log gt\| within frames (is σ fine per pixel but blind to the frame scale?).
- **C3. Geometry is a model-conditional verifier.** Pre-declared predictor, computed on
  development scenes only: r = std over frames of log s*_frame (oracle scale spread) divided by the
  robust std (1.4826 × MAD) of log s_F1 − log s*_frame (road-scale noise). Prediction: S1 is a
  usable detector (test AUROC ≥ 0.70) for rows with r ≥ 1, and not (AUROC < 0.65) for rows with
  r < 1. HOLDS if the prediction is right on every stable primary row and on ≥ 1 row of each
  side; PARTIAL if right on all but one row; FAILS otherwise. The KITTI V0 rows are reported next
  to it (r computed on KITTI development drives), not counted.
- **C4. Risk-controlled frame acceptance.** Rule: accept frame if the primary combined score
  < t. Loss per scene j: L_j(t) = (accepted ∧ failed frames of j) / (frames of j); t̂ by conformal
  risk control with scenes as exchangeable units, α = 0.05, calibrated on the 40 development
  scenes. HOLDS if on test the realised loss ≤ α (one-sided scene-bootstrap 95 % upper bound
  ≤ α + 0.02) **and** the accepted fraction is ≥ 0.10 higher than with the best baseline score at
  the same α. Cross-dataset (calibrate on KITTI V0 development drives, apply to DDAD test) is
  **measured and reported, never claimed** as a guarantee (G4 5, warning of 2608.29705). Selective
  risk (failure rate among accepted frames) by Learn-then-Test is descriptive.

Kill / re-plan: if E3D-0 or E3D-1 fails, stop before inference. If C1 FAILS and C3 FAILS, the
"geometry / consistency as verifier" line is re-planned before nuScenes / Argoverse 2 are
downloaded (a new decision recorded in `docs/decisions.md`, checked against the research
statement).

## 8. Anti-leakage and records

- Method-side entry points run under `GroundTruthGuard`, extended to refuse DDAD LiDAR
  (`point_cloud/`), ego poses, `gt_val.zip` and the MoGe benchmark GT; evaluation entry points are
  separate (CLAUDE.md 6).
- Every tuned constant comes from the development scenes; the test scenes are run once per
  frozen `configs/experiments/e3_ddad_v1.yaml`, whose SHA256 goes into a pre-registration document
  committed after your approval (as `docs/blueprint_a_m5_preregistration.md`). Development runs are
  listed in a dev log.
- Manifests and provenance as CLAUDE.md 8; official results on a clean commit.
- New code in new files (Blueprint A freeze, D-A17c): `data/ddad.py`, `scripts/fetch_ddad.py`,
  `scripts/run_e3_ddad_*.py`, tests for the projection, the tar filter's resume logic, S5, S6, B1,
  B2 and CRC.

## 9. Order of work and time (after approval)

1. D1 + E3D-0 (≈ 0.6 GB, ≈ 2–3 h GPU) and D2.
2. D3 (≈ 3–8 h unattended download), E3D-1, E3D-1b; development-scene selection committed first.
3. E3D-2 inference on development scenes; development analysis; dev log.
4. Freeze config, pre-registration (your approval), one test run, report.
Rough total: 1.5–2.5 weeks of calendar time [inferred], inside the mid-February E3 decision.

## 10. Decisions requested

1. Data path D3: A (stream + resumable filter, rec.) / B / C; and approval of D1 + D2 (≈ 0.9 GB).
2. Output storage: A (float16 full resolution, ≈ 230 GB, rec.) / B / C.
3. Model list of Section 5 (first pass) and DIMED's other models as a second pass.
4. Evaluation range: A (80 m primary, rec.) / B.
5. Failure label: A (development q80 primary, rec.) / B.
6. Decision rules C1–C4 of Section 7 as written, or edited.
7. E3D-1 tolerance (≥ 99.9 % identical valid pixels, ≤ 1 cm).
