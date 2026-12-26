# Decision log

Decisions taken by the user. Each entry: date, decision, context. Newest last.

## 2026-12-04: E1 plan decisions D1–D5 (`docs/e1_plan.md`, Section 2)

The user accepted all five recommendations, with the download moved to the end.

- **D1 data download:** download the 27 missing Eigen-test drives, but **last**: all work
  that can be done with the local drives 0005/0009 comes first. The download (>5 GB) still
  needs a size check against the archive list and an explicit go before it starts.
- **D2 `mg-fm` environment:** native Windows first; a model whose dependencies fail there
  is run in WSL2, and the manifest records which.
- **D3 models:** UniDepthV2-L, MoGe-2 (ViT-L), Depth Pro, DA-V2 Metric (outdoor; variant
  identified by re-inference against the cached predictions). Primary: with KITTI
  intrinsics where the model accepts them; secondary: RGB-only.
- **D4 `standard_eigen` evaluation:** `monodepth2` GT, Garg crop, mask from GT only.
  Primary range `1 < gt < 80` with clipping to [1, 80] (CLAUDE.md 6); the monodepth2
  setting (`1e-3 < gt < 80`, clip [1e-3, 80]) reported once as a secondary row. Invalid
  predictions (non-finite or <= 0) inside the GT mask are counted as failures; paired
  comparisons use the intersection of valid pixels over all compared methods.
- **D5 oracles:** `oracle_s_frame = median(gt / pred)` per frame over evaluation pixels;
  `oracle_s_seq` = median of the pooled ratios of all frames of a drive; optionally a global
  oracle. The least-squares-in-log scale is recorded as a sensitivity check only.

## 2026-12-08: Blueprint A decisions D-A1–D-A8 (`docs/blueprint_a_plan.md` v2, Section 9)

The user replied "开始" to plan v2; all eight recommendations are taken as accepted. The user
also asked that every work item (T0–T11, plan Section 8) runs in its own thread.

- **D-A1 splits:** test = the 28 Eigen-test drives (all frames); development = 0005 plus
  Eigen-train drives, at least one per recording date and two for 09_26. Sizes are checked
  first; the download needs the user's explicit yes. Every tuned constant comes from
  development drives only.
- **D-A2 SEA-RAFT weights:** a checkpoint not fine-tuned on KITTI (Tartan-C-T family); the
  KITTI-fine-tuned checkpoint is reported once as a secondary row.
- **D-A3 HOLD baseline:** the port and reproduction (T4) is mandatory before the main
  evaluation (T10).
- **D-A4 thresholds:** HA1–HA6 and the kill / re-plan criteria as in plan Section 5; the user
  may still edit them until the first result of the experiment concerned exists.
- **D-A5 statistics:** cluster bootstrap over drives (10,000 resamples, fixed seed) is the
  primary uncertainty estimate.
- **D-A6 estimator:** iterated EKF is primary; a fixed-lag sliding-window MAP over past frames
  is an ablation only.
- **D-A7 storage:** DA V2 raw output in float32; flow stored as sparse correspondences; all in
  the repository's `outputs/` on E:, with a free-space check before every GPU stage.
- **D-A8 scope:** KITTI only until T10; a second dataset is decided after E-A4.

## 2026-12-08: D-A9 McCraith-style baseline in E-A1 (T1 related-work memo)

The user replied "加入" to the proposal in `docs/blueprint_a_related_work.md` Section 5.1.

- **D-A9:** E-A1 gains a reference row **M2-McC**, a single-frame road-plane calibration in the
  style of McCraith, Neumann & Vedaldi (arXiv 2009.07714): road pixels back-projected with
  `D_rel = 1/raw`, LMedS plane fit in depth space, scale `s = H / c`, scale-only. It is a
  descriptive row with no hypothesis threshold. Its LMedS constants (sample count, seed) are
  fixed before the first E-A1 result and are not tuned. Reason: M2 is close to this prior
  work, so the difference (inverse-depth fit of an affine-invariant output) must be measured.
  Plan table rows (Section 3, Section 5 E-A1) updated accordingly.

## 2026-12-08: D-A10 shift term dropped from M5; Greek state symbols (T2, E-A0)

The user chose option A ("选择A") after the E-A0 report (`docs/blueprint_a_observability.md`,
official clean run `outputs/20261208-140847_e_a0_observability` at 0069448, identical to the
preliminary run `outputs/20261208-135228_e_a0_observability`).

- **D-A10a:** the kill criterion of plan Section 5 is applied as written. On the primary number
  declared before the run (road term + flow plane, H known, one frame pair, 10 m/s, 1 px flow
  noise, DA V2 and flow errors spatially correlated) the Cramér–Rao std of the shift is 0.30,
  above the typical E1 oracle |b| of 0.18. M5 v1 therefore estimates (log γ, φ, ψ) only. The
  value of a shift term is left to E-A3, which tests it on data.
- **D-A10b (notation):** state symbols use Greek letters that cannot be confused with Latin
  letters: **γ** = DA V2 scale (formerly a), **δ** = DA V2 shift (formerly b), φ = pitch,
  ψ = roll; frame index as subscript (γ_t). Symbols avoided because they resemble Latin letters
  or are already taken: ν (v), ο (o), χ (x), κ (k), ι (i), ρ (p; also inverse depth), ε (noise),
  η (P1 bias ratio H δ/γ). Code identifiers stay English (`log_gamma`, `delta`, `pitch`, `roll`
  in the new `selfcal/` state); the existing geometry modules keep the E1 names `a`, `b` of
  `raw = a / Z + b`, with the mapping stated in their docstrings.

## 2026-12-08: D-A11 HA1a threshold kept; 3-D-plane date oracle added as a sensitivity row (T3)

Context: the O2 validation against the E1-6b `oracle_date` fits failed on all five dates
(`docs/blueprint_a_t3_results.md`), and the zero-roll line fit of E1-6b is biased at near range
when roll ≠ 0. The user replied "保留最佳可追溯性，加入oracle但改进后的参数进行重新计算后得出".

- **D-A11a:** the HA1a threshold 0.0646 (plan Section 5, from M0 0.0752 and O1-date 0.0540) is
  kept unchanged, because it was fixed before any E-A1 result.
- **D-A11b:** E-A1 adds a sensitivity row `oracle_date_plane3d`. It has the same
  levels as O1 (date, drive, date leave-one-drive-out), but takes (H, pitch) from the O2 per-frame 3-D
  plane: the median of O2 over the Eigen-697 frames of the group (the statistic declared for
  the O2 validation before its run). The road AbsRel is recomputed with these extrinsics. Both
  references (O1 and the 3-D-plane oracle) are reported, and so is the gap fraction relative to each.

## 2026-12-08: D-A12 M1 on KITTI uses a labelled no-hood adaptation (T4)

Context: the legacy HOLD confidence (`legacy_v1/hold_state_machine.py`, verified bitwise
against the seven-video record in T4) needs a hood confidence and a hood soft prior, which the
KITTI candidate pipeline (M0) does not have (`docs/blueprint_a_t4_results.md` Section 4). The
user replied (2026-12-08): "在当前场景无必要可以使用标记kitti适配的方法，在后续如需提供我的视频数据则可以加上"
(their own videos are recorded from behind the windscreen near the rear-view mirror and do show
part of the hood).

- **D-A12a:** on KITTI, M1 is run as **`hold_legacy_v1_kitti`** (labelled "KITTI adaptation of
  M1" in every table): scale candidate = M0 (frozen KITTI candidate protocol, `iet_kitti_v1`:
  min 8 ratios, eps 1e-8); state machine and confidence weights unchanged from
  `configs/methods/hold_legacy_v1.yaml`; hood soft prior = 0 everywhere and `hood_conf` = 1.0
  (no hood in KITTI frames, so the hood term never penalises). These two constants are fixed
  here, before any KITTI M1 run, and are not tuned; the user may still change them until the
  first KITTI M1 result exists (as D-A4).
- **D-A12b:** the hood stage of the legacy video front end is added only if the user's own
  videos (which contain the hood) are used later; it is not ported for KITTI.
- **D-A12c (working rule):** commits that only update a document's record paths to the
  official clean re-run need no separate confirmation from the user; all other commits still
  need "提交".

## 2026-12-08: D-A13 flow storage: sparse grid on all drives, dense flow on development drives only (T7; amends D-A7)

Status: **accepted 2026-12-08.** Context: before T7 the user asked how sparse vs dense flow
storage affects the paper and how long each takes, and wrote "请预估这两种选择的计算时间，并结合我想要发表顶会论文给出一个你的推荐，我尊重你的所有建议".
The T7 thread measured the cost (computation time is nearly the same for all options, about
5 h; the options differ in disk: about 51 GB sparse only, about 74 GB with dense development
flow, about 212 GB with dense gap-1 flow on all drives) and recommended the split below, which
the user's message accepts. Nothing had been run on a test drive.

- **D-A13a (all drives, the only flow data of test drives):** as D-A7, sparse correspondences
  on a stride-4 grid (offset 2) of the later frame t of every pair (t − gap, t), over the whole
  image, with the SEA-RAFT flow (float32), the forward-backward cycle residual (float16, NaN
  where the match leaves the image) and the raw SEA-RAFT uncertainty head (float16). Gaps
  {1, 2, 3, 5}. No mask and no threshold is applied when storing: road / non-road selection and
  the cycle and uncertainty gates belong to the downstream measurement config (T8), chosen on
  development drives only and frozen before its first test run. All main results and official
  records use these files. Config: `configs/methods/flow_sea_raft_v1.yaml` (frozen).
- **D-A13b (development drives only):** in addition, the full-resolution forward and backward
  flows (float32) for gap 1, for sampling studies, ablations and figures. Measured 7.25 MB per
  pair (about 23 GB for the 3,186 gap-1 pairs of the 7 development drives).
- **D-A13c:** the grid stride, offset, gaps and stored fields are fixed by the frozen config;
  a test-drive figure or ablation that needs dense flow is computed on demand from the frozen
  config (the stage is bitwise deterministic, T7) and labelled as such.

## 2026-12-09: D-A14 flow-plane measurement constants (T8; selected on development drives)

Status: **fixed by the selection rule declared before the development runs; recorded before
any T8 run on a test drive; for the user's review.** The coordinator's T8 brief (2026-12-09)
requires the road selection, the consistency gates and the frame gap to be chosen on
development drives only and written here before test results are seen. This entry is that
record; it is not a choice made by the user.

- **D-A14a (rule):** `configs/experiments/e_a2_e_a3_flow_plane.yaml` v1 (SHA256
  `63973c3c…fdc6`), written before any T8 development result: grid gap {1, 2, 3, 5} ×
  road selection {mask_t, mask_ts, eroded_ts (5 px)} × cycle gate {none, 2, 1, 0.5 px} ×
  SEA-RAFT uncertainty gate {none, log b ≤ 1}; eligible if coverage ≥ 0.95 of the development
  frames t ≥ 5 with O2 ok and OXTS speed > 2 m/s; smallest pooled median |pitch error| against
  O2; ties within 0.01° broken by the largest per-date |bias|, then coverage, then grid order.
- **D-A14b (result):** grid run `outputs/20261209-095015_flow_plane_grid_dev` (7 development
  drives, 12,695 pairs × 24 configurations per gap; GT guard clean), evaluation
  `outputs/20261209-115230_e_a2_select_dev`: 27 of 96 candidates eligible (all of gap 1, three
  of gap 2); chosen **gap 1, eroded_ts (5 px), cycle ≤ 0.5 px, no uncertainty gate**
  (objective 0.216°, coverage 0.980; the tie band held six gap-1 configurations with the
  0.5 px cycle gate). Larger gaps were worse on every road selection and gate (gap 2 best
  0.29°, gap 5 best 0.36° at coverage ≤ 0.65).
- **D-A14c (frozen config):** `configs/methods/flow_plane_v1.yaml`, SHA256
  `110750f2a1e3e44b2bf8face5322c90d2d29d19c982e02cb70a1aa3c45f0003a`. Every T8 test run (E-A2,
  E-A3, the KITTI-fine-tuned secondary row) uses this file unchanged; a change creates
  `flow_plane_v2.yaml`, and all versions run on test drives are reported.
- **Development caveat (reported, not used to change anything):** on the development frames
  the chosen configuration has a per-date pitch bias of +0.51° on 09_29 (18 frames of one
  drive), while the other four dates are within ±0.10°. HA2's per-date rule (≤ 0.2°) may
  therefore fail on test.

## 2026-12-10: D-A15 additional pre-registered criterion HA4c for M5 (T9)

Context: HA4a's threshold (0.0646) is already met by the single-frame M2 (0.0574, T5), so it no
longer tests what M5 adds. The coordinator proposed a criterion "M5 significantly better than
M2 / M2-McC, otherwise stop Blueprint A"; the T9 thread put three options to the user (A: add
HA4c, failure triggers a re-plan; B: add HA4c, failure stops Blueprint A; C: no new criterion).
The user replied "a" (2026-12-10). Nothing had been run on a test drive with M5 or M3.

- **D-A15a (HA4c):** on all evaluated frames of the 28 test drives, all standard_eigen pixels
  (monodepth2 GT, Garg crop, 1 < gt < 80, clip [1, 80]), paired on identical pixels, the
  cluster-bootstrap 95 % CI (over drives, 10,000 resamples, seed 20261208) of the mean
  per-frame AbsRel difference M5 − M2 lies entirely below 0. The same comparison against
  M2-McC is made on the Eigen-697 frames (where M2-McC exists, T5). Exact operational form in
  `docs/blueprint_a_m5_preregistration.md`.
- **D-A15b (consequence):** if HA4c fails, the depth-accuracy claim of Blueprint A is dropped
  and a re-plan is written before any further work item (T11, second dataset); the user then
  decides between a pivot (pitch / roll, temporal stability, uncertainty, or the metric-FM
  route) and stopping. Blueprint A is not stopped automatically.

## 2026-12-10: D-A16 M5 v1 stops at the development result; metric-FM road-scale check first (T9)

Context (development drives only, runs listed in `docs/blueprint_a_dev_log.md`): every one of
the 144 pre-declared M5 candidates is worse than single-frame M2 on all-pixel AbsRel (best
0.1331 vs 0.1276); no candidate reaches 2σ coverage 0.85 (max 0.79); with O2 geometry the
per-frame exact limit equals M2 (0.1279) and the selected temporal constants make it 5.4 %
worse; M3's best smoothing is α = 1 (none). M5 improves pitch / roll (median |error| 0.16° /
0.44° vs M2 0.28° / 0.66°). The user chose option 2 (2026-12-10, reply "2").

- **D-A16a:** M5 v1 (DA V2 relative depth) is not frozen and not run on test drives now. If a
  later method is pre-registered, M5 v1 (the candidate the T9 selection rule picked, with the
  coverage fallback flagged) is pre-registered with it as an ablation row and run on the test
  drives in the same single run. The T9 development result is reported as such.
- **D-A16b:** before any second dataset or further Blueprint A work item, a descriptive,
  training-free check of road-plane scale correction for metric foundation models is run on
  the **development** drives (not the Eigen-test drives, which are test data under D-A1), with
  its rule and go / no-go criterion fixed in a config reviewed by the user before the run.

## 2026-12-10: D-A17 Blueprint A wrap-up decisions (user, chat discussion; recorded 2026-12-11)

The user's supplementary notes to the Blueprint A wrap-up are recorded in `docs/glossary.md`
(terms D-A16b, G1–G3, 2611.17903, E2-0 to E2-3, E3, "小论文 B 线").

- **D-A17a:** G2 (test-time scale correction from extrinsics) is no longer pursued as the main
  contribution for a top-venue paper.
- **D-A17b:** the IV/ITSC short paper on M5's pitch / roll estimation ("小论文 B 线") is set
  aside for now.
- **D-A17c:** Blueprint A code is not moved; it is frozen in place (CLAUDE.md note, proposed as
  a diff for the user's approval), and new code does not import it.
- **D-A17d:** the final Blueprint A state is tagged `blueprint-a-final` (annotated, at 8ee2917).
- Next-stage items E2-0 (reproduce arXiv 2611.20518 Table F.2 on KITTI with its protocol, a
  hard prerequisite), E2-1 to E2-3 and E3 (multi-dataset failure map, decision mid-February)
  are defined in the glossary; they are plans, not decisions on results.

## 2026-12-11: D-A18 answers to the re-planning questions (user, thread reply)

Questions from `docs/replanning_blueprint_a.md` Section e.
- **D-A18.1 (1A):** M5 v1 is not run on test drives now; only inside a later joint
  pre-registration, as an ablation row (D-A16a unchanged).
- **D-A18.2 (2A):** download the KITTI annotated depth GT for E2-0, after its size is reported.
- **D-A18.3 (3A):** DDAD is the first additional dataset for E3.
- **D-A18.4 (4A):** E2 / E3 models are the four E1 models plus the models 2611.20518 evaluates.
- **D-A18.5 (5B):** the 3 % road-scale-noise test is done inside E2-3, on the best input mode.
- **D-A18.6 (6B):** all caches stay on E:. No external disk can be bought before the new budget
  (expected April 2027). Disk space for E2 / E3 must be planned within E: (568 GB free on
  2026-12-11); any deletion of caches needs the user's separate approval.
- **D-A18.7 (7B):** `blueprint-a-final` stays at 8ee2917; `blueprint-a-wrapup` tags 7f00a25.

## 2026-12-11: D-A19 research statement as decision anchor; E3 criterion 5; G4 (user, project chat)

Context: the user drafted `docs/research_statement.md` (committed separately in 8fec4d5). It states
the core question (when a monocular-camera AI system has enough confidence to support real use in
the physical world; sub-questions reliability, operational boundaries, standards) and the working
hypothesis "geometry as a verifier, not a corrector" (a hypothesis, not a result).

- **D-A19a:** `docs/research_statement.md` is the anchor for stage-level decisions. Rule added to
  CLAUDE.md Section 2: every stage-level decision (new blueprint, pivot, paper target, choice of E3
  candidate problems) is checked against it, and the check (does it serve the core question, which
  sub-question) is recorded here. A direction that only reduces error without answering "when can
  the output be trusted" is labelled "off the main line" (偏离主线), with the reason it is still
  worth doing.
- **D-A19b:** E3 candidate criterion 5 changes from "a feasible correction signal exists" to
  "**a signal observable at test time predicts this kind of failure**". Correction becomes
  optional. This supersedes the wording "有可行的信号" in `docs/glossary.md` (E3) and "with a feasible
  signal" in `docs/replanning_blueprint_a.md` Section d; those documents are not edited.
- **D-A19c:** E3 adds a predictability layer: for every failure mode and every candidate signal
  (road-plane consistency, multi-view tiling consistency, temporal consistency, intrinsics
  consistency, cross-model consistency), compute AUROC, risk–coverage curves and conformal
  coverage.
- **D-A19d:** the literature scan adds **G4**: uncertainty estimation, failure prediction, runtime
  monitoring and conformal prediction for monocular depth. Until G4 is done, the novelty of
  "geometry as a verifier" is treated as unverified.
- `docs/e3/e3_plan_draft.md` does not exist yet (checked 2026-12-11); it will be written to
  D-A19b–d when E3 is drafted, not created now.

Check against `docs/research_statement.md` (D-A19a applied to this decision): serves the core
question. D-A19b and D-A19c serve **reliability** (which test-time signals predict metric error)
and **standards** (risk–coverage and conformal guarantees); the E3 atlas itself serves
**operational boundaries**. D-A19d is a novelty check for the same hypothesis. Not off the main
line. E2-0 (in progress) is a protocol validation prerequisite for E3 and is not changed by this
decision.

## 2026-12-11: D-A20 V0, the "geometry as a verifier" gate

Status: **accepted** (all before any V0 computation). The user chose option A for the resolution
setting (2026-12-11, reply "选择A"), accepted all three edits of the decision rule and approved the
inference (2026-12-12, reply "1，全部接受，2批准推理"). Config fixed; committed SHA256
`0522257477d1f26cb06f5062934762fadd8ae243a61949de47db67f407a220c0`. The preliminary runs recorded
`2ab6a116…76fe`, the same content with CRLF line endings (normalised to LF before the commit;
no value changed). Config:
`configs/experiments/v0_verifier_gate.yaml` (status draft).

Context: the user's V0 task (2026-12-11) asks whether the road-plane consistency signal of
D-A16b (S1 = |log s_F1|) predicts per-frame failure of a metric foundation model (AbsRel > τ)
without ground truth, and whether it adds information beyond UniDepthV2's own uncertainty (S2).
Development drives only (7 drives, 3,193 frames); analysis of existing D-A16b data, plus a
re-inference of UniDepthV2 for its uncertainty output, which needs the user's approval.
Precondition checked: E2-0 is committed (2bf185a, official record 75dd2d9) and found no fault in
the inference pipeline; it found that our UniDepthV2 wrapper leaves `resolution_level` unset
(DIMED: 9), which changes the per-image scale of UniDepthV2 RGB-only by up to 35 % on the
750 × 375 view (`docs/e2_0_results.md` 4.3).

- **D-A20a (data):** primary row UniDepthV2 RGB-only, τ = 0.10; τ = 0.15 and the per-model 80th
  percentile of raw AbsRel are descriptive, as are UniDepthV2 + K, Depth Pro + f and MoGe-2 + fov.
  The frame without a valid F1 plane (0005 / 0000000056) is excluded and listed.
- **D-A20b (resolution, accepted: option A):** the primary row uses the D-A16b data
  (default setting); pre-declared sensitivity rows with `resolution_level` = 9; if the two
  settings give different verdicts, V0 is "setting-dependent" and not a GO. (Not chosen: B, level 9
  primary; C, default only.)
- **D-A20c (S2 semantics):** UniDepthV2's `confidence` is exp(σ), where σ is trained to regress
  the metric log-depth error (arXiv 2502.20110v2, Sec. III-E, Eq. 5) [verified]. So S2 uses the
  mean and the 90th percentile of σ (larger = more expected error), on the full frame and on the
  predicted road mask. It is a strong baseline: it was trained to predict exactly this error.
- **D-A20d (decision rule, accepted with the edits):** in this order on the primary row: GO = AUROC(S1) ≥ 0.65,
  cluster-bootstrap CI lower bound > 0.5 and ΔAUROC(S2 + S1 vs S2, leave-one-drive-out logistic
  regression) ≥ 0.03; REDUNDANT = AUROC ≥ 0.65, CI lower bound > 0.5, ΔAUROC < 0.03;
  NO_GO = AUROC < 0.60, or AUROC < 0.65 with a CI that contains 0.5; otherwise WEAK. Proposed
  edits to the user's rule: the order, the CI condition in REDUNDANT, and "CI contains 0.5" alone
  no longer forces NO_GO when AUROC ≥ 0.65 (with 7 drives that is inconclusive, so WEAK).

- **D-A20e (implementation, uncommitted):** `models/fm_unidepth_unc.py` (UniDepthV2 with sigma
  and an optional `resolution_level`; the E1 wrapper is unchanged), `verify/signals.py` (method
  side), `eval/verifier_stats.py`, entry points `scripts/run_v0_unidepth.py`, `run_v0_signals.py`,
  `run_v0_analysis.py`; tests `tests/test_v0_verifier.py`. A row is also marked unstable when
  fewer than 5 % of its frames are negatives (e.g. UniDepthV2 + K at τ = 0.10).

Check against `docs/research_statement.md` (D-A19a): serves the core question. V0 is the first
direct test of the working hypothesis "geometry as a verifier" and answers part of sub-question
1 (**reliability**: which test-time observable signal predicts metric error, and whether it adds
to the model's own uncertainty); the risk–coverage curves are a first step towards sub-question 3
(**standards**). Not off the main line. Limits: development drives that were also used to tune
M5 v1 (no M5 output is read); 7 drives, so all CIs are descriptive; G4 (D-A19d) is not done, so a
positive result is not yet a novelty claim.
- **D-A20 outcome (2026-12-12, recorded, not a new decision):** official clean run at cdf1695,
  byte-identical to the preliminary run: primary row AUROC(S1) 0.629 (CI 0.470–0.706),
  ΔAUROC +0.011, verdict **NO_GO** in both settings (resolution_level 9 is a no-op on full KITTI
  frames, so the two settings are the same data). Details and the [inferred] reading:
  `docs/v0_verifier_gate_results.md`.

## 2026-12-12: D-A21 E3-DDAD plan accepted (user, thread reply "全部接受")

Plan: `docs/e3/e3_ddad_plan.md` (written 2026-12-12, before any DDAD data was downloaded or any
DDAD result existed). The user accepted all seven items of its Section 10 as recommended:
- **D-A21.1:** data path D3 option A (stream `DDAD.tar` through a resumable filter; keep only
  `CAMERA_01`, LiDAR, calibration and scene JSON of the 50 val scenes = test and 40 stratified
  train scenes = development); D1 (MoGe DDAD subset, DIMED DDAD per-image results) and D2
  (`gt_val.zip`) downloads approved.
- **D-A21.2:** model outputs stored as float16 full-resolution depth (≈ 230 GB on E:); departs from
  D-A7 (float32) for E3 only.
- **D-A21.3:** first-pass variants of plan Section 5 (UniDepthV2-L ± K, Depth Pro ± f, MoGe-2-L ±
  fov, DA-V2 Metric VKITTI Small); the other DIMED architectures as a second pass after a
  weight-size and environment report.
- **D-A21.4:** evaluation range 1 < gt < 80 m, clip [1, 80] primary; ≤ 200 m as sensitivity.
- **D-A21.5:** primary failure label AbsRel > per-variant 80th percentile of raw AbsRel on the
  development scenes; τ = 0.10, 0.15 and δ1 < 0.5 descriptive.
- **D-A21.6:** decision rules C1–C4 of plan Section 7 as written; they are fixed from now on and
  are copied unchanged into the frozen config `configs/experiments/e3_ddad_v1.yaml`.
- **D-A21.7:** E3D-1 tolerance: identical valid-pixel sets on ≥ 99.9 % of the pixels of every
  frame and max |Δdepth| ≤ 1 cm against the official `gt_val.zip`.
- Still needing separate approval: GPU inference (E3D-0 and E3D-2), the pre-registration of the
  test run, any commit ("提交") and any deletion of caches.

Check against `docs/research_statement.md` (D-A19a): serves the core question; C1 and C2 serve
sub-question 1 (reliability), the atlas and C3 sub-question 2 (operational boundaries), C4
sub-question 3 (standards). Not off the main line. G4 (D-A19d) is done
(`docs/g4_related_work.md`, 2611.13769 read in full on 2026-12-12), so novelty claims follow its
Section 7.
- **D-A21 addendum (2026-12-12, user replies in the E3-DDAD thread, after the download facts below and
  before any DDAD image or result was looked at):**
  - Facts that forced the change [verified 2026-12-12]: the TRI S3 server delivers about 4 MB/s per
    connection (about 8 MB/s with 4), so streaming the whole 275 GB tar (option A) would take about 19 h;
    the tar stores each scene's directories contiguously, so a header-only byte index
    (`scripts/index_ddad_tar.py`, 119,255 members, all chunk walks contiguous) allows Range downloads of the
    kept directories only; `ddad.json` gives train = scenes 000000–000149, val = 000150–000199; DDAD
    publishes no per-scene location label (not in `ddad.json`, not in the scene JSON, none found online).
  - **D-A21.1 revised:** download by Range requests (option C') of `CAMERA_01`, LiDAR, calibration and
    scene JSON of the 50 val scenes (test) and **75** train scenes (development; the user asked for 75+
    instead of 40), about 69 GB (`scripts/fetch_ddad_ranges.py`).
  - **Development scenes:** `random.Random(20261208)` sample of 75 of the 150 train scenes, stratified
    by scene length (52 long, 23 short; proportional), chosen from scene ids and image counts only;
    list in `configs/datasets/ddad_e3_scenes.yaml`. Location stratification (plan Section 3) is dropped.
  - **Location breakdown:** the "always reported per-location breakdown" of plan 6.4 is replaced by a
    descriptive breakdown by inferred groups (labelled as inferred). DDAD gives no regional
    operational-boundary claim. C1–C4 rules are unchanged (none uses location).
  - **E3D-0 GPU inference approved** (config `configs/experiments/e3d0_dimed_ddad.yaml`; same pass criteria
    as E2-0).
  - Disk consequence [inferred]: with 75 development scenes, float16 outputs of 7 variants for about
    10,700 frames take about 350 GB instead of 230 GB.

## D-A22 E3-DDAD config freeze and pre-registration (2026-12-14, user: "按建议")

Context: development analysis of E3-DDAD (`docs/e3/e3_ddad_dev_log.md`). The user accepted the four
proposals made in the E3-DDAD thread:
- **D-A22.1:** S1 uses H = calibrated CAMERA_01 extrinsic z. The LiDAR road plane on the development
  scenes is ~4 % lower (oracle check, reported only).
- **D-A22.2:** C3 rule unchanged, tested as written; the pre-registration states that the development
  scenes already disagree with its prediction on DA-V2 and MoGe-2 + fov.
- **D-A22.3:** C4 completed: primary score = S1+S3 logistic regression fitted on all development frames
  (coefficients frozen); the "≥ 0.10 above the best baseline" margin is judged per primary row and C4
  holds on ≥ 3 of 5 primary rows (aligned with C1).
- **D-A22.4:** S5 is descriptive only.
- Frozen config `configs/experiments/e3_ddad_v1.yaml` with constants
  `configs/experiments/e3_ddad_v1_constants.json`; pre-registration `docs/e3/e3_ddad_preregistration.md`;
  test entry points gated by `utils/prereg.py`.

Research-statement check (D-A19a): serves the core question (when is a monocular depth output
trustworthy) through sub-question 1 (reliability: can a GT-free signal tell failing frames apart, C1/C2)
and sub-question 2 (operational boundary: a risk-controlled acceptance rule with a stated α, C4). C3 asks
when geometry can serve as a verifier. On the main line.

## 2026-12-14: D-A23 direction after E3 (user, thread reply on `docs/replanning_after_e3.md` Section 8)

Context: E3-DDAD test verdicts (C1 holds, C2 contradicted, C3 and C4 fail; `docs/e3/e3_ddad_results.md`)
and the re-planning document `docs/replanning_after_e3.md` (no new experiment, no download; its
Section 2.3 is a read-only descriptive summary of the existing test per-frame evaluation). The user
answered all six questions as recommended except Q5 (reply: "第八节除Q5选c外其余皆按推荐进行").
- **D-A23.1 (Q1 A):** the paper line becomes "monitorability and trust boundary of metric depth FMs"
  (failure type × deployment condition, e.g. intrinsics given or not, decides whether failures can be
  predicted; risk-controlled acceptance where they can). The E3 signal atlas with S3 as primary signal
  (direction 1) and the analysis of why UniDepthV2 + K is not monitorable (direction 3) are folded into it.
  Order: R1 (DDAD exploratory analysis, development scenes, CPU) → R2 (KITTI Eigen test pre-registered
  confirmation) → R3 (nuScenes, decided around mid-January 2027, download and inference need separate
  approval).
- **D-A23.2 (Q2 A):** the first confirmatory second dataset is the KITTI Eigen test split (R2); nuScenes
  only after R1 gives a clear rule and R2 replicates it.
- **D-A23.3 (Q3 A):** new pre-registrations use the relative development-q80 label and an absolute
  threshold label (AbsRel > 0.15 or δ1 < 0.5; fixed at the end of R1) side by side as primary labels.
- **D-A23.4 (Q4 A):** every new analysis on DDAD is labelled exploratory; the E3-DDAD verdicts are not
  changed; new claims are confirmed only on data not yet touched by these signals.
- **D-A23.5 (Q5 C):** the target venue is not fixed now; it is decided at the mid-February 2027 E3
  decision point.
- **D-A23.6 (Q6 A):** no learned monitor for now; reconsidered after R2.
- Termination conditions as in `docs/replanning_after_e3.md` Section 6 (R1-kill, R2-kill).

Research-statement check (D-A19a): serves the core question. R1/R2 address sub-question 1 (reliability:
which test-time signals predict which failure types), sub-question 2 (operational boundaries: deployment
conditions under which gross failures occur) and sub-question 3 (standards: risk-controlled acceptance
where failures are monitorable). The "geometry as a verifier" hypothesis is kept as one candidate
mechanism, not as the paper's premise. Not off the main line.

## 2026-12-15: D-A24 R1 plan, T1' reading and absolute label (user, R1 thread)

- **D-A24.1:** R1 plan `docs/r1/r1_ddad_plan.md` confirmed (reply "123按推荐进行4选择O1"): R1 organised by
  deployment condition (D-cal / D-uncal, each with only the signals available there); termination T0 + T1
  (D-A23 wording, reported) + T1' (deployment-consistent kill, the criterion actually applied) + T2 + T3 + T4;
  DDAD test looked at once, descriptively, after the v2 list is committed; option O1 only.
- **D-A24.2:** T1' is recorded as **not triggered** by its rule (reply "T1选A并提交"), although condition (b) is
  met only through uncalibrated committee signals used with negative weight (`docs/r1/r1_ddad_results.md`
  Section 4.3, 8). Whether D-uncal monitoring transfers is hypothesis H3 of `docs/r1/r1_v2_hypotheses.md`,
  tested in R2; whether a failed H3b counts as R2-kill is decided in the R2 pre-registration.
- **D-A24.3 (recommendation for D-A23.3, to be fixed in the R2 pre-registration):** absolute primary label
  AbsRel > 0.15; δ1 < 0.5 descriptive (unstable on 4 of 7 DDAD development rows).
- Commits: R1 analysis and v2 list 9916418; clean re-run and step E records in `docs/r1/r1_dev_log.md`.

Research-statement check (D-A19a): serves the core question; R1 addresses sub-question 1 (which signals
predict which failures, and why: distance to a more accurate reference) and sub-question 2 (gross-failure
rates per deployment condition). Not off the main line.

## 2026-12-15: D-A25 R2 KITTI confirmation: result, H2b reading, R2-kill and next step (user, R2 thread)

- **D-A25.1 (R2 set-up, recorded here):** plan `docs/r2/r2_kitti_plan.md` confirmed with 1A (full frame, `standard_eigen`
  protocol), 2A (UniDepthV2 `resolution_level` 9), 3B (reuse E1 test / D-A16b dev depth with T0 checks), 4A (R2-kill =
  H2a only; a failed H3b only narrows the D-uncal claim). During development: the 6 dev GPU runs flagged dirty only by
  untracked files are kept (1A); the D-cal best-model rule is applied as written (DA-V2 0.12941 vs UniDepthV2+K 0.12953, 2A).
  Pre-registration `docs/r2/r2_kitti_preregistration.md` committed in 10fc755 ("规则不改").
- **D-A25.2 (result, single test run on 10fc755, `docs/r2/r2_kitti_results.md`):** T0 all passed. H2a **fails**
  (Spearman −0.491, CI [−0.641, −0.311], 36 pairs) → **R2-kill**. H3b does not transfer (DDAD-fitted combination 0.454).
  H4 fails (0.837). H5 not applicable. H3a (judged on dev): MoGe-2 w/o fov consistent, Depth Pro w/o f and DA-V2 flipped.
- **D-A25.3 (H2b reading):** recorded as **undecidable** (all 4 pairs have MoGe-2 w/o fov as target, unstable on test,
  q80 positives 4.9 %); the rule function's raw output "fails" is noted and `verdicts.json` is left unchanged. Reason: the
  plan's rule "unstable rows are reported, not interpreted" and the H2a exclusion of unstable targets; the pre-registration
  did not spell out this case.
- **D-A25.4 (direction):** R2-kill takes effect; R3 paused (nuScenes not started). No commitment yet to a negative short
  paper or an outline. Next: a stage review in the style of `docs/replanning_after_e3.md` that lays out all positive and
  negative DDAD + KITTI evidence (including B1 flip consistency, B2 over-fitting lowering the combinations, the depth
  confound of σ) and compares an analysis / audit paper with exploring single-model self-consistency / probe mechanisms,
  before deciding.
- Commits: 722dd55, cbe39d1, ca2347f (code and dev), 10fc755 (pre-registration); results and this entry in the next commit.

Research-statement check (D-A19a): serves the core question. R2 is the pre-registered test of whether a monitorability law
found on one dataset holds on another, i.e. sub-question 1 (reliability: can failures be predicted without GT, and does
the predictor transfer) and sub-question 2 (operational boundaries: the calibrated / uncalibrated conditions behave
differently on KITTI and DDAD). A negative result here bounds what can be claimed about trust; not off the main line.

## 2026-12-15: D-A26 direction after R2: self-consistency pilot P1 and audit-paper skeleton (user, R2 thread reply on `docs/replanning_after_r2.md` Section 6)

- **D-A26.1 (Q1 = C):** a time-boxed self-consistency pilot P1 (about two weeks, 2026-12-16 to 12-31) on the
  development splits only (DDAD dev, 75 scenes / 6,350 frames; KITTI dev, 7 drives / 3,193 frames); no test split is
  touched. In parallel, the skeleton and figures of an analysis / audit paper built from the existing DDAD + KITTI
  evidence (no conclusion or abstract until the gate). Gate passed → a new pre-registration on an unseen dataset (R3',
  nuScenes first; download and disk plan reported and approved separately). Gate failed → stop the self-consistency
  route, finish the audit paper (RA-L / IV level), with the pilot as a negative section.
- **D-A26.2 (Q2, adjusted after the user's technical check):** P1a = temporal consistency on all 7 variants and all
  dev frames, CPU only (both dev splits are consecutive frames and all dev depth maps are on disk), plus the G5
  literature search. P1b (GPU, to be approved separately) = crop / field-of-view consistency and a scale / structure
  split of B1 (the E3 and R2 inference scripts stored only frame statistics of the flip difference, so the flip pass
  must be re-run); first on a sampled dev subset, then on all dev frames if useful; UniDepthV2 ± K and Depth Pro ± f
  first. Intrinsics-perturbation response is dropped: Depth Pro depth is exactly proportional to f_px (elasticity
  constantly 1, `docs/e1_4_results.md`), RGB-only rows have no intrinsics input, leaving one valid pilot row. Feature
  probes stay in a second batch, only after the gate. Signal directions and aggregations are written into the pilot
  plan before any data is seen; no learned weights.
- **D-A26.3 (Q3, gate):** P1 passes only if (1) at least one single-model signal reaches q80 AUROC ≥ 0.70 on at least
  4 of 7 rows (or a majority of the rows covered) in each of DDAD dev and KITTI dev; (2) the same signal has no row
  < 0.5 in either dataset; (3) on UniDepthV2 RGB or UniDepthV2+K, on at least one row, it is ≥ 0.05 above the fixed
  baseline `b1_flip_median` **and** its own q80 AUROC is ≥ 0.70 with DDAD dev scene-bootstrap 95 % CI lower bound > 0.60.
- **D-A26.4 (Q4 = A):** keep D-A23 Q5 = C: the venue is decided in mid-February; the early-January gate result narrows it.
- Record: `docs/replanning_after_r2.md` (revised with the user's corrections: official DDAD dev run `025647`, B1
  median vs p90 split, KITTI test saturation range, candidate costs).

Research-statement check (D-A19a): serves the core question. The pilot looks for test-time signals that depend only on
the model under test and therefore may transfer across datasets (sub-question 1, reliability; sub-question 3, standards:
a transferable acceptance rule); the audit paper states where existing signals stop being trustworthy (sub-question 2).
Not off the main line. Guard: a feature probe that only regresses error without a cross-dataset transfer test would
drift toward error reduction and is therefore kept behind the gate.

## 2026-12-15: note on D-A20c, UniDepthV2 sigma semantics (recorded, not a new decision)

Requested by the user (2026-12-15). D-A20c states that UniDepthV2's `confidence` = exp(sigma) and that sigma regresses
the metric log-depth error (arXiv 2502.20110v2, Sec. III-E, Eq. 5). Three local sources disagree [verified, line numbers
checked on this machine]:
1. Paper (the basis of D-A20c): sigma regresses |log Z - log Z*|, metric, no scale alignment.
2. Repository training code and repository config (commit 8d8cfe4; `E:/research/external/UniDepth` and the vendored
   `third_party/UniDepth` are identical up to CR line endings): `unidepth/ops/losses/confidence.py` L13
   (`rescale: bool = True`), L39-45 (per-image median(gt)/median(pred) alignment), L47-49
   (`|(input_fn(pred) - input_fn(gt)).norm - input|`), L61 (`config.get("rescale", True)`);
   `configs/config_v2_vitl14.json` L57-65 (`"name": "Confidence"`, `input_fn` linear, `output_fn` sqrt, no `rescale`
   key); `unidepth/models/unidepthv2/unidepthv2.py` L223-230 passes `outputs["confidence"].log()`; `decoder.py` L459
   `confidence = exp(clip(logconfidence, -8, 8))`. So sigma = log confidence regresses the scale-aligned absolute
   linear depth error in metres; it cannot carry the global scale error.
3. Released weights config `weights/unidepth_v2_vitl14/config.json` (SHA256 09eb0ea8...0a816, HF revision 52b349b)
   L166-174: `"name": "Regression"`, `fn` l1, `input_fn` linear. `unidepth/ops/losses/regression.py` L7-62 needs a
   `target` argument that `unidepthv2.py` L224-229 does not pass, so the released code cannot run this config as is;
   the loss the released weights were trained with cannot be determined from the released code.
Our wrapper `src/metric_grounding/models/fm_unidepth_unc.py` L9-11 follows the paper ("larger sigma = larger expected
error"); V0 S2, the R1 / R2 sigma rows and H6 use that orientation. Observed: sigma decreases with depth in the bulk of
the frame (within-frame Spearman with gt: DDAD -0.67, KITTI -0.78 (user), KITTI test sample -0.75 [verified],
`docs/r2/r2_kitti_results.md` Section 5), which does not fit a linear metre-error regressor either. A descriptive
direction check on DDAD dev is planned in `docs/p1/p1bc_plan.md` Section 1.2. No frozen verdict (V0, E3, R1, R2, P1a)
is changed; results will be added here as a footnote only.
Footnote (2026-12-15, `outputs/20261215-225647_p1_sigma_direction_dev`, `docs/p1/p1_sigma_direction_results.md`):
declared rule "undetermined" for both variants (rho with the aligned metre error negative in the 1-10 m band, positive
in 20-40 and 40-80 m); within every depth band sigma ranks the oracle-scaled |log| error positively (0.06-0.18); 98 %
of pixels have sigma <= 0, and the sigma > 0.5 tail (0.2-0.3 %) has median errors of about 10 m. Sigma is not a clean
regressor of either documented target; no frozen verdict changes.

## 2026-12-15: D-A27 P1b-lite, P1c and the stop rule (status: accepted, user 2026-12-15)

Plan: `docs/p1/p1bc_plan.md` (written before any P1b / P1c computation; revised the same day with seven corrections by
the user). The user accepted all five confirmation points of plan Section 6 (2026-12-15). Does not rewrite D-A26; the
parts it supersedes are named below.
- **D-A27.1 (order):** sigma direction check (CPU) -> P1b-lite (zoom response alpha with s in {1.5, 2.0}, intrinsics
  rescaled with the actual ratios s_x = W / w_c, s_y = H / h_c and cx' = (cx - x0 + 0.5) s_x - 0.5; plus the B1
  scale / structure split, which runs independently of the alpha kill; UniDepthV2 +/- K; sampled dev subsets: DDAD 8
  frames per scene, KITTI 40 per drive, seed 20261208) -> P1c (ridge probes on frozen UniDepthV2 `depth_features`,
  pooled only over the patches inside the unpadded image, trained on DDAD dev, judged on KITTI dev). Serial; no GPU and
  CPU-heavy work in parallel.
- **D-A27.2 (kill for the crop route):** on UniDepthV2 RGB, |Spearman(alpha, |log s*|)| must be >= 0.3 with the same
  sign on both the DDAD dev and the KITTI dev subset; otherwise the crop route stops (no full P1b, alpha does not enter
  the D-A26.3 gate). Signed rho(alpha, log s*) and rho(|alpha|, |log s*|) are reported only.
- **D-A27.3 (P1c criterion, exploratory):** primary score for both rows, without extra learned weights:
  y_total = (exp(y_scale) - 1) + exp(y_struct) (KITTI dev UniDepthV2+K q80 failures are 95.3 % scale type, so a
  structure-only score would fail by construction); the scale, structure and direct raw-AbsRel heads are reported in
  full. Positive if the RGB or the +K row reaches, on KITTI dev, q80 AUROC >= 0.70, >= 0.05 above `b1_flip_median`,
  and within-scene AUROC >= 0.60, all three. Controls: B2 probe (a B2 pass voids the positive), scene-block label
  permutation stratified by scene length (100-frame and 50-frame scenes permuted within their stratum), mean
  predictor. Not a substitute for the D-A26.3 gate.
- **D-A27.4 (supersedes the order in D-A26.2):** D-A26.2 keeps feature probes "only after the gate"; P1c runs before it
  as an explicitly exploratory exception (user, 2026-12-15).
- **D-A27.5 (stop rule; supersedes the failure branch of D-A26.1):** P1b-lite verdict by 2026-12-20, P1c result by
  2026-12-27, hard stop 2026-12-29 (JST). No positive result by then -> stop the P1 pilot and re-frame the topic around
  the top-venue target (CVPR / ICCV) at the mid-February decision point; the E3 / R1 / R2 / P1a / P1b-lite / P1c
  evidence is kept as the motivation chapter of that paper. No audit paper (the user's goal is a top-venue paper; the
  "finish the audit paper (RA-L / IV level)" branch of D-A26.1 no longer applies). No rescue variants after a failure.
  A positive result only justifies a new pre-registration on an unseen dataset (nuScenes first; download and disk
  approved separately) and does not change the recorded P1a gate failure.

Research-statement check (D-A19a): serves the core question (sub-question 1 reliability, sub-question 3 a transferable
acceptance rule); P1c includes a cross-dataset transfer test, so it does not drift toward error reduction. Not off the
main line.

## 2026-12-16: D-A28 direction after P1: physics-consistency verification (A) with deployment-level scale acceptance (C), A0 pre-checks first (status: accepted, user 2026-12-16)

Basis: `docs/replanning_after_p1.md` (stage review after P1; revised with the user's corrections of 2026-12-16).
P1 is complete (P1a gate failed; sigma direction undetermined; P1b-lite crop route killed; P1c exploratory positive
for UniDepthV2 +K only, weakened by diagnostics, `docs/p1/p1c_results.md`, 6feeb36, closed by the user). No audit paper
(D-A27.5 stands).
- **D-A28.1 (route, Q1):** one paper combining C (deployment-level metric-scale acceptance from road geometry and the
  mounting height) and A (verification by cross-task multi-view geometric constraints: optical flow, epipolar geometry,
  mounting height). C alone is judged RA-L level and is not pursued first. Wording: flow is itself a learned model, so
  A is not described as "independent of learned priors"; common failures of flow and depth are checked explicitly.
  B (monitor adaptation with geometric pseudo-labels) only after A holds.
- **D-A28.2 (first stage, Q4):** A0 = two 0-GPU, no-download pre-checks, target 3–4 days, plan
  `docs/a0/a0_precheck_plan.md`: A0-1 visual and indicator check of the UniDepthV2+K common hard frames (real structural
  error vs LiDAR / dynamic-object / calibration GT artefacts; KITTI also against the official annotated depth); A0-2
  minimal structure-branch probe on the stored KITTI dev SEA-RAFT flow (`20261208-221505_clean_flow_dev`). Both pass ->
  write the C + A pilot plan (dev only; deadline provisionally 2026-12-31, fixed after A0). Either fails -> re-frame at
  the mid-February decision point under D-A27.5; C is not done alone.
- **D-A28.3 (two binding changes to C, written into the pilot plan after A0):** (a) no a-priori "not applicable"
  declaration for any model (that would use GT); a GT-free road-coplanarity test (`f1_sigma` and similar) is the first
  gate; (b) the model-dependent systematic anchor offset delta_sys (about ±0.03 after full scene / drive aggregation,
  p90 error 0.06–0.10) must be handled explicitly (compound tolerance, a near-field road-scale verification scope, or a
  demonstration that the flow plane removes it); a plain SPRT is not acceptable.
- **D-A28.4 (labels, Q2):** acceptance targets use absolute tolerances at deployment level (|log scale error| <= eps,
  error rate <= alpha); per-variant percentile labels are descriptive only.
- **D-A28.5 (anchor, Q3):** development uses the mounting height only (RGB + calibration); CAN vehicle speed is left for
  nuScenes. The `odo_*` exception of CLAUDE.md Section 6 is not extended.
- **D-A28.6 (venue, Q5):** target CVPR 2028, confirmed at the mid-February decision point; ICCV 2027 is not attempted.
- **D-A28.7:** the D-A27.5 hard stop of 2026-12-29 is superseded by the A0 schedule above; the P1 pilot is closed.
  New experiments other than A0 stay paused; no nuScenes download and no R3' until the pilot passes.

Research-statement check (D-A19a): serves the core question; sub-question 1 (when a metric-depth output is reliable),
sub-question 2 (deployment conditions under which the anchor or the structure check flags it) and sub-question 3
(absolute-tolerance acceptance rules with error control). The "recalibrate" branch of C produces a correction only as a
by-product of the acceptance decision; it is not a claim. Not off the main line.

## 2026-12-17: D-A29 direction after A0: safety-critical 3D distance verification (X), pre-check X0 first (status: accepted, user 2026-12-17)

Basis: `docs/a0/a0_precheck_results.md` (A0-1 and A0-2 failed, 9160451); `docs/replanning_after_a0.md` (D1 deferred by the
user on 2026-12-17, reasons recorded at the top of that file); `docs/replanning_xyz.md` (comparison of X / Y / Z;
user decisions of 2026-12-17). No audit paper (D-A27.5 stands).
- **D-A29.1 (route, Q1):** the main line is X: verification of the distance to the nearest obstacle in the ego corridor,
  with an asymmetric safety lower bound and abstention, for monocular metric depth models. Z (feed-forward video 3D
  foundation models) joins later as one model family inside X. Y (geometric equivariance / trainable reliability head)
  is not a separate project; pure-rotation homographies may be added to X as an optional extra signal.
- **D-A29.2 (D1 deferred):** the deployment-level certificate D1 is deferred and its pre-check D1-0 is not run (user:
  label savings too small in absolute terms, |mean bias| <= eps lets signed errors cancel, the control-variate gain is
  a textbook result).
- **D-A29.3 (first stage, Q2 / Q3):** X0 = a 0-GPU, development-only pre-check, plan `docs/x0/x0_precheck_plan.md`
  (written before any X0 code; v2 after the user's review of 2026-12-17). Corridor: lateral |X| <= 1.5 m, forward Z 3-60 m, height above the road
  0.5-2.0 m (primary; 0.3-2.0 m is a sensitivity row, so that a 0.5 deg pitch error does not lift flat road into the
  corridor at 40 m). The four binding design points of the user (2026-12-17) are part of the plan: a signed contact
  signal; a road plane for d_contact that does not come from the model; a robust near distance inside the camera field
  of view, with the in-corridor / out-of-corridor split; the optical-expansion definition on the stored KITTI flow.
- **D-A29.4 (downloads, Q4):** no download now. KITTI raw tracklets and nuScenes are costed and requested only after
  X0 passes.
- **D-A29.5 (reading):** before the pilot plan after X0, 2611.13769 (From Depth to Safe Depth) and 2612.12332
  (scene-level conformal BEV detection) are read in full.
- **D-A29.6:** the thresholds of X0 can be changed by the user until the first X0 result exists; after a failure no
  rescue variants (D-A27.5).

Research-statement check (D-A19a): serves the core question. Sub-question 1 (when a distance used for a driving
decision is reliable), sub-question 2 (by distance, dataset, obstacle type and condition, where it is not), sub-question
3 (an asymmetric lower bound with a controlled violation rate, plus abstention). The output is a bound or a rejection,
not a corrected depth. Not off the main line.

## 2026-12-19: D-A30 direction after X0: decomposed trust certificate for feed-forward multi-view 3D FMs (Z-C + Z-B), joint pre-check Zp first (status: accepted, user 2026-12-19)

Basis: docs/x0/x0_precheck_results.md (X0-b failed, 3b7a896); docs/replanning_after_x0.md v2 and
docs/z/z_lit_notes.md (8a434bc); user decisions of 2026-12-18 / 2026-12-19. No audit paper (D-A27.5 stands).
- D-A30.1 (route, Q1): the main line is Z: for feed-forward multi-view 3D foundation models, structure (scale-free
  geometry and relative pose) and metric scale are monitored separately. Z-C: a cross-view feature monitor for
  structure failure with risk-controlled acceptance; Z-B: a window-level metric-scale certificate from an explicit
  external anchor (mounting height). A metric distance is accepted only if both pass. Z-A (region-level
  flow-based structure certificate) is descriptive only. Y is not pursued; Y0-0 is cancelled. The v1 idea
  "parallax-backing certificate" is withdrawn (parallax is up to scale; the frozen-frame difference is logically
  inverted; Z is not tied to the X0 corridor).
- D-A30.2 (model, Q5): Zp uses MapAnything Apache 2.0 (facebook/map-anything-apache, V1.1, model.safetensors
  SHA256 fa06c0fd...5201), whose training data (2509.13414v3 Table 1, six datasets) exclude KITTI, DDAD and
  nuScenes. pi3 is added only after Zp-C passes. DA3 metric / nested are not used for metric comparison on DDAD
  (DDAD and Waymo are in their training data).
- D-A30.3 (pre-check): Zp = development-only joint pre-check, plan docs/z/zp_plan.md v2, with the binding
  corrections of the user (2026-12-19). Zp-B: computed from all 8 frames of a window (median of per-frame road
  heights, the reference frame alone as an ablation), split into (a) dispersion after removing the dataset constant
  and (b) geometric bias against the LiDAR road height. Labels: KITTI structure from the official annotated depth
  (aligned (0, 0) with image_02), relative pose error as a co-equal primary label (DDAD T_world_cam is already the
  CAMERA_01 pose; KITTI OXTS -> IMU -> Velo -> rect cam2 chain unit-tested; translation direction only for
  ground-truth translation >= 2.0 m), absolute tolerances. Zp-C: two candidate monitors, a linear probe (M_probe) and
  a training-free cross-view cosine divergence (M_cos), each with an encoder-layer control (E_probe, E_cos);
  baselines negative native confidence, median log depth above the road, B2 image-statistics probe; pooled AUROC
  >= 0.70 and within-scene AUROC >= 0.60 when checkable; lambda chosen by pooled out-of-fold log-loss (DDAD 5-fold by
  scene, KITTI leave-one-drive-out); unstratified scene-block permutation and a scene-length confound probe; the
  scale token for Z-C3.
- D-A30.4 (resources, Q-a / Q-c / Q-d): approved by the user on 2026-12-19: environment mg-ff3d on E: (mg-repro and
  mg-fm unchanged), download of the MapAnything Apache weights (4.58 GiB) and of dinov2 hub code at a pinned commit,
  then code and dev-only GPU runs. Main row +K only; windows of 8 frames, stride 4, latest frame as reference.
- D-A30.5: Zp thresholds can be changed by the user until the first Zp result exists; after a failure no rescue
  variants (D-A27.5).
- D-A30.6 (closure, user 2026-12-20): Zp FAILS on both halves (docs/z/zp_results.md; seven clean runs at 1abdcfa /
  ed7849f, analysis outputs/20261220-010027_zp_analysis_dev). Zp-B (a): p90 dispersion 0.102 (DDAD) / 0.076 (KITTI)
  > 0.05; (b): geometric bias 0.039 / -0.023, |.| > 0.015. The 8-frame median anchor is not better than the reference
  frame alone (0.091 / 0.073): the residual is scene-level correlated bias, not independent per-frame noise. Zp-C:
  no monitor passes both directions for either label; no monitor beats the learned confidence for structure failure,
  the encoder control matches or beats the multi-view features for pose failure, scene-block permutation q95 is
  0.64-0.75. Per plan 2.6 and D-A27.5, Z is stopped: no other model, no threshold change, no added monitors. Next: a
  method-level retrospective toward CVPR 2028 before any new pre-check.

Research-statement check (D-A19a): serves the core question. Sub-question 1 (a metric distance is trustworthy
when both its structure and its scale are), sub-question 2 (operating boundaries of structure failure and of
scale failure, separately), sub-question 3 (acceptance / abstention with controlled error rates). The output is an
acceptance decision, not a corrected depth. Not off the main line.

## 2026-12-20: D-A31 direction after Zp: alpha' vs gamma, gamma-0a first on AV2 train (status: accepted, user 2026-12-20)

Basis: `docs/replanning_after_zp.md` v2.2 (method-level retrospective toward CVPR 2028; three walls; literature
2025-2026; routes). Decisions from the user's reviews of v1, v2 and v2.1 (2026-12-20):

- D-A31.1 (Q2, training): training / fine-tuning is allowed: frozen backbone with a light head or adapter, or LoRA,
  provided it fits the RTX 4070 12 GB.
- D-A31.2 (Q3, sensors): CLAUDE.md Section 6 is unchanged (vehicle speed stays evaluation-only / `odo_*`). Route beta
  (weak-sensor online certification) is dropped as a main line (PTC-Depth, CVPR 2026, and "certify vs correct"
  review risk). Route delta (k-scene deployment certification) is only a guarantee layer, never a project of its own.
- D-A31.3 (Q1 / Q4, main line): candidates narrowed to alpha' (decision-oriented reliability: lower bound on the
  nearest in-corridor obstacle distance, learned head + delta) and gamma (scale-free time-to-contact risk
  certification + delta). gamma-0a runs first:
  - AV2 Sensor **train** split only (700 logs). AV2 val is the reserved unseen test set: its annotations, poses,
    images and LiDAR are never downloaded, listed or viewed before a main line is chosen and pre-registered.
  - Stop rule: fewer than 200 train logs with an in-corridor event TTC < 3 s lasting >= 0.5 s -> gamma fails;
    TTC < 4 s and < 5 s are reported as descriptive rows.
  - gamma-0a fail -> switch to alpha' directly, reusing the downloaded AV2 train metadata.
  - gamma-0a pass -> gamma-0b is NOT started; the method novelty of gamma (replanning doc Section 3.2 Q-b) is first
    strengthened, then alpha' vs gamma is decided.
  - A short plan `docs/gamma/gamma0a_plan.md` is reviewed by the user before gamma-0a runs.
- D-A31.4 (Q4', boundary): alpha'-0 (frozen backbone + head trained with dense multi-rig supervision on a
  decision-level lower bound and a learned spatial aggregation, leave-one-rig-out) is not the forbidden "post-hoc
  frozen-feature probe / hand-crafted residual pre-check". Frozen backbone first; LoRA only after it works.
  alpha'-0 compares against conformal on d_hat under the same scene-level CRC calibration (main: target-domain
  k = 20 scenes, alpha = 0.10; k = 0 zero-shot as an auxiliary report), after a pre-check of the MapAnything
  single-view baseline on the existing KITTI / DDAD dev data.
- D-A31.5 (Q6, KITTI): if alpha'-0 is run, the 28 KITTI Eigen-test drives consumed by R2 may be used as development
  data. They are recorded as a retired test set: development only, never a final test.
- D-A31.6 (Q5a / Q5b, data): s5cmd 2.3.0 installed in its own environment `E:/venvs/tools-s5cmd` (mg-repro, mg-fm,
  mg-ff3d unchanged). Read-only `s5cmd ls` of AV2 train (replanning doc Appendix A). Approved download: for the
  700 AV2 train logs, `annotations.feather`, `city_SE3_egovehicle.feather`, `calibration/egovehicle_SE3_sensor.feather`
  and `calibration/intrinsics.feather`, 565,141,824 bytes in total, to `E:/research/datasets/av2_sensor_train_meta`
  (`configs/paths.yaml`, key `av2_sensor_train_meta`). No val / test, no images, no LiDAR. Large downloads
  (vKITTI2, AV2 images / LiDAR, nuScenes) are not approved until the main line is decided.

Research-statement check (D-A19a): serves the core question. Both candidates output an accept / alarm / abstain
decision for a decision-relevant quantity (obstacle-distance lower bound, time to contact) with a finite-sample
risk guarantee: sub-question 1 (reliability), sub-question 2 (operating boundaries: abstention regions) and
sub-question 3 (controlled error rates). Neither only reduces depth error. Not off the main line.

## 2026-12-20: D-A32 gamma-0a closed, route gamma closed, main line alpha' + delta (status: accepted, user 2026-12-20)

Basis: `docs/gamma/gamma0a_results.md`. Official run `outputs/20261220-160606_gamma0a_av2_train` (commit 62ee222,
clean), plan `docs/gamma/gamma0a_plan.md` v2.1, development log `docs/gamma/gamma0a_dev_log.md`.

- D-A32.1 (gamma-0a formal result): **pass** under the pre-registered rule: N_3 = 298 of 700 AV2 train logs have an
  in-corridor, visible, straight-driving (|yaw rate| < 5 deg/s) event with TTC < 3 s lasting >= 0.5 s (threshold
  200). N_4 = 404, N_5 = 470; every sensitivity row has N_3 >= 260 (all_frames 343). V1 passed; ground height
  z_g = -0.352 m (measured-value rule).
- D-A32.2 (exploratory annotation, post hoc; thresholds chosen after the result, so it does not change D-A32.1):
  `scripts/diag_gamma0a_events.py`. 45.5 % of the 552 primary 3 s events are oncoming vehicles (relative heading
  > 150 deg); the median lateral offset of the object centre is 2.0 m, i.e. most events are adjacent-lane or
  kerbside objects grazing the +-1.5 m corridor. In-lane, non-oncoming events remain in only 72 / 700 logs
  (|y_E| < 1.5 m) or 38 / 700 (|y_E| < 1.0 m); projected to the 150 AV2 val logs, about 8-15 logs, too few for a
  non-degenerate scene-level CRC at alpha = 0.05 (at least 19 effective scenes and a very small empirical risk).
- D-A32.3 (route gamma closed): with D-A32.2 and the weak method novelty of gamma on Q-b (replanning doc
  Section 3.2), gamma-0a is not re-run as v3, gamma-0b is not started, and route gamma is closed.
- D-A32.4 (main line): **alpha' + delta** is the CVPR 2028 main line. The downloaded AV2 train metadata (0.53 GiB,
  D-A31.6) is kept for reuse by alpha'.
- D-A32.5 (next steps, no new download): (a) the zero-download pre-check of D-A31.4: a short plan, reviewed by the
  user before any code or GPU run, for MapAnything Apache single-view on the existing KITTI dev and DDAD dev data,
  reusing the X0 evaluation code: X0-a dangerous over-estimation rate, the direct scene-level conformal baseline on
  d_hat (alpha = 0.10, k = 20 and alpha = 0.05, k = 40) and B_raw, each for corridor half-width 1.5 m and 1.0 m
  (the latter matching the ego vehicle's width, after the grazing lesson of D-A32.2); the result fixes the alpha'
  backbone and the corridor's primary setting; (b) full-text reading of the three closest competitors (Trust3R
  2605.19539, Better than Average 2603.29941, Scene-Level Conformal BEV 2612.12332) into
  `docs/alpha/alpha_lit_notes.md`. Large downloads (vKITTI2, AV2 images / LiDAR) wait until the pre-check and the
  alpha'-0 plan are reviewed.

Research-statement check (D-A19a): serves the core question. Closing gamma is a reliability-of-evidence decision:
its data cannot support the guarantee it would claim (sub-question 3, verifiable rules). alpha' + delta outputs an
obstacle-distance lower bound with a scene-level risk guarantee and abstention (sub-questions 1-3). It does not only
reduce depth error. Not off the main line.

## 2026-12-21: D-A33 alpha' pre-check closed: corridor half-width 1.0 m, backbone MapAnything Apache single view (status: accepted, user 2026-12-21)

Basis: `docs/alpha/alpha_precheck_results.md` (final). Plan `docs/alpha/alpha_precheck_plan.md` v2, config
`configs/experiments/alpha_pre_v1.yaml`, development log `docs/alpha/alpha_dev_log.md`. Official runs at commit
e408af4 (clean): `outputs/20261220-170325_alpha_pre_infer_ddad`, `outputs/20261220-172149_alpha_pre_infer_kitti`,
`outputs/20261220-175543_alpha_pre_signals_ddad`, `outputs/20261220-213503_alpha_pre_signals_kitti`,
`outputs/20261221-033450_alpha_pre_eval`. Data: DDAD dev 75 scenes (6,350 frames); KITTI 7 dev drives and the 28
retired Eigen-test drives (D-A31.5), 22,087 frames.

- D-A33.1 (smoke scale stop released): the smoke check H_cal / c_F1 of MapAnything single view was 1.447 on DDAD
  (outside [0.8, 1.25]) and 0.973 on KITTI. The user released the stop: single-view mode outputs metric scale, and
  the DDAD value matches the DDAD scale bias of the Zp 8-view windows (exp(0.345) = 1.412).
- D-A33.2 (mechanical decision, plan Section 5): the alpha' corridor's primary half-width is **1.0 m** (1.5 m is a
  sensitivity row): at 1.0 m DDAD has 120 dangerous frames from 15 scenes and a pool of 61 scenes, KITTI 5,302 from
  33 drives and a pool of 33. The alpha' backbone is **MapAnything Apache, single view, +K**: dangerous
  over-estimation rate at 1.0 m (log(d_hat/d*) > 0.10, misses counted) 3.9 % on DDAD, 48.8 % on KITTI (>= 10 % on
  at least one dataset). Step 3 (switch recheck) not triggered.
- D-A33.3 (scale bias, descriptive): MapAnything's distance bias is dataset-level and of opposite sign (median
  log(d_hat/d*) -0.323 on DDAD, +0.088 on KITTI; median H_cal / c_F1 1.369 / 0.933). On DDAD it causes a 33.4 %
  phantom-obstacle rate on frames whose GT corridor is empty.
- D-A33.4 (baseline numbers for alpha'-0, direct scene-level CRC on d_safe = d_hat exp(-q), q >= 0, standard
  selective risk, misses always loss 1; 1.0 m, alpha = 0.10, k = 20, 200 splits, no rejection):
  - KITTI: **63.5 %** of the splits infeasible; on feasible splits held-out risk 0.112 (> alpha) and median
    log(d*/d_safe) 0.68 on accepted obstacle frames.
  - DDAD: **21.5 %** infeasible; held-out risk 0.074, conservativeness 1.01. At alpha = 0.05, k = 40: 65.0 %
    infeasible.
  - Cause: missed obstacles (FM corridor empty, GT obstacle within 40 m) have loss 1 for every q and cannot be
    rejected, so the loss cannot be driven below alpha (12 of 33 KITTI drives and 8 of 61 DDAD scenes have a missed
    share above the 5.5 % the bound allows). The CRC precondition fails; feasible-split results are not a guarantee.
  - B_raw = log d_hat within-scene AUROC: 0.537 on KITTI, 0.836 on DDAD (10 scenes, 82 positives).
- D-A33.5 (next step): draft `docs/alpha/alpha0_plan.md` v1 for the user's review, with no code, GPU run or new
  download before approval. Required design points (user 2026-12-21): a continuous corridor free-space lower bound
  defined on every frame plus a learned abstention head, built so that the risk can be driven to 0 by the
  calibration parameter (inf over lambda of L_s(lambda) = 0) with misses counted; free-space usability metrics on
  GT-empty frames; four baselines under the same protocol (raw d_hat, road-height-corrected d_hat, a
  2612.12332-style adaptive scale, a BtA-style conf aggregation as abstention); an explicit data, memory and download
  list. AV2 val and nuScenes are not touched.

Research-statement check (D-A19a): serves the core question. The pre-check fixes the backbone and the decision
quantity of alpha' and shows that a guarantee on the raw FM output is not even feasible when missed obstacles count
(sub-question 1, reliability; sub-question 3, verifiable guarantees). Not off the main line.


## 2026-12-21: D-A34 alpha'-0 plan v2.1 final, CLAUDE.md training-label rule, step-2 download approved (status: accepted, user 2026-12-21)

- D-A34.1 (CLAUDE.md, section 6): added one rule for supervised training. Labels for a learned head may come from
  LiDAR or dense synthetic depth of the training rigs only, through a separate evaluation-side label entry point.
  Labels of the held-out rig are used only for its k calibration scenes and for evaluation. Method-side inference
  entry points stay under the GT guard; the training entry point is listed separately in the manifest. This makes
  the wording match D-A31.4 (dense multi-rig supervision).
- D-A34.2 (plan): `docs/alpha/alpha0_plan.md` v2.1 is final. Main points:
  - lower bound d_safe = min(40 m, exp(q50 - lambda * u)), u = softplus(q50 - q10) + 0.01, defined on every frame,
    so inf over lambda of the scene loss is 0 and the CRC precondition holds by construction;
  - head: frozen MapAnything single-view tokens with 6 queries plus a high-resolution corridor summary (d_hat_road,
    empty flag, depth profiles of the main corridor and both 1.0-2.0 m buffer bands, log(H_cal / c_F1));
  - abstention head r_hat trained on 2-fold out-of-fold targets, using only model-invariant inputs (q50, q10, u,
    occupancy profile, branch-B summary, pooled frozen tokens), never the main head's hidden vector; the 15 %
    validation scenes are used only for early stopping and hyper-parameters;
  - baselines (i) raw, (i-b) raw + empty-corridor patch, (ii) road-height corrected, (iii) one-sided GBDT adaptive
    scale with u_GBDT as its abstention score, (iv) QFR / EDS conf abstention;
  - empty-road usability (rejected frames count as d_safe = 0; median d_safe on GT-empty frames, false alarm
    d_safe < 20 m, 10 m sensitivity);
  - decision A1a (CRC risk <= 0.12), A1b ((beta, alpha) SSR >= 0.85), A2 and A3 per baseline, A4 (r = 10 %, r_hat
    against QFR / EDS, u and q50; gates only the abstention contribution); leave-one-rig-out over KITTI, DDAD and
    AV2, vKITTI2 for training only and never when KITTI is the target;
  - KITTI and DDAD reuse the D-A33 F1 planes and h_ratio instead of re-running LMedS.
- D-A34.3 (data): step 1 done (vKITTI2 textgt, AV2 train 100-log city-stratified sample, seed 20261208; record
  `docs/alpha/alpha0_data_check.md`). Step 2 approved once: `vkitti_2.0.3_rgb.tar`, `vkitti_2.0.3_depth.tar` (keep
  the tars; unpack Camera_0 clone / fog / rain only) and the `ring_front_center` and `lidar` files of the 100 sampled
  AV2 train logs; 41,077,803,466 bytes in total. AV2 val / test and nuScenes stay untouched.
- D-A34.4 (next): code and unit tests, then all smoke checks of plan section 6.3, then the code diff and smoke
  results go to the user before the full cache and training.

Research-statement check (D-A19a): serves the core question. alpha'-0 asks whether a learned, everywhere-defined
free-space lower bound with abstention gives a finite-sample scene-level guarantee when missed obstacles count
(sub-question 1, reliability; sub-question 2, the abstention region as an operating boundary; sub-question 3,
verifiable guarantees). Not off the main line.

## 2026-12-24: D-A35 alpha'-0 closed: FAIL, no rescue, direction review next (status: accepted, user 2026-12-24)

- D-A35.1 (verdict): the pre-registered alpha'-0 run (737e1c7, clean; `docs/alpha/alpha0_results.md`) is accepted as
  **FAIL**. On all three target rigs (KITTI, DDAD, AV2) A1a and A1b hold (CRC risk 0.057-0.062, SSR 0.907-0.917), A2
  and A3 fail. A4 passes on 0 of 3 rigs, so the learned abstention score is not a contribution.
- D-A35.2 (no rescue): thresholds, rules and frozen numbers stay as they are; no rescue variant is run (plan 6.1,
  D-A27.5). alpha'-0 is closed.
- D-A35.3 (what the run supports): the guarantee comes from the scene-level calibration, not from the learned head;
  the one-parameter baselines meet it too. The road-height correction (ii) with one lambda is tighter than the head on
  DDAD and AV2 (0.506 / 0.430 against 0.576 / 0.496).
- D-A35.4 (post-hoc diagnostics, exploratory; results Section 6.1, `outputs/20261224-012139_alpha0_closeout_diag`):
  - u = softplus(q50 - q10) + 0.01 is nearly constant because softplus(0) = ln 2, so the plan 1.2 statement
    "lambda = 1 is about the q10 bound" is wrong. Replacing u by max(q50 - q10, 0.01) on the stored predictions gives
    0.583 / 0.618 / 0.429 against 0.504 / 0.506 / 0.430 for (ii): worse on KITTI and DDAD, equal on AV2. The formula
    is a real defect but not the only cause.
  - q50 regressed from scratch brings back rig-level biases (+0.20 / -0.21 / +0.15) that (ii) had reduced to within
    0.025, with a wider right tail.
  - These findings do not justify an alpha'-1 rerun by themselves.
- D-A35.5 (next): a zero-GPU ceiling decomposition of (ii) on the existing tables (exploratory), then
  `docs/alpha/replanning_after_alpha0.md`. No training code, no GPU run and no new data before the user approves that
  document. AV2 val / test and nuScenes stay untouched. The target stays a CVPR-level method paper, not an audit or
  negative-result paper (D-A27.5).

Research-statement check (D-A19a): closing serves the core question. The run answers part of sub-question 1
(reliability) and sub-question 3 (verifiable guarantees): a finite-sample scene-level guarantee with missed obstacles
counted is attainable, but the learned head does not make it more useful than road-height correction with one
calibrated scalar. Sub-question 2 (operating boundary by abstention) is not supported by r_hat. The ceiling
decomposition asks whether the bound can still become useful, not only whether error can be reduced. Not off the main
line.

## 2026-12-24: D-A36 single-frame alpha' closed, five experiment constraints adopted, direction H rejected, next: 2D certifiable free space (status: accepted, user 2026-12-24)

Basis: `docs/alpha/replanning_after_alpha0.md` v2 and its post-hoc diagnostics (exploratory; clean re-runs at 215cf15
`outputs/20261224-121705_alpha0_ceiling_diag`, `outputs/20261224-121715_alpha0_local_diag`,
`outputs/20261224-122859_alpha0_attribution_diag`, `outputs/20261224-122918_alpha0_scene_sheets`; result files
byte-identical to the preliminary runs `20261224-015542`, `-015806`, `-020940`, `-015838`).

- D-A36.1 (closed): the single-frame 1.0 m corridor lower bound (alpha') is closed as a direction. Without the
  scenes with suspect GT, removing the scene scale shift and all misses by oracle lowers the CRC conservativeness of
  (ii) road by 0.248 / 0.007 / 0.144 (KITTI / DDAD / AV2). DDAD has no room left, and the rest comes mainly from
  misses. The corridor edge (half-width 1.0 -> 0.8 m) explains 58 % / 18 of 19 frames / 42 % of the remaining
  violations. The verdict of alpha'-0 (D-A35) is unchanged.
- D-A36.2 (constraints): the five rules of replanning Section 4 are adopted and bind every experiment from the next
  pre-check on: (1) a LiDAR near-obstacle rule robust to rain, fog and floating returns, fixed before any method
  residual is seen; (2) a minimum number of obstacle frames per scene, fixed in advance; (3) every k = 20 result
  also reports the limit without the finite-sample correction; (4) a straight hard-edged corridor is no longer the
  only decision quantity; (5) (ii) road is the baseline from day one.
- D-A36.3 (rejected): direction H (hindsight self-calibration) and its pre-check H0 are not started. Reasons:
  - the stored persistence table already puts H0's loose upper limit (violating frames with a good, closer
    detection within 3 s; object identity not checked) at 49.6 % / 26.3 % / 75.6 %, below the proposed 60 % bar on
    two of three rigs; v1 of the document showed only the missed-frame rows (59.4 % / 35.3 % / 64.8 %; corrected
    2026-12-24: DDAD was given as 61.8 %, a window of 30 frames read as 3 s, but 36 of its 75 scenes are 1 Hz; the
    violating-frame row is the same with true time windows);
  - on DDAD without the suspect scenes, calibration with no finite-sample cost gains only 0.044 (0.175 -> 0.131),
    and the k = 20 penalty is artificial for calibration per vehicle model;
  - driving on does not prove that a moving lead vehicle was absent, a rigid ego pose does not transfer moving
    objects, the same model repeats its own blind spots, and monocular odometry without OXTS / CAN takes its metric
    scale from H_cal / c_F1 again (shared scale bias);
  - H0 would still use the 1.0 m hard corridor (against constraint 4), and "risk <= 0.15" is weaker than no
    target-rig calibration at all (k = 0 (ii) road, CRC: risk 0.131 / 0.043 / 0.051).
- D-A36.4 (next, zero GPU): candidate A, certifiable 2D free space in polar / BEV form with three states (certifiably
  free, occupied, undecidable). Two documents for the user's review before any implementation:
  `docs/m/m_lit_notes.md` (full-text reading of alpha-OCC, functional conformal distance fields / FCP-MPC, Perceive
  with Confidence 2403.08185, CoSMO 2610.18321, UnsDrive 2608.09098, and an explicit answer on whether a method gap
  exists) and `docs/m/m0_plan.md` (a CPU-only ceiling pre-check M0 on the cached three-rig data, with the 2D version
  of (ii) road as the baseline and pass / stop thresholds written down before any result). No application code, no GPU
  run and no new data before the user approves the plan. If M0 misses its thresholds, the candidate stops without a
  rescue variant. AV2 val / test and nuScenes stay untouched. The target stays a CVPR-level method paper (D-A27.5).

Research-statement check (D-A19a): serves the core question. Closing alpha' and rejecting H are decisions about
evidence: the remaining room is too small or cannot be measured as proposed (sub-question 1, reliability). Candidate A
asks where a monocular system may declare space free, with a stated risk (sub-questions 1 and 3), and which regions it
must declare undecidable, separating what is geometrically hidden from what the model does not know (sub-question 2,
operational boundaries). It does not aim at lower depth error by itself. Not off the main line. Whether a method gap
exists is open until the literature notes and M0 are reviewed.

## 2026-12-25: D-A37 M0 closed: mechanical stop, no rescue (status: accepted, user 2026-12-25)

Basis: `docs/m/m0_plan.md` v2, `docs/m/m0_preregistration.md` (frozen at aeb075d), `docs/m/m0_results.md` (06d541e),
evaluation run `outputs/20261224-234535_m0_eval`. All data are development data (KITTI 35, DDAD 75, AV2 train 100
scenes in the pool). Triples below are KITTI / DDAD / AV2; row (ii) is the zero-parameter road-scale baseline.

- D-A37.1 (closed): M0, the CPU-only ceiling pre-check of candidate A (D-A36.4), is closed with the pre-registered
  verdict **stop**. As D-A36.4 and D-A27.5 fixed in advance, candidate A in the form tested here stops too: no second
  probe, no other rejection rule or budget, no new threshold. The user checked the seven run directories,
  `decision.json` and the results document (2026-12-24).
- D-A37.2 (M0-a, labels):
  - The first blind review of 120 clusters FAILED: 49 of 60 rejected clusters were real obstacles (81.7 %, limit
    20 %); 1 of 60 kept ones was false. The one rule change allowed by the plan was used: reject a cluster only if F3
    finds no return in the neighbouring sweeps and nothing lies at its foot; F1 and F2 became diagnostics.
  - The second review PASSED: 0 of 60 rejected were real, 2 of 60 kept were false (3.3 %, limit 5 %).
  - Limits of the rule: it removes only temporally isolated floating returns (0.02 / 0.03 / 0.10 % of the bins). It
    does not stop persistent rain or spray, and it does nothing in the 36 DDAD scenes at 1 Hz. The rejected clusters
    are 1-3 isolated points, so the second review was hardly blind for them. The 4 suspicious scenes stayed in the
    primary analysis; without them the verdict is the same.
- D-A37.3 (M0-b, verdict): one serial run on the clean commit aeb075d, no re-run, no change.

  | Gate | Threshold | KITTI | DDAD | AV2 | Result |
  |---|---|---|---|---|---|
  | V1, V2 | pool >= 30; 630 frames bitwise equal | 35; 105 | 75; 225 | 100; 300 | pass |
  | G1 oracle gain in U_area | >= 0.10 in 2 rigs, third >= 0.03 | 0.169 | 0.141 | 0.189 | pass |
  | G2 radial + missed share | >= 50 % in 2 rigs | 86.4 % | 68.6 % | 69.6 % | pass |
  | G3 error of the geometry rule | >= 10 % in 2 rigs | 8.9 % | 8.5 % | 9.3 % | **fail** |
  | G3 reduction by probe T | >= 20 % in 2 rigs | -12.1 % | -46.8 % | -12.5 % | **fail** |
  | G4 gain of probe T in U_area | >= 0.03, 95 % lower limit > 0, in 2 rigs | -0.016 | -0.040 | -0.014 | **fail** |
  | G4 95 % interval | lambda re-calibrated per resample | [-0.033, -0.003] | [-0.053, -0.023] | [-0.022, -0.001] | |

  G5 was not reached: no rig passed G4 (`decision.json` stores it as false).
- D-A37.4 (verified facts carried forward):
  - **Room exists, but this probe does not find it.** With true labels, rejecting 10 % of the bins gains 0.14-0.19 of
    U_area. On an unseen rig, probe T is worse than no rejection on all three rigs. Its lambda falls only from
    0.313 / 0.230 / 0.272 to 0.278 / 0.201 / 0.218 (oracle: 0.126 / 0.083 / 0.073), which does not pay for the
    rejected area. G1 measures perfect identification, not what can be learned.
  - **Tokens add a little to geometry, not enough.** T is above G by 0.021 / 0.008 / 0.024, and both are below (ii).
  - **Rejecting single bins breaks paths.** The share of obstacle-free paths declared clear to 20 m (`clear_20m`) falls
    from 0.812 / 0.852 / 0.827 for (ii) to 0.195 / 0.227 / 0.199 for T, and to 0.324 / 0.306 / 0.179 even for the
    oracle. U_area does not show this. Descriptive, not a gate.
  - **The two kinds of unknown are not a separate problem here.** Where the predicted range is accurate (within 10 %,
    or no obstacle on both sides), pure geometry already has a balanced error of only 1.3 / 1.8 / 1.2 %, and probe T
    raises it to 4.9 / 7.5 / 5.7 %. The error sits in the inaccurate bins (22.2 / 23.7 / 24.3 %), where T lowers it by
    15.2 % and 19.0 % on KITTI and AV2 and not on DDAD. In part this follows from the definition of "occluded" as
    everything beyond r* + 1 m (plan 5.4).
  - **What the violations are.** Radial depth error and misses: 48.1 + 38.3 / 37.9 + 30.7 / 19.4 + 50.1 % (by L_seg
    weight); the road plane: 9.2 / 26.7 / 28.7 %; occlusion about 0.2 % or less.
  - **Calibration cost.** k = 20 CRC costs row (ii) 0.171 / 0.172 / 0.167 of U_area. With lambda from the two other
    rigs (k = 0) its loss is 0.129 / 0.076 / 0.099: above the 0.10 target on KITTI.
- D-A37.5 (scope): the result covers cached features of one frozen backbone, logistic-regression probes and a fixed
  10 % rejection of single bins. It does not show that a stronger model cannot learn the signal, and this is not a
  reason to continue. The interval leaves out two sources of variation: rejected bins are not re-selected and probes
  are not re-trained.
- D-A37.6 (state): no plan, code, GPU run or download for a new direction starts before a separate decision of the
  user. AV2 val / test and nuScenes stay untouched. The constraints of D-A36.2 stay in force. The target stays a
  CVPR-level method paper (D-A27.5).

Research-statement check (D-A19a): serves the core question. M0 asked where a monocular system may declare space free at
a stated risk (sub-questions 1 and 3) and whether it can tell hidden space from what the model does not know
(sub-question 2). The answer for this form is negative: the errors that matter are depth errors in visible regions, and
the tested signals do not identify them on an unseen rig well enough to pay for the rejection. Not off the main line.

## 2026-12-26: D-A38 motion0: distance of far static objects from the car's own motion, ceiling experiment (status: accepted, user 2026-12-26)

Basis: the user's task file `motion0_prompt.md` (project thread, 2026-12-26); plan `docs/motion/motion0_plan.md`. This number
covers `motion0` only. A candidate direction on adapting to a new camera rig was called "D-A38" in an earlier project
thread; it was never recorded or started and has nothing to do with this entry.

- D-A38.1 (scope): one experiment on the DDAD development scenes. It asks whether the path driven in the last 3 s can
  bring the distance error of static objects at 80-200 m below half of the single-image error. The restriction of
  D-A37.6 (no plan, no code, no GPU run) is lifted for this experiment only; the rest of D-A37.6 stays. The 50 DDAD test
  scenes, AV2 val / test and nuScenes stay untouched; no download, training, environment change or deletion; at most
  2 GPU hours.
- D-A38.2 (why this is not the ninth small pre-check): `docs/replanning_after_zp.md` forbids geometric residuals or
  feature probes on frozen models. The main result here uses neither the features nor the residuals of a frozen model;
  the foundation model is only the control row.
- D-A38.3 (constraints kept): D-A36.2 rule 2 (minimum count per scene fixed in advance: 20 cells) and rule 5 (the (ii)
  road scale is the baseline from day one: row A). D-A27.5: if the gate fails the line stops, with no other threshold
  and no added variant.
- D-A38.4 (verdict rule, fixed in advance): pass needs all of R <= 0.50, upper 95 % limit of R < 0.70 and coverage
  >= 50 % on the 31 evaluation scenes; otherwise stop; "no conclusion" if one of the checks 1-5 of the task fails. A pass
  shows only that the ceiling is high enough: it allows a written plan for the next step, not code. The rows of B use the
  dataset translation and are therefore named `oracle_*`.
- D-A38.5 (stop point 1, user 2026-12-26): accepted. Static-label review: 1 of 20 "static" cells is a mislabelled truck,
  the rule is not changed. The rows by distance from the driving direction stay as descriptive rows outside the verdict.
  Frozen in `docs/motion/motion0_preregistration.md`; one final run on the 31 evaluation scenes follows.
- D-A38.6 (closing, status: accepted, user 2026-12-26): one final run on the clean commit b9c6150, no re-run, no
  change (`outputs/20261226-022403_motion0_eval_evaluation`, `docs/motion/motion0_results.md`). Verdict **pass** (not claimed for the driving direction itself):
  R = 0.383 (3.57 % against 9.30 %), 95 % interval 0.280-0.531, coverage 86.8 %; checks 1-5 passed.
  - It shows a high enough ceiling, not a method and not a contribution: B uses the true travelled distance, and the
    cells are chosen with LiDAR.
  - It is not claimed for the driving direction itself. The group within 4 m of the optical axis is halved (0.39), but
    the camera looks about 3 deg left of the driving direction; within 4 m of the driving direction the ratio is 0.81
    (descriptive, raised mainly by one scene).
  - The gain is smallest after short travel (< 20 m in 3 s: ratio 0.49). 25 of 27 scenes improve, 20 are halved.
  - Next, only as a written plan: C (everything estimated from the images) and D (existing multi-view models). Code
    needs a separate approval.

Research-statement check (D-A19a): **off the main line (偏离主线)**, because the experiment by itself is about lower error.
It is still worth doing because it measures from which distance, after how much travel and how far off the driving
direction the distance from motion is more reliable than the one from a single image (sub-question 2, operational
boundaries).

## 2026-12-26: D-A39 motion1: far static distance with everything from the images (C) and with multi-view models (D) (status: accepted)

Basis: D-A38.6 and the user's review of `docs/motion/motion1_plan.md` v1 (project thread, 2026-12-26); plan v2 is the
reference.

- D-A39.1 (scope): D-A38.6 allowed a plan only. The user allows code, unit tests and runs on the 8 tuning scenes up to
  stop point 1. The 31 evaluation scenes are run once, after a separate freeze commit. The 50 DDAD test scenes, AV2 val /
  test and nuScenes stay untouched; no training and no environment change; at most 2 GPU hours (report at 1.5).
- D-A39.2 (one physical constant): the mounting height is `h_eff = alpha * h_calib` with alpha = 0.9648, the median over
  the 8 tuning scenes of the scene median of LiDAR road-plane height over calibrated height
  (`outputs/20261213-153712_oracle_ddad_height_check`). S1, S2, `A_corr` and the D rows share it. No separate bias per
  source and no fit of log(f1/s*). `C_nobias` (alpha = 1) is always reported.
- D-A39.3 (two denominators, decided at stop point 1): every main row gets a level from R = row error / `A_corr` error and
  one from R = row error / raw A error, on the same cells; the verdict is the lower (stricter) of the two. `A_corr` is
  the single-image depth with the same 3 s median of f1_s and the same h_eff. Reason: on the tuning scenes `A_corr` is
  worse than A at 80-200 m (13.26 % against 10.40 %), so `A_corr` alone would make the test easier. `C_nobias` / A is
  reported beside it and does not enter the verdict. The early stop of D-A39.4 stays on `A_corr`.
- D-A39.4 (levels): pass R <= 0.50, upper 95 % limit < 0.70, coverage >= 50 %; partly effective R <= 0.67, upper < 0.85,
  coverage >= 50 % (reported only, no automatic next step); otherwise stop. C does not enter the final evaluation if its
  tuning ratio to `A_corr` is above 0.60: tuning scenes were about 0.08-0.10 more optimistic than evaluation scenes in
  motion0.
- D-A39.5 (cross-check of S1 and S2): |ln(S1 / S2)| <= 0.10 at the farthest image of the row, for all three tuning
  settings (S1, S2, geometric mean) alike. A window whose S1 or S2 fails has no output. `C_no_check` measures what the
  check gains and costs.
- D-A39.6 (models): MapAnything Apache (D1) and pi3 (D2, download approved, `docs/weights.md`). D2 is dropped without a
  replacement if the trial on 2 tuning scenes needs more than 11 GB or more than 5 s per window.
- D-A39.7 (limits of the claim): second use of the 31 evaluation scenes; no claim for the driving direction in this round
  whatever the result; the scale source of C (known camera height) is an old idea and not a contribution.
- D-A39.8 (stop point 1, 2026-12-26): code, plan v2, dev log and tuning results accepted by the user. S2 (road plane) is
  the length source. Configuration, code and pre-registration are frozen with the commit of this entry; the single
  final run follows in the order C, MapAnything, pi3, evaluation. Pause and report above 1.5 GPU hours.
- D-A39.9 (result, accepted by the user 2026-12-26; motion1 is closed): single final run at c6b7ff8, **stop** for all three main
  rows. C_3s: ratio 0.445 [0.343, 0.570] to `A_corr` and 0.546 [0.401, 0.735] to A, but coverage 48.2 % (mean over
  scenes) is below 50 %. D_3s: MapAnything 2.065 and pi3 1.196 to A. Both models are significantly worse than C on the
  common cells, so the sentence "ready-made models are better" does not apply. By the frozen rule the line is closed
  without a rescue. `C_2s` (coverage 50.7 %) is a parallel row and is not promoted. `docs/motion/motion1_results.md`.

Research-statement check (D-A19a): **off the main line (偏离主线)**, because it is mainly about lower error. It is still
worth doing because it decides whether the ceiling of D-A38 survives without the true travelled distance. The S1 / S2
cross-check touches sub-question 1 (reliability) and is descriptive.
