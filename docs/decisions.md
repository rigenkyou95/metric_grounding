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
