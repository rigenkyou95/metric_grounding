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
