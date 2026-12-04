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
