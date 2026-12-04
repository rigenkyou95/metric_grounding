# UniDepth (vendored, pinned)

- Upstream: https://github.com/lpiccinelli-eth/UniDepth
- Commit: `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` (2025-05-18); same commit as the legacy
  UniDepthV2 baseline (`unidepthv2_baseline_verified/official_source_hashes.json`).
- Extracted with `git archive <commit> unidepth LICENSE` (exact upstream blobs, LF).
- License: CC BY-NC 4.0 (`LICENSE`); research use only.
- Weights: Hugging Face `lpiccinelli/unidepth-v2-vitl14` at revision
  `52b349b514bd8b47642f67ac78cb7b5dc5c51dd9` (`scripts/download_e1_weights.sh`).
- Do not edit. Wrapper: `src/metric_grounding/models/fm_unidepth.py`.
