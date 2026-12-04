# Depth Pro (vendored, pinned)

- Upstream: https://github.com/apple/ml-depth-pro
- Commit: `9e65e4dbe9568d23c546fcec53302b10445e109e` (2026-09-11).
- Extracted with `git archive <commit> src/depth_pro LICENSE` (exact upstream blobs, LF).
- License: Apple sample code license (`LICENSE`); research use.
- Weights: Hugging Face `apple/DepthPro` at revision
  `ccd1350a774eb2248bcdfb3be430e38f1d3087ef` (`depth_pro.pt`, the same file as the official
  `get_pretrained_models.sh` download).
- Do not edit. Wrapper: `src/metric_grounding/models/fm_depth_pro.py`.
