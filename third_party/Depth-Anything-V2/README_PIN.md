# Depth-Anything-V2 (vendored, pinned)

- Upstream: https://github.com/DepthAnything/Depth-Anything-V2
- Commit: `e5a2732d3ea2cddc081d7bfd708fc0bf09f812f1` (the legacy submodule
  `highway_perception_v2/third_party/depth_anything_v2`, clean at that commit).
- Extracted with `git archive e5a2732 depth_anything_v2 LICENSE` (exact upstream blobs);
  `metric_depth/depth_anything_v2` was added in E1 (below); nothing else is included.
- License: Apache License 2.0 (`LICENSE`). The Small (vits) weights are Apache 2.0 as well.
- Do not edit these files. Wrapper: `src/metric_grounding/models/depth_anything_v2.py`.
- xformers is not installed in `mg-repro` (nor in the legacy venv), so the plain attention
  path is used.
- `metric_depth/depth_anything_v2/` (the metric-depth model, `max_depth` head) is extracted
  from the same commit with `git archive e5a2732 metric_depth/depth_anything_v2`.
  Weights: Hugging Face `depth-anything/Depth-Anything-V2-Metric-VKITTI-{Small,Base,Large}`
  (revisions in `scripts/download_e1_weights.sh`). Wrapper: `src/metric_grounding/models/fm_dav2_metric.py`.
