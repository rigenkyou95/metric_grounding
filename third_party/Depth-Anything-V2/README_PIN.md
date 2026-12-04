# Depth-Anything-V2 (vendored, pinned)

- Upstream: https://github.com/DepthAnything/Depth-Anything-V2
- Commit: `e5a2732d3ea2cddc081d7bfd708fc0bf09f812f1` (the legacy submodule
  `highway_perception_v2/third_party/depth_anything_v2`, clean at that commit).
- Extracted with `git archive e5a2732 depth_anything_v2 LICENSE` (exact upstream blobs);
  nothing else from the upstream repository is included.
- License: Apache License 2.0 (`LICENSE`). The Small (vits) weights are Apache 2.0 as well.
- Do not edit these files. Wrapper: `src/metric_grounding/models/depth_anything_v2.py`.
- xformers is not installed in `mg-repro` (nor in the legacy venv), so the plain attention
  path is used.
