# SEA-RAFT (vendored, pinned)

- Upstream: https://github.com/princeton-vl/SEA-RAFT
- Commit: `9137517ba24e628442aec097d3afe71d03503b75` (2026-03-26, README update; the model
  code is unchanged since the 2024 release). Full clone for verification:
  `upstream_clones.SEA-RAFT` in `configs/paths.yaml`.
- Extracted with
  `git archive 9137517 LICENSE core/__init__.py core/corr.py core/extractor.py core/layer.py
  core/raft.py core/update.py core/utils/__init__.py core/utils/utils.py
  config/eval/kitti-M.json config/train/Tartan-C-T432x960-M.json
  config/train/Tartan-C-T-TSKH-kitti432x960-M.json` (exact upstream blobs). Training, dataset,
  evaluation and visualisation code is not included.
- License: BSD 3-Clause (`LICENSE`); the Hugging Face weights are BSD-3-Clause as well.
- Weights (decision D-A2; `scripts/download_sea_raft_weights.sh`, hashes in `docs/weights.md`):
  - primary `MemorySlices/Tartan-C-T432x960-M` @ `0ab5da9a`: TartanAir (rigid-motion
    pre-training) -> FlyingChairs -> FlyingThings3D. No KITTI image in training.
  - secondary row only `MemorySlices/Tartan-C-T-TSKH-kitti432x960-M` @ `695dd393`: the
    above + Things/Sintel/KITTI-2015/HD1K mixture, then KITTI-2015 fine-tuning.
- Inference settings: `config/eval/kitti-M.json` (the upstream KITTI evaluation config of the
  M model: `iters` 4, `scale` 0, i.e. native resolution; architecture keys identical to the
  training config of both checkpoints).
- Do not edit these files. Wrapper: `src/metric_grounding/flow/sea_raft.py`. The wrapper
  constructs the network with `init_weight=False` for the two ResNet feature encoders (upstream
  passes `True`, which downloads torchvision ImageNet ResNet-34 weights at construction time),
  then loads the checkpoint and checks that every parameter and buffer comes from the
  checkpoint and the construction-time initialisation has no effect on the output.
