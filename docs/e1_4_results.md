# E1-4 results: H1 / H1b headroom on the KITTI Eigen test split (697 frames)

Status: **verified, official record at e38bf6e** (2026-12-08). The numbers below were first
produced on a dirty tree (2026-12-04, run paths in the table) and re-run on the clean commit
e38bf6e: all predictions bitwise identical (697/697 frames per run), all summary values and the
diagnostic identical (max abs diff 0). Official clean runs: record
`outputs/clean_runs_e38bf6e.txt`; headroom `outputs/20261208-095448_clean_e1_headroom_full`;
diagnostic `outputs/20261208-100515_clean_diag_intrinsics_effect`.
Thresholds (CLAUDE.md 7) are applied by the reader, not by the scripts.

## Runs

| What | Run directory |
|---|---|
| UniDepthV2 ViT-L, KITTI K / RGB-only | `outputs/20261204-211341_e1full_unidepth_v2_vitl_kitti`, `-211534_..._none` |
| MoGe-2 ViT-L, KITTI fov_x / RGB-only | `outputs/20261204-211720_e1full_moge2_vitl_kitti`, `-211920_..._none` |
| Depth Pro (fp16), KITTI f_px / RGB-only | `outputs/20261204-212121_e1full_depth_pro_kitti`, `-212658_..._none` |
| DA-V2 Metric VKITTI Small (mg-repro) | `outputs/20261204-213235_e1full_dav2_metric_vkitti_vits_none` |
| Headroom evaluation | `outputs/20261204-213416_e1_headroom_full` |
| Intrinsics diagnostic | `outputs/20261204-213603_diag_intrinsics_effect_full` |

Checks (verified): all 7 inference runs completed 697/697 frames; GT guard recorded no blocked
open and no import of the eval package. The monodepth2 GT regenerated from Velodyne is
**bitwise identical** to `gt_depths.npz` for all 697 frames. No frame fell below 50 common
pixels. Protocol: Eigen split, Garg crop, monodepth2 GT (Velodyne x), 1 < gt < 80, clip
[1, 80], identical pixels for all 7 methods (intersection of valid predictions).
Raw-data download: 31 archives, 74.9 GB, sizes and SHA256 in
`outputs/20261204-121654_download_eigen_drives/downloads.tsv`.

## Raw metrics (`standard_eigen`, subset `all`, 697 frames)

| Method | AbsRel | RMSE (m) | δ1 | failed px |
|---|---|---|---|---|
| UniDepthV2, RGB-only | **0.0881** | 4.034 | **0.9260** | 0 |
| UniDepthV2, KITTI K | 0.1121 | **3.966** | 0.9249 | 0 |
| Depth Pro, KITTI f | 0.1393 | 4.642 | 0.7994 | 0 |
| Depth Pro, RGB-only | 0.1431 | 4.337 | 0.8299 | 0 |
| MoGe-2, KITTI fov | 0.1442 | 4.676 | 0.8479 | 0.008 % |
| DA-V2 Metric VKITTI-S | 0.1459 | 5.267 | 0.7947 | 0 |
| MoGe-2, RGB-only | 0.2374 | 5.444 | 0.3662 | 0.008 % |

`standard_eigen_md2range` (1e-3 < gt, clip [1e-3, 80]) gives identical numbers on these
frames. The `excl_dev` subset (672 frames, without 0009) differs from `all` by at most 0.0015 AbsRel.

## H1 / H1b (AbsRel, primary oracle `median_ratio`, subset `all`)

H1 = (raw − oracle_frame) / raw. H1b = (raw − oracle_drive) / (raw − oracle_frame).
The drive oracle pools the ~25 Eigen-test frames of each drive (28 drives); the global
oracle uses one scale for all frames.

| Method | raw | oracle_frame | oracle_drive | oracle_global | H1 | H1b (drive) |
|---|---|---|---|---|---|---|
| UniDepthV2, RGB-only | 0.0881 | 0.0725 | 0.0832 | 0.0866 | 0.177 | 0.315 |
| UniDepthV2, KITTI K | 0.1121 | 0.0753 | 0.0799 | 0.0821 | 0.329 | 0.875 |
| Depth Pro, KITTI f | 0.1393 | 0.0757 | 0.1125 | 0.1292 | 0.457 | 0.422 |
| Depth Pro, RGB-only | 0.1431 | 0.0757 | 0.1150 | 0.1324 | 0.471 | 0.417 |
| MoGe-2, KITTI fov | 0.1442 | 0.0734 | 0.0839 | 0.0872 | 0.491 | 0.851 |
| MoGe-2, RGB-only | 0.2374 | 0.0718 | 0.0841 | 0.1005 | 0.697 | 0.926 |
| DA-V2 Metric VKITTI-S | 0.1459 | 0.1295 | 0.1393 | 0.1470 | 0.112 | 0.403 |

Sensitivity to the oracle kind for the best raw model (UniDepthV2 RGB-only): H1 = 0.177
(median_ratio), 0.146 (log_ls), 0.111 (ratio_of_medians); H1b = 0.315 / 0.309 / 0.330.
Full tables: `summary.json` of the headroom run.

Observations (verified from the numbers above; interpretation is the reader's):
- The best raw model sits near the pre-declared ~15 % H1 threshold, and which side it falls on
  depends on the oracle kind. Every other configuration has H1 ≥ 0.32, except DA-V2 Metric (0.11).
- Even a perfect per-frame scale leaves AbsRel ≈ 0.072–0.076 for UniDepth / Depth Pro / MoGe:
  most of the remaining error is not a global scale.
- H1b splits the models: UniDepth with K and MoGe have a mostly constant bias (drive oracle
  recovers 85–93 % of the frame-oracle gain); UniDepth RGB-only, Depth Pro and DA-V2 Metric have
  a mostly frame-varying scale error (31–42 %).
- Depth Pro: oracle_frame is identical with and without K, as expected, because its depth
  is exactly proportional to the focal length (below).

## Intrinsics diagnostic (697 frames, medians over frames)

| Model | f_true | f_est (RGB-only) | depth ratio K / no K | focal ratio | oracle s with K | oracle s without K | s with K, camera-Z GT |
|---|---|---|---|---|---|---|---|
| UniDepthV2 | 721.5 | 832.8 | 0.914 | 0.864 | 1.089 | 0.992 | 1.065 |
| Depth Pro | 721.5 | 802.9 | 0.896 | 0.896 | 1.081 | 0.951 | 1.058 |
| MoGe-2 | 721.5 | 616.5 | 1.106 | 1.167 | 1.144 | 1.290 | 1.121 |

(f_true is per date: 721.5 for 09_26; 707.0–718.9 for the other dates. s > 1 = prediction too shallow.)
- Depth Pro: depth = f_px / (W·c) (`third_party/ml-depth-pro/src/depth_pro/depth_pro.py`
  L283–293); depth ratio equals focal ratio (max |log diff| 3e-4, correlation 1.0).
- UniDepthV2: K enters only as rays that condition the decoder (`decoder.py` L391); learned
  response, correlation of log ratios 0.988, elasticity ≈ 0.6.
- MoGe-2: the focal only fixes the z-shift solve (`geometry_numpy.py` L102–115); elasticity ≈ 0.6.
- With the true focal all three are too shallow (s 1.08–1.14; 1.06–1.12 against camera-Z GT,
  so the GT definition, Velodyne x, accounts for about 2 points). RGB-only UniDepth and
  Depth Pro look better only because their focal estimates are 11–15 % too long (error
  cancellation); MoGe's estimate is 15 % too short, so the errors add up. The pattern holds on
  every recording date.
- Hypothesis (not tested): KITTI's aspect ratio of 3.3 (Depth Pro squashes the input to 1536²;
  UniDepth pads it to 2.5; MoGe keeps the aspect ratio) contributes to the shallow canonical depth.
  A test with narrower centre crops would check this.
