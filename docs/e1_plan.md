# E1 plan: headroom and alignment-model study on KITTI (draft for review)

Status: decisions D1–D5 taken 2026-12-04 (see `docs/decisions.md`; download last). Phase 0 closed at `5ae4bb3`.
Tags: **[verified]** checked against files on this machine; **[inferred]** not yet proven;
**[decision]** needs the user's choice before the step that depends on it.
Scope follows CLAUDE.md Section 7 (H1, H1b, H2, H3). Hypothesis thresholds stay as declared
there unless the user revises them **before** any E1 result exists.

## 1. Facts found while planning

1. **Eigen test split file** [verified]: `E:\detected sys\monodepth2-master\splits\eigen\test_files.txt`,
   697 lines, SHA256 `e226d4ca…1a6b`; 28 drives (25 frames each, except
   `2011_09_26_drive_0048` with 22).
2. **0005 / 0009 membership** [verified] (CLAUDE.md 6 open item):
   - `2011_09_26_drive_0005_sync` is **not** in the Eigen test split; it is in
     `eigen_zhou` and `eigen_full` train/val lists.
   - `2011_09_26_drive_0009_sync` **is** in the Eigen test split (25 frames: 0, 16, 32, …).
   - Consequence: the legacy geometry parameters (8–40 m, IQR, sampling) were developed on
     0005 **and 0009**. On the Eigen test split, 25 of 697 frames come from a development
     sequence. E1 must report results with and without these 25 frames.
3. **Local KITTI raw** [verified]: only `2011_09_26` drives 0005 and 0009 (2.3 GB). The other
   27 test drives are missing.
4. **Reference monodepth2 GT** [verified]: `splits/eigen/gt_depths.npz` (697 float32 maps,
   SHA256 `f53dc7ce…26fd`) and the code that produced it (`kitti_utils.py` SHA256
   `f149bd94…b03c`, `export_gt_depth.py` `1567cb13…2f3c`). Key differences from `legacy_v1`:
   - depth = **Velodyne x** (`vel_depth=True`), not rectified camera Z;
   - pixel = `round(u) - 1`, `round(v) - 1`;
   - image size from calibration `S_rect_02`, not from the PNG;
   - duplicates resolved by `min` via a `sub2ind` that uses `(n-1)` (a known quirk; to be
     reproduced, not fixed);
   - points kept with `x >= 0` (not `> 0`).
   The 25 frames of 0009 can be compared with `legacy_v1` now; 0005 can be generated locally.
5. **Standard evaluation differs from CLAUDE.md** [verified]: monodepth2 `evaluate_depth.py`
   uses `1e-3 < gt < 80` and clips predictions to `[1e-3, 80]`; CLAUDE.md 6 uses
   `1 < gt < 80` and clips to `[1, 80]`. See decision D4.
6. **Legacy UniDepthV2 baseline** [verified]: `outputs/kitti/revision_2026/unidepthv2_baseline_verified/`
   (ViT-L/14, HF revision `52b349b5…`, RGB-only, `camera=None`, run in **WSL2** with
   torch 2.5.1+cu124 on the same RTX 4070). On the frozen 0005/0009 paired masks:
   AbsRel 7.64 % / 7.95 %. `training_non_overlap: "Unverified"`. Usable as a reproduction
   target for the new UniDepthV2 wrapper only, never mixed into E1 tables.
7. **DA-V2 Metric** [verified gap]: cached predictions only; variant (indoor/outdoor,
   encoder) and command unknown (CLAUDE.md 3.4).

## 2. Decisions needed before implementation

- **D1 data download** (>5 GB, needs approval): the 27 missing Eigen-test drives
  (synced+rectified zips plus calibration for dates 09_28, 09_29, 09_30, 10_03).
  Size estimate 20–40 GB [inferred; to be checked against the archive list before download].
  E: has ~275 GB free. Recommended: yes, downloaded by the user or with explicit approval.
- **D2 `mg-fm` environment**: native Windows vs WSL2. The legacy UniDepthV2 run used WSL2
  [verified]. Recommended: try native Windows first per CLAUDE.md 4; if a model's
  dependencies fail, use WSL2 for that model and record it in the manifest. Creating the
  environment needs approval.
- **D3 model list and variants**: UniDepthV2-L, MoGe-2 (ViT-L), Depth Pro, DA-V2 Metric
  (outdoor). Each with and without KITTI intrinsics where the model accepts them
  (intrinsics are calibration, not LiDAR, so allowed). Recommended primary: with intrinsics;
  RGB-only as secondary. DA-V2 Metric: identify the cached variant by re-inference on a few
  0005 frames, as done for vits in Phase 0.
- **D4 evaluation protocol `standard_eigen`** (reserved in Phase 0, not implemented):
  - GT: `monodepth2` projection, Garg crop, mask from GT only.
  - Valid range: recommended **keep CLAUDE.md `1 < gt < 80`, clip [1, 80]** as primary and
    report the monodepth2 setting (`1e-3`) once as a secondary row for comparability with
    the literature.
  - Invalid predictions inside the GT mask (non-finite, ≤ 0): recommended count them as a
    failure statistic and evaluate paired comparisons on the intersection over all methods,
    so pixels stay identical (CLAUDE.md 6).
- **D5 oracle definitions** (pre-declare now):
  - per-frame oracle scale `oracle_s_frame = median(gt / pred)` over evaluation pixels;
  - sequence oracle `oracle_s_seq` = median over the pooled ratios of all frames of a drive;
  - optionally global oracle over all 697 frames.
  Recommended: median of ratios (note: monodepth2 median scaling is the ratio of medians,
  `median(gt) / median(pred)`, recorded as `ratio_of_medians`); also record the
  least-squares-in-log scale as a sensitivity check, not as the headline.

## 3. Steps (each ends with a report; commit only after the user says so)

| Step | Content | Needs |
|---|---|---|
| E1-0 | Decisions D1–D5; record them in `docs/decisions.md` | user |
| E1-1 | `monodepth2` GT port; bitwise vs `gt_depths.npz` (25 frames of 0009 now, all 697 after download); measure `legacy_v1` vs `monodepth2` on 0005/0009 (valid counts, positions, depth differences) | D1 for full set |
| E1-2 | `standard_eigen` protocol, oracle functions, unit tests; Eigen frame list + hash in config | D4, D5 |
| E1-3 | `mg-fm` environment; one wrapper per model with checkpoint SHA256; UniDepthV2 reproduces the legacy 0005/0009 numbers; DA-V2 Metric variant identified | D2, D3 |
| E1-4 | **H1 / H1b**: raw vs `oracle_s_frame` vs `oracle_s_seq` per model on 697 frames; with/without the 25 frames of 0009 | E1-1..3 |
| E1-5 | **H2**: geometry candidate + segmentation + DA-V2 rel on the Eigen test split; on road pixels fit scale-only `d = a/Z` and affine `d = a/Z + b` **on geometry anchors only**, evaluate on held-out road pixels against LiDAR; correlation of `r_i` with depth; an `oracle_` fit to LiDAR to separate model-form error from anchor error | E1-1, E1-2 |
| E1-6 | **H3**: per-anchor `|Z_geo − Z_lidar| / Z_lidar` vs depth, image row, lateral position, distance to mask boundary (LiDAR only at exact anchor pixels) | E1-5 |
| E1-7 | Report: verified / preliminary / hypothesis separated; every number traceable to a manifest | all |

Constraints carried over: LiDAR only in evaluation and `oracle_*`; candidate stage under the
GT guard; no thresholds selected on test results; every run with a manifest.

Open question for E1-5/E1-6 [inferred]: the KITTI geometry uses H = 1.65 m and pitch 0.
Several Eigen-test drives are urban with slopes; H3 will show this, but no pitch estimation
is added in E1.

## 4. Relation to the recorded research blueprints

E1 is the gate for both blueprints; they are not part of E1.
- **A (online probabilistic self-calibration, scale/shift/road normal, MAP/IEKF):**
  H1/H1b say whether per-frame or time-varying scale has headroom at all (if
  `oracle_s_seq` captures most of the gain, a one-off calibration suffices and A's temporal
  machinery has little to gain); H2 says whether a shift term is needed; H3 gives the
  anchor noise model A would need.
- **B (geometry-guided streaming TTA):** worth pursuing only if H1 shows headroom **and**
  H2/H3 show that anchors are accurate enough to supervise adaptation.
