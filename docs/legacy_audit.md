# Legacy audit: highway_perception_v2 (2026-11-24)

Read-only inventory of `E:\detected sys\highway_perception_v2` for Phase 0.
Tags: **[verified]** checked against files/hashes; **[inferred]** not proven.
The local files are authoritative; the legacy git history is stale (CLAUDE.md Section 3.1).

## 1. Code versions

- Git HEAD `19532f6` (2026-06-15) = pre-review. Working tree = post-review (4 modified tracked
  paths, 13 untracked). **[verified]**
- Post-review source hashes recorded by every revision-stage experiment equal the current files:
  `scripts/kitti/eval_kitti_geometry_anchor.py` `083ff7515dc2b9517cb97fec5258c199baafc0bd5da7cc67be9d270f663a2a70`,
  `scripts/infer/test_full_system_video_scale_stable.py` `1fa46fe591be0b2a1da7f664c22be8d2c9c358f6d080b1d0eaecca24b3e0c8aa`,
  `scripts/infer/test_full_system_video_scale_stable_fps.py` `1dcfac371a8ce321e96119531863cc052f57fd1c4f6c79031b85f254f7be6e63`,
  `models/seg/twinlitenet_pp/TwinLitePP.py` `4a9308d217c207a889eb2f50c9ec17a08acf47d8abd7d5d7e83b21827a35069c`.
  `git diff` SHA256 `d1556383…dc76` equals the 2026-10-25 capture. **[verified]**
- Pre-review → post-review changes: `H/tanθ` → Camera-Z; `y < c_y + 4` filter removed (no effect
  at pitch 0 within 8–40 m, because θ > 0.5° is stricter); video pipeline raw disparity → `1/D_raw`.

## 2. Module locations (post-review files)

| Module | File | Lines |
|---|---|---|
| Segmentation preprocess / logits→mask / clean / runner | `scripts/infer/test_full_system_video_scale_stable.py` | 481 / 495 / 520 / 581 |
| TwinLiteNet++ model | `models/seg/twinlitenet_pp/` | — |
| DA V2 wrapper (vits, `infer_image`, 518) | `models/depth/depth_anything_v2_tiny.py` | 15–62 |
| DA V2 KITTI batch | `scripts/kitti/run_depth_anything_kitti.py` | — |
| Disparity → depth (KITTI / video) | `eval_kitti_geometry_anchor.py` / video script | 170 / 2963–2965 |
| Support sampling (KITTI / video) | `eval_kitti_geometry_anchor.py` / video script | 188 / 1807 |
| Anchors (KITTI / video) | `eval_kitti_geometry_anchor.py` / video script | 248 / 2011 |
| IQR + median (KITTI / video) | `eval_kitti_geometry_anchor.py` / video script | 327, 344 / 2101 |
| LiDAR projection | `scripts/kitti/kitti_lidar_to_depth.py` | 107 |
| Crop / valid mask / metrics | `eval_kitti_geometry_anchor.py` | 107 / 117 / 137 |
| Paired evaluation (Table 3) | `scripts/kitti/compare_kitti_m1_metric_paired*.py` | 97–123 |
| State machine / confidence / defaults | video script | 2421 / 2355–2413 / 3458–3466 |

## 3. Protocol details (verified against code)

- Camera-Z formula, pitch sign (positive = down), `D_rel = 1/D_raw`, IQR k = 1.5, 1–80 m: consistent with paper and CLAUDE.md.
- Crop = Garg (L107–114), paper says "Eigen crop".
- gt and pred clipped to [1, 80] before metrics (L144–145).
- Min 8 ratios checked before and after IQR (L368, L379).
- KITTI candidate: no Gaussian lane weight, no hood suppression.
- eps: 1e-8 (KITTI) vs 1e-6 (video).
- LiDAR GT (`legacy_v1`): `np.round` pixel coordinates without −1 offset; depth = Z in rectified
  cam0 frame (`R_rect_00 · Tr_velo_to_cam`), projected with `P_rect_02`; velodyne x > 0;
  nearest point per pixel.
- Leakage hazards in the legacy evaluator (not to be ported): `--rel-mode auto` default selects
  depth vs inverse with LiDAR (L518–560, L572, L636); `--scale-min-anchor-z` default 10 (L578).
  The fixed-inverse, GT-isolated reproduction gives the same frame sets and AbsRel within 1e-6,
  so the published numbers do not depend on it. **[verified]**

## 4. Reproduction references

| | Path (`outputs/kitti/revision_2026/`) | Rows | Note |
|---|---|---|---|
| A (historical, Table 3 origin) | `{0005,0009}_m1_vs_metric_paired/paired_per_frame.csv` | 146 / 443 | masks not stored |
| B (controlled reproduction, primary) | `reproducibility_verified/{0005,0009}/paired_per_frame.csv`, `candidate_per_frame.csv`, `masks/*.npz` | 146 / 443; 154 / 447 | GT-isolated candidate phase |

Means recomputed 2026-11-24 from A: 0005 AbsRel 0.136332, RMSE 5.999685, δ1 0.865065;
0009 AbsRel 0.122793, RMSE 6.280783, δ1 0.886597 — Table 3 after rounding. B rounds identically.
A vs B: identical frame sets and per-frame `common_pixels`; `s_geo` max abs diff 0.0335 (0005),
0.2104 (0009, frame 0000000052); per-frame AbsRel max diff 9.5e-4. **[verified]**
Historical anchor lower bound: min `z_min` = 8.20 m in A's debug CSV, consistent with 8 m. **[verified]**

## 5. Cached inputs

- Relative DA V2 npy: 0005 = 154 files (mtime 2026-05-19); 0009 = 447 files (mtime 2026-10-20).
- GT npy: 0005 = 154 (2026-05-19); 0009 = 443 (2026-10-20); 4 frames of 0009 lack velodyne.
- No manifest links the npy to a checkpoint or command. **[inferred]** produced with the vits checkpoint.
- DA V2 Metric cached predictions: `0005_dav2_metric_all` has 308 files (154 `*_raw_depth_meter.npy` + 154 png), mtime 2026-10-23; 0009 not inspected; generation script missing.

## 6. Environment (2026-11-24, measured)

`D:\venvs\dl`: Python 3.10.11, torch 2.2.2+cu121, CUDA 12.1, cuDNN 8801, numpy 1.26.4,
opencv-python 4.7.0.72 **and** opencv-python-headless 4.11.0.86 (cv2 4.11.0 is imported),
no pytest. RTX 4070 12282 MiB, driver 621.01, Windows 11 build 26200.
The OpenCV version used for the historical masks and for B is not recorded.
