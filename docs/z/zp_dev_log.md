# Zp development log (plan `docs/z/zp_plan.md` v2, D-A30)

Every run of the Zp pre-check is listed here, including smoke tests and failed runs.

## 2026-12-19: environment and code

- `E:\venvs\mg-ff3d` built with `docs/envs/build_mg-ff3d.sh` (Python 3.10.11, torch 2.5.1+cu124, mapanything 1.1.4 @
  b9e220c, uniception 0.1.7, opencv-python-headless 4.10.0.84); freeze `docs/envs/mg-ff3d.freeze.txt`. `mg-repro`
  and `mg-fm` unchanged.
- Weights `weights/mapanything_apache` (SHA256 checked by the build script); dinov2 hub code at 7764ea0f.
- Verified on the installed code: `cam_quats` (x, y, z, w) / `cam_trans` are cam2world
  (`convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap`); rays use integer pixel centres
  (`get_rays_in_camera_frame`); intermediate multi-view outputs (0-based blocks 7, 11) carry the scale token.
- Finding: `2011_09_26` of the local KITTI raw has no `calib_imu_to_velo.txt` (4 of 7 dev drives); the four other
  dates have byte-identical files (SHA256 07ca9ed3…56ce, calib_time 25-May-2012). Download of the official
  `2011_09_26_calib.zip` (4,068 B) downloaded with the user's approval (2026-12-19) to
  `E:\research\datasets\kitti_calib_extra` (zip SHA256 e0108cfd000cf802c14ed94fba38601185c792e5640abba015a34b7a85b812e0).
  Its `calib_imu_to_velo.txt` has SHA256 07ca9ed3…56ce, identical to the other four dates; its `calib_cam_to_cam.txt`
  and `calib_velo_to_cam.txt` are byte-identical to the local 2011_09_26 files. Path in `configs/paths.yaml`
  (`zp.kitti_imu_to_velo_extra`).

## Runs

| Run | Commit | Status | Note |
|---|---|---|---|
| `outputs/20261219-125621_zp_infer_ddad_dev_smoke` | 5f96cff + uncommitted code | failed (no manifest) | smoke; KeyError: `build_manifest` adds `extra` only when non-empty; fixed (`setdefault`) and re-run |
| `outputs/20261219-125704_zp_infer_ddad_dev_smoke` | 5f96cff + uncommitted code (dirty) | completed | step 0 smoke, scene 000000, 3 windows, +K; guard: 0 blocked, eval not imported |
| `outputs/20261219-125746_zp_infer_kitti_dev_smoke` | 5f96cff + uncommitted code (dirty) | completed | step 0 smoke, drive 2011_09_26_drive_0005_sync, 3 windows, +K; guard: 0 blocked, eval not imported |
| `outputs/20261219-130808_zp_infer_ddad_dev_smoke` | 5f96cff + uncommitted code (dirty) | completed | smoke after adding single-pass `mv_conf`; equality check against the upstream path |
| `outputs/20261219-130848_zp_infer_kitti_dev_smoke` | 5f96cff + uncommitted code (dirty) | completed | as above, KITTI |
| `outputs/20261219-131010_zp_infer_ddad_dev` | 1abdcfa (clean) | completed | **full DDAD dev**, 1,501 windows, +K; 29 min wall, forward median 0.74 s, peak 7.65 GB; guard 0 blocked, eval not imported; 0 non-finite (float32 and float16) |
| `outputs/20261219-133938_zp_infer_kitti_dev` | 1abdcfa (clean) | completed | **full KITTI dev**, 789 windows, +K; 7 min wall, forward median 0.38 s, peak 7.19 GB; guard 0 blocked, eval not imported; 0 non-finite |
| `outputs/20261219-134828_zp_signals_ddad_dev_smoke` | 1abdcfa + uncommitted stage-2 code | completed | stage-2 smoke, 2 scenes (35 windows); anchor available 35 / 35 |
| `outputs/20261219-135321_zp_signals_kitti_dev_smoke` | 1abdcfa + uncommitted stage-2 code | completed | stage-2 smoke, 2 drives (94 windows); anchor available 94 / 94; ~20 s per window per worker (stride 1 road plane) |
| `outputs/20261219-141437_zp_eval_ddad_dev_smoke` | 1abdcfa + uncommitted stage-2 code | completed | stage-2 smoke, 2 scenes; 35 / 35 windows with depth labels; LiDAR plane source "lidar" on 148 / 148 frames |
| `outputs/20261219-141640_zp_eval_kitti_dev_smoke` | 1abdcfa + uncommitted stage-2 code | completed | stage-2 smoke, 2 drives; 88 / 94 windows with depth labels (drive ends without annotation); pose errors equal the step-0 check |
| `outputs/20261219-191337_zp_signals_ddad_dev` | ed7849f (clean) | completed | **full** signals DDAD, 6 workers, 3 h 17 min; anchor 1,501 / 1,501; guard clean |
| `outputs/20261219-223011_zp_signals_kitti_dev` | ed7849f (clean) | completed | **full** signals KITTI, 50-window blocks, 1 h 42 min; anchor 789 / 789; guard clean |
| `outputs/20261220-001221_zp_eval_ddad_dev` | ed7849f (clean) | completed | **full** labels DDAD, 36 min; depth labels 1,501 / 1,501 |
| `outputs/20261220-004820_zp_eval_kitti_dev` | ed7849f (clean) | completed | **full** labels KITTI, 12 min; depth labels 766 / 789 |
| `outputs/20261220-010027_zp_analysis_dev` | ed7849f (clean) | completed | analysis, 13 min; Zp-B FAIL, Zp-C FAIL (`docs/z/zp_results.md`) |

Full-run extremes (float64, before the cast): conf max 56.3 (DDAD) / 38.3 (KITTI); depth 1.39–239.0 m (DDAD),
1.44–133.8 m (KITTI); pooled-feature |max| 9.45; `metric_scaling_factor` 5.55–13.99 (DDAD), 5.99–11.35 (KITTI).
The stage-2 drafts were moved out of the repository while the full runs started, so both manifests are clean.

### Step 0 smoke (2026-12-19, preliminary: dirty tree)

- RTX 4070, bf16 AMP, memory-efficient inference, minibatch 1. Peak `torch.cuda.max_memory_allocated`: DDAD
  518×336 7.65 GB, KITTI 518×168 7.19 GB (weights in F32 ≈ 4.9 GB included); unchanged with
  `use_multiview_confidence=True`.
- Forward time per 8-view window, windows 2–3 (window 1 includes warm-up: 1.76 s / 1.33 s): DDAD 0.68 / 0.67 s, with
  `use_multiview_confidence` 0.74 / 0.73 s (+0.06 s, about +9 %); KITTI 0.35 / 0.34 s, with it 0.39 / 0.38 s
  (+0.04 s, about +13 %). Wall time per window in the smoke (image read + hash, two forwards, saving) ≈ 1.8 s DDAD,
  ≈ 1.2 s KITTI.
- `conf` (float64 before the cast): mean 2.31–2.37 (DDAD), 2.74–2.94 (KITTI); min 1.0; max 14.95 (DDAD), 9.37 (KITTI).
  `depth_z` 2.9–78.7 m; pooled-feature |max| 9.1. No non-finite value in float32 or after the float16 cast.
- Per-window npz: 7.1 MB (DDAD), 3.6 MB (KITTI); full dev ≈ 10.6 + 2.8 GB uncompressed.
- Pose direction (model): view 0 is the model's world frame up to ~1e-3; with the latest frame as reference the older
  views have Z of −0.2 … −2.2 m (forward motion), as expected for cam2world.
- Evaluation-side check, separate process, not a recorded run: relative poses against OXTS (KITTI, chain of
  `eval/zp_labels.py` with the official 09_26 imu_to_velo) and DDAD `T_world_cam`. Signs agree on all 6 windows;
  e_R max 0.11–0.56°, e_t 0.7–7.1°. Predicted / true |t| of the oldest view: KITTI 0.95–0.97, DDAD 0.64–0.73.
  The windows are slow: true |t| max 2.05–2.22 m (KITTI 0005) and 3.0–3.1 m (DDAD 000000), so the 2.0 m gate
  leaves 1 (KITTI) and 3 (DDAD) evaluable views per window.
- Single-pass `mv_conf` (user review 2026-12-19): `compute_multiview_depth_confidence` (0.02, 0.02, non-ambiguous
  masks) called on the outputs of the same forward pass. Against the upstream `use_multiview_confidence=True` path:
  max |difference| 0.0 on all 6 smoke windows (bitwise equal). `mv_conf` mean 0.61–0.68, min 0.0, no non-finite after
  the float16 cast. Forward + `mv_conf`, windows 2–3: DDAD 0.75 s, KITTI 0.39–0.45 s. Depth and scale of these runs
  equal the first smoke (same `scale` to all printed digits).
