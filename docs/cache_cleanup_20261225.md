# Cache cleanup of closed stages (2026-12-25)

Status: **done**. Approved by the user in the project thread on 2026-12-25 (group A only). This is the separate
approval that D-A18.6 asks for. The deletion is permanent.

- Deleted: 309,266 `.npy` / `.npz` files, 317.2 GiB, in 119 run directories under `outputs/`; 0 failures.
- Free space on E: 300.4 GiB before, 618.1 GiB after.
- Kept in every run directory: manifest, config, logs, CSV / JSON tables and `input_sha256.json`.
- Not touched: GT caches, labels, probes, checkpoints, flow-plane estimates, datasets, weights, environments, the
  legacy project.

| Kind | Runs | Files | GiB |
|---|---|---|---|
| Blueprint A: optical flow, sequence inputs | 10 | 171,953 | 127.9 |
| Phase 0 / E1: candidates, FM depth | 57 | 41,845 | 67.9 |
| D-A16b road-scale check: FM depth (KITTI dev) | 8 | 25,544 | 43.9 |
| V0: UniDepthV2 depth, resolution level 9 | 4 | 25,544 | 22.4 |
| R2: FM depth (KITTI dev) | 3 | 9,579 | 16.5 |
| Zp: MapAnything windows | 2 | 2,290 | 17.4 |
| alpha' pre-check: MapAnything single view | 2 | 28,437 | 11.7 |
| Smoke runs of all stages | 33 | 4,074 | 9.5 |

## Records

`outputs/20261225_cache_cleanup_inventory/` (git-ignored) holds the scripts, `deletion_record.json` and:

- `files.csv.gz`: path, size and SHA256 of every deleted file (and of groups B and C). SHA256 `b79ea118168a1b6a3a8ac94a27682bc53c606ca238f76bd08c0d162c148fbaed`
- `runs.csv`: per run the command line, commit, dirty flag, manifest hash. SHA256 `77e63e3e12fd808e887fb39892e43fc9732128e8efe2260ddfc043fad7a62856`

## Consequences

- Configs of closed stages (e.g. `configs/experiments/a0_precheck.yaml`) and the manifests of later runs still name the
  deleted caches. Re-running those evaluations needs the caches regenerated first (about 11-12 GPU hours for all, sum
  of manifest durations, E1 estimated). Regenerated files can be checked against `files.csv.gz`.
- Runs marked `dirty` were made with uncommitted changes; their exact code state is not recorded.
- `docs/archive_candidates_blueprint_a.md` describes the state of 2026-12-11 and is superseded for the runs below.

## Large caches kept (user decision open)

- Group B, 84.0 GiB: E3-DDAD per-frame depth, 14 runs (`*_e3_ddad_<model>_<K|none>_<dev|test>`), about 17 GPU hours.
- Group C, 125.0 GiB: `*_alpha0_cache_{av2,kitti,ddad,vkitti2}`, about 2 GPU hours; a retained asset under D-A36.1. The
  smoke runs of the same entry point were byte-identical to the full runs on their shared scenes (SHA256).

## Deleted runs of at least 1 GiB

| Run directory (`outputs/...`) | GiB | Commit | manifest.json SHA256 (first 12) |
|---|---|---|---|
| `20261204-101335_candidates_l3` | 1.0 | dirty | `f15eb6c4e010` |
| `20261204-102002_candidates_l3` | 1.0 | 244d06f | `68fe9184eafd` |
| `20261204-113305_fm_unidepth_v2_vitl_none` | 1.0 | dirty | `5d9129ab07f9` |
| `20261204-113445_fm_dav2_metric_vkitti_vits_none` | 1.0 | dirty | `3ba6b649c323` |
| `20261204-113620_fm_dav2_metric_vkitti_vits_none_mgrepro` | 1.0 | dirty | `a1572cb1c92e` |
| `20261204-211341_e1full_unidepth_v2_vitl_kitti` | 1.2 | dirty | `6c26e2b92486` |
| `20261204-211534_e1full_unidepth_v2_vitl_none` | 1.2 | dirty | `914351ed7271` |
| `20261204-211720_e1full_moge2_vitl_kitti` | 1.2 | dirty | `1094e8899976` |
| `20261204-211920_e1full_moge2_vitl_none` | 1.2 | dirty | `9ffa2973ee60` |
| `20261204-212121_e1full_depth_pro_kitti` | 1.2 | dirty | `8ea40be2cbed` |
| `20261204-212658_e1full_depth_pro_none` | 1.2 | dirty | `06e53c201da0` |
| `20261204-213235_e1full_dav2_metric_vkitti_vits_none` | 1.2 | dirty | `3cf6585565cb` |
| `20261205-091505_e1crop_unidepth_v2_vitl_kitti_a2` | 1.2 | dirty | `ea23a65aabfb` |
| `20261205-091621_e1crop_unidepth_v2_vitl_none_a2` | 1.2 | dirty | `ddc2d6c2e65a` |
| `20261205-091727_e1crop_moge2_vitl_kitti_a2` | 1.2 | dirty | `0d7cfac6d7c7` |
| `20261205-091928_e1crop_moge2_vitl_none_a2` | 1.2 | dirty | `7730ca00f623` |
| `20261205-092128_e1crop_depth_pro_kitti_a2` | 1.2 | dirty | `0b6348bcb05c` |
| `20261205-092709_e1crop_depth_pro_none_a2` | 1.2 | dirty | `12255d04d9a8` |
| `20261205-093249_e1crop_dav2_none_a2` | 1.2 | dirty | `d0fdda903a37` |
| `20261205-093351_e1crop_unidepth_v2_vitl_kitti_a43` | 1.2 | dirty | `e3ba522d7df9` |
| `20261205-093450_e1crop_unidepth_v2_vitl_none_a43` | 1.2 | dirty | `1afe1a10505d` |
| `20261205-093548_e1crop_moge2_vitl_kitti_a43` | 1.2 | dirty | `22534545bd8f` |
| `20261205-093749_e1crop_moge2_vitl_none_a43` | 1.2 | dirty | `514803a1c88a` |
| `20261205-093948_e1crop_depth_pro_kitti_a43` | 1.2 | dirty | `60310d735739` |
| `20261205-094525_e1crop_depth_pro_none_a43` | 1.2 | dirty | `0bdc9b10fdda` |
| `20261205-095102_e1crop_dav2_none_a43` | 1.2 | dirty | `22664fea3996` |
| `20261207-192906_e1crop_unidepth_v2_vitl_kitti_a25` | 1.2 | dirty | `e32107bcb546` |
| `20261207-193042_e1crop_unidepth_v2_vitl_none_a25` | 1.2 | dirty | `bc10bd015b5f` |
| `20261208-082848_e1crop_unidepth_v2_vitl_kitti_a25pad` | 1.2 | dirty | `553d1e941ea2` |
| `20261208-083024_e1crop_unidepth_v2_vitl_none_a25pad` | 1.2 | dirty | `41bcdf45ff21` |
| `20261208-085117_clean_unidepth_v2_vitl_kitti_full` | 1.2 | e38bf6e | `70205a815754` |
| `20261208-085310_clean_unidepth_v2_vitl_kitti_a2` | 1.2 | e38bf6e | `1275a6f635df` |
| `20261208-085416_clean_unidepth_v2_vitl_kitti_a43` | 1.2 | e38bf6e | `faabd1be2284` |
| `20261208-085515_clean_unidepth_v2_vitl_none_full` | 1.2 | e38bf6e | `201a4007a398` |
| `20261208-085705_clean_unidepth_v2_vitl_none_a2` | 1.2 | e38bf6e | `02784d32a924` |
| `20261208-085811_clean_unidepth_v2_vitl_none_a43` | 1.2 | e38bf6e | `eba10eebd71c` |
| `20261208-085909_clean_moge2_vitl_kitti_full` | 1.2 | e38bf6e | `d97464f4d02a` |
| `20261208-090113_clean_moge2_vitl_kitti_a2` | 1.2 | e38bf6e | `4b4be29648c8` |
| `20261208-090314_clean_moge2_vitl_kitti_a43` | 1.2 | e38bf6e | `35ad760de16f` |
| `20261208-090517_clean_moge2_vitl_none_full` | 1.2 | e38bf6e | `16a5e3512999` |
| `20261208-090720_clean_moge2_vitl_none_a2` | 1.2 | e38bf6e | `b6f5e1253bec` |
| `20261208-090921_clean_moge2_vitl_none_a43` | 1.2 | e38bf6e | `f1437baea0cb` |
| `20261208-091123_clean_depth_pro_kitti_full` | 1.2 | e38bf6e | `90f0e6ec9083` |
| `20261208-091710_clean_depth_pro_kitti_a2` | 1.2 | e38bf6e | `58de39f78672` |
| `20261208-092254_clean_depth_pro_kitti_a43` | 1.2 | e38bf6e | `9c207a3f94fb` |
| `20261208-092838_clean_depth_pro_none_full` | 1.2 | e38bf6e | `93a6a3097b21` |
| `20261208-093423_clean_depth_pro_none_a2` | 1.2 | e38bf6e | `5f1b0cd80ac0` |
| `20261208-094007_clean_depth_pro_none_a43` | 1.2 | e38bf6e | `da973739bfb4` |
| `20261208-094551_clean_dav2_metric_vkitti_vits_none_full` | 1.2 | e38bf6e | `3a0f5d97fde1` |
| `20261208-094732_clean_dav2_metric_vkitti_vits_none_a2` | 1.2 | e38bf6e | `ca7d1fb11deb` |
| `20261208-094833_clean_dav2_metric_vkitti_vits_none_a43` | 1.2 | e38bf6e | `fa2c44890784` |
| `20261208-094916_clean_unidepth_v2_vitl_kitti_a25` | 1.2 | e38bf6e | `202b47fded95` |
| `20261208-095033_clean_unidepth_v2_vitl_kitti_a25pad` | 1.2 | e38bf6e | `a6cfcb95769f` |
| `20261208-095204_clean_unidepth_v2_vitl_none_a25` | 1.2 | e38bf6e | `c886456c0e6c` |
| `20261208-095319_clean_unidepth_v2_vitl_none_a25pad` | 1.2 | e38bf6e | `8f534498d928` |
| `20261208-112501_e1_candidates_eigen_l3` | 1.2 | dirty | `d6b08273797f` |
| `20261208-120834_clean_e1_candidates_eigen_l3` | 1.2 | 836846c | `e7978cc5797b` |
| `20261215-110325_r2_kitti_depth_pro_none_full_dev` | 5.5 | 722dd55 | `129e79362dfa` |
| `20261215-115315_r2_kitti_moge2_vitl_none_full_dev` | 5.5 | dirty | `07594f035551` |
| `20261215-121030_r2_kitti_dav2_metric_vkitti_vits_none_full_dev` | 5.5 | dirty | `ec95139c4d5b` |
| `20261212-033603_prelim_v0_unidepth_none_res9_dev` | 5.6 | dirty | `a06c62f69433` |
| `20261212-034412_prelim_v0_unidepth_kitti_res9_dev` | 5.6 | dirty | `fc485ada74e9` |
| `20261212-121436_clean_v0_unidepth_none_res9_dev` | 5.6 | cdf1695 | `9054269b1768` |
| `20261212-122246_clean_v0_unidepth_kitti_res9_dev` | 5.6 | cdf1695 | `7570e54a39c0` |
| `20261219-131010_zp_infer_ddad_dev` | 13.8 | 1abdcfa | `faf836709e9e` |
| `20261219-133938_zp_infer_kitti_dev` | 3.7 | 1abdcfa | `2439d3b1b25d` |
| `20261220-170325_alpha_pre_infer_ddad` | 4.3 | e408af4 | `4f54f043583d` |
| `20261220-172149_alpha_pre_infer_kitti` | 7.4 | e408af4 | `caf0b972b1f9` |
| `20261208-201354_seq_inputs_eigen697` | 1.2 | dirty | `83463248e93c` |
| `20261208-202305_clean_seq_inputs_test` | 32.6 | b13abb2 | `357a3f6a901d` |
| `20261208-212106_clean_seq_inputs_dev` | 5.5 | b13abb2 | `6fd079f15635` |
| `20261208-221505_clean_flow_dev` | 28.7 | 20f9fab | `25ca80201a8c` |
| `20261208-225659_clean_flow_test` | 40.7 | 20f9fab | `5f13ddb88f97` |
| `20261209-115337_flow_secondary_kitti_test_g1` | 1.2 | dirty | `e78f23a67e47` |
| `20261209-120848_flow_secondary_kitti_test_g1` | 4.5 | dirty | `83c9a139c5b2` |
| `20261209-140332_flow_secondary_kitti_test_g1` | 2.7 | - | `-` |
| `20261209-141923_clean_flow_secondary_kitti_test_g1` | 10.2 | 179de3d | `76b4be512797` |
| `20261210-105259_fm_unidepth_v2_vitl_none_dev` | 5.5 | dirty | `44de63fe6456` |
| `20261210-110059_fm_unidepth_v2_vitl_kitti_dev` | 5.5 | dirty | `2b91c3c765be` |
| `20261210-110859_fm_depth_pro_kitti_dev` | 5.5 | dirty | `0c27010a1c8e` |
| `20261210-113409_fm_moge2_vitl_kitti_dev` | 5.5 | dirty | `2e9e66fe8848` |
| `20261210-171550_clean_fm_unidepth_v2_vitl_none_dev` | 5.5 | 60891a0 | `f12d46f2d9ed` |
| `20261210-172357_clean_fm_unidepth_v2_vitl_kitti_dev` | 5.5 | 60891a0 | `59f4a378789b` |
| `20261210-173203_clean_fm_depth_pro_kitti_dev` | 5.5 | 60891a0 | `b9b753c61010` |
| `20261210-175748_clean_fm_moge2_vitl_kitti_dev` | 5.5 | 60891a0 | `e13d8d6f63b7` |
| `20261221-123655_alpha0_cache_av2_smoke` | 2.9 | dirty | `02111006edb7` |
| `20261221-125911_alpha0_cache_av2_smoke` | 2.9 | dirty | `e1060150dec3` |
