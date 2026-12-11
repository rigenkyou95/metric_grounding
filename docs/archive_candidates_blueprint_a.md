# Large caches that can be archived (Blueprint A wrap-up, step 7)

Date: 2026-12-11. Status: **inventory only; nothing is moved or deleted.** Archive after the user's
decision, once the external disk is ready.

Scope: every run directory under `outputs/` of at least 1 GB (80 of 233 directories). Sizes are from
`du -sm` on 2026-12-11. All `outputs/` directories together hold 262.0 GB; the 153 smaller
directories hold 6.0 GB. Free space on E: is 568 GB of 1.9 TB.
Each run's manifest is `outputs/<run directory>/manifest.json`; the hash below identifies it.

Recommendation [inference]: keep `manifest.json`, `config.yaml`, logs, per-frame CSVs and
`input_sha256.json` of every run on E:, and archive only the bulk arrays (npy / npz). Groups B and C
are the first candidates; group A is needed to re-run or audit official records.

## A. Official-record caches (completed, clean commit)

| Size (GB) | Kind | Run directory (`outputs/…`) | Status | manifest.json SHA256 (first 12) |
|---|---|---|---|---|
| 40.8 | optical flow | `20261208-225659_clean_flow_test` | completed, clean | `5f13ddb88f97` |
| 33.0 | sequence inputs | `20261208-202305_clean_seq_inputs_test` | completed, clean | `357a3f6a901d` |
| 28.8 | optical flow | `20261208-221505_clean_flow_dev` | completed, clean | `25ca80201a8c` |
| 10.2 | optical flow | `20261209-141923_clean_flow_secondary_kitti_test_g1` | completed, clean | `76b4be512797` |
| 6.3 | GT cache | `20261208-171014_clean_gt_cache` | completed, clean | `2c6dfbd01f4d` |
| 5.6 | sequence inputs | `20261208-212106_clean_seq_inputs_dev` | completed, clean | `6fd079f15635` |
| 5.5 | metric-FM depth | `20261210-175748_clean_fm_moge2_vitl_kitti_dev` | completed, clean | `e13d8d6f63b7` |
| 5.5 | metric-FM depth | `20261210-172357_clean_fm_unidepth_v2_vitl_kitti_dev` | completed, clean | `59f4a378789b` |
| 5.5 | metric-FM depth | `20261210-171550_clean_fm_unidepth_v2_vitl_none_dev` | completed, clean | `f12d46f2d9ed` |
| 5.5 | metric-FM depth | `20261210-173203_clean_fm_depth_pro_kitti_dev` | completed, clean | `b9b753c61010` |
| 1.2 | candidates | `20261208-120834_clean_e1_candidates_eigen_l3` | completed, clean | `e7978cc5797b` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-095319_clean_unidepth_v2_vitl_none_a25pad` | completed, clean | `8f534498d928` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-095204_clean_unidepth_v2_vitl_none_a25` | completed, clean | `c886456c0e6c` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-095033_clean_unidepth_v2_vitl_kitti_a25pad` | completed, clean | `a6cfcb95769f` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-094916_clean_unidepth_v2_vitl_kitti_a25` | completed, clean | `202b47fded95` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-094833_clean_dav2_metric_vkitti_vits_none_a43` | completed, clean | `fa2c44890784` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-094732_clean_dav2_metric_vkitti_vits_none_a2` | completed, clean | `ca7d1fb11deb` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-094551_clean_dav2_metric_vkitti_vits_none_full` | completed, clean | `3a0f5d97fde1` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-094007_clean_depth_pro_none_a43` | completed, clean | `da973739bfb4` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-093423_clean_depth_pro_none_a2` | completed, clean | `5f1b0cd80ac0` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-092838_clean_depth_pro_none_full` | completed, clean | `93a6a3097b21` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-092254_clean_depth_pro_kitti_a43` | completed, clean | `9c207a3f94fb` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-091710_clean_depth_pro_kitti_a2` | completed, clean | `58de39f78672` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-091123_clean_depth_pro_kitti_full` | completed, clean | `90f0e6ec9083` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-090921_clean_moge2_vitl_none_a43` | completed, clean | `f1437baea0cb` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-090720_clean_moge2_vitl_none_a2` | completed, clean | `b6f5e1253bec` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-090517_clean_moge2_vitl_none_full` | completed, clean | `16a5e3512999` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-090314_clean_moge2_vitl_kitti_a43` | completed, clean | `35ad760de16f` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-090113_clean_moge2_vitl_kitti_a2` | completed, clean | `4b4be29648c8` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085909_clean_moge2_vitl_kitti_full` | completed, clean | `d97464f4d02a` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085811_clean_unidepth_v2_vitl_none_a43` | completed, clean | `eba10eebd71c` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085705_clean_unidepth_v2_vitl_none_a2` | completed, clean | `02784d32a924` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085515_clean_unidepth_v2_vitl_none_full` | completed, clean | `201a4007a398` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085416_clean_unidepth_v2_vitl_kitti_a43` | completed, clean | `faabd1be2284` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085310_clean_unidepth_v2_vitl_kitti_a2` | completed, clean | `1275a6f635df` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-085117_clean_unidepth_v2_vitl_kitti_full` | completed, clean | `70205a815754` |
| 1.2 | flow plane (M4) | `20261209-173514_clean_flow_plane_test` | completed, clean | `d1c0585ba404` |
| 1.0 | candidates | `20261204-102002_candidates_l3` | completed, clean | `68fe9184eafd` |
| 1.0 | GT legacy_v1 | `20261204-105555_gt_legacy_v1` | completed, clean | `35ec8f0ee358` |
| **181.3** | total | 39 runs | | |

## B. Preliminary runs whose clean re-run was verified byte-identical

The verified byte-identity covers the depth arrays. For the four `fm_*_dev` runs of 2026-12-10, the
12,772 npy files match their `clean_fm_*_dev` copies (`docs/fm_road_scale_check_results.md`). For the 25
E1 `e1crop_*` / `e1full_*` runs, the files match their `clean_*` copies (`outputs/clean_runs_e38bf6e.txt`).

| Size (GB) | Kind | Run directory (`outputs/…`) | Status | manifest.json SHA256 (first 12) |
|---|---|---|---|---|
| 5.5 | metric-FM depth | `20261210-113409_fm_moge2_vitl_kitti_dev` | completed, dirty | `2e9e66fe8848` |
| 5.5 | metric-FM depth | `20261210-110059_fm_unidepth_v2_vitl_kitti_dev` | completed, dirty | `2b91c3c765be` |
| 5.5 | metric-FM depth | `20261210-105259_fm_unidepth_v2_vitl_none_dev` | completed, dirty | `44de63fe6456` |
| 5.5 | metric-FM depth | `20261210-110859_fm_depth_pro_kitti_dev` | completed, dirty | `0c27010a1c8e` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-083024_e1crop_unidepth_v2_vitl_none_a25pad` | completed, dirty | `41bcdf45ff21` |
| 1.2 | metric-FM depth (E1 crop) | `20261208-082848_e1crop_unidepth_v2_vitl_kitti_a25pad` | completed, dirty | `553d1e941ea2` |
| 1.2 | metric-FM depth (E1 crop) | `20261207-193042_e1crop_unidepth_v2_vitl_none_a25` | completed, dirty | `bc10bd015b5f` |
| 1.2 | metric-FM depth (E1 crop) | `20261207-192906_e1crop_unidepth_v2_vitl_kitti_a25` | completed, dirty | `e32107bcb546` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-095102_e1crop_dav2_none_a43` | completed, dirty | `22664fea3996` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-094525_e1crop_depth_pro_none_a43` | completed, dirty | `0bdc9b10fdda` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-093948_e1crop_depth_pro_kitti_a43` | completed, dirty | `60310d735739` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-093749_e1crop_moge2_vitl_none_a43` | completed, dirty | `514803a1c88a` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-093548_e1crop_moge2_vitl_kitti_a43` | completed, dirty | `22534545bd8f` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-093450_e1crop_unidepth_v2_vitl_none_a43` | completed, dirty | `1afe1a10505d` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-093351_e1crop_unidepth_v2_vitl_kitti_a43` | completed, dirty | `e3ba522d7df9` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-093249_e1crop_dav2_none_a2` | completed, dirty | `d0fdda903a37` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-092709_e1crop_depth_pro_none_a2` | completed, dirty | `12255d04d9a8` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-092128_e1crop_depth_pro_kitti_a2` | completed, dirty | `0b6348bcb05c` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-091928_e1crop_moge2_vitl_none_a2` | completed, dirty | `7730ca00f623` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-091727_e1crop_moge2_vitl_kitti_a2` | completed, dirty | `0d7cfac6d7c7` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-091621_e1crop_unidepth_v2_vitl_none_a2` | completed, dirty | `ddc2d6c2e65a` |
| 1.2 | metric-FM depth (E1 crop) | `20261205-091505_e1crop_unidepth_v2_vitl_kitti_a2` | completed, dirty | `ea23a65aabfb` |
| 1.2 | metric-FM depth (E1 full) | `20261204-213235_e1full_dav2_metric_vkitti_vits_none` | completed, dirty | `3cf6585565cb` |
| 1.2 | metric-FM depth (E1 full) | `20261204-212658_e1full_depth_pro_none` | completed, dirty | `06e53c201da0` |
| 1.2 | metric-FM depth (E1 full) | `20261204-212121_e1full_depth_pro_kitti` | completed, dirty | `8ea40be2cbed` |
| 1.2 | metric-FM depth (E1 full) | `20261204-211920_e1full_moge2_vitl_none` | completed, dirty | `9ffa2973ee60` |
| 1.2 | metric-FM depth (E1 full) | `20261204-211720_e1full_moge2_vitl_kitti` | completed, dirty | `1094e8899976` |
| 1.2 | metric-FM depth (E1 full) | `20261204-211534_e1full_unidepth_v2_vitl_none` | completed, dirty | `914351ed7271` |
| 1.2 | metric-FM depth (E1 full) | `20261204-211341_e1full_unidepth_v2_vitl_kitti` | completed, dirty | `6c26e2b92486` |
| **52.1** | total | 29 runs | | |

## C. Other preliminary, failed or manifest-less runs (no byte-identity check recorded)

| Size (GB) | Kind | Run directory (`outputs/…`) | Status | manifest.json SHA256 (first 12) |
|---|---|---|---|---|
| 5.4 | GT cache | `20261208-145332_gt_cache_test` | completed, dirty | `d75a0dce1474` |
| 4.5 | optical flow | `20261209-120848_flow_secondary_kitti_test_g1` | failed, dirty | `83c9a139c5b2` |
| 2.7 | optical flow | `20261209-140332_flow_secondary_kitti_test_g1` | no manifest | `-` |
| 1.2 | sequence inputs | `20261208-201354_seq_inputs_eigen697` | completed, dirty | `83463248e93c` |
| 1.2 | candidates | `20261208-112501_e1_candidates_eigen_l3` | completed, dirty | `d6b08273797f` |
| 1.2 | optical flow | `20261209-115337_flow_secondary_kitti_test_g1` | failed, dirty | `e78f23a67e47` |
| 1.2 | flow plane (M4) | `20261209-121745_flow_plane_test` | completed, dirty | `ff0577eb50c2` |
| 1.0 | candidates | `20261204-101335_candidates_l3` | completed, dirty | `f15eb6c4e010` |
| 1.0 | metric-FM depth | `20261204-113620_fm_dav2_metric_vkitti_vits_none_mgrepro` | completed, dirty | `a1572cb1c92e` |
| 1.0 | metric-FM depth | `20261204-113445_fm_dav2_metric_vkitti_vits_none` | completed, dirty | `3ba6b649c323` |
| 1.0 | metric-FM depth | `20261204-113305_fm_unidepth_v2_vitl_none` | completed, dirty | `5d9129ab07f9` |
| 1.0 | GT legacy_v1 | `20261204-105414_gt_legacy_v1` | completed, dirty | `097f909621ae` |
| **22.6** | total | 12 runs | | |
