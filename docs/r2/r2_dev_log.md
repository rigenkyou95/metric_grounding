# R2 开发日志（KITTI dev，计划 `docs/r2/r2_kitti_plan.md`）

每次 R2 运行（含冒烟测试）和每个选择都记在这里，让试过的配置数可见（CLAUDE.md 6.1）。
时间为日本时间。

## 1. 冒烟测试（2026-12-15，脏树：计划与推理脚本未提交）

`scripts/run_r2_kitti_inference.py --limit 5`，dev 前 5 帧（`2011_09_26_drive_0005_sync/0000000000–0004`）：

| 运行 | 模式 | 结果 |
|---|---|---|
| `outputs/20261215-110106_r2_kitti_depth_pro_none_full_dev_smoke5` | full | 完成；单帧 ≈ 0.45 s + 翻转 0.45 s |
| `outputs/20261215-110132_r2_kitti_moge2_vitl_kitti_flip_only_dev_smoke5` | flip_only，源 D-A16b，哈希对照 V0 signals 的 `input_sha256.json` | 完成；5 个源文件哈希全部一致 |
| `outputs/20261215-110150_r2_kitti_unidepth_v2_vitl_kitti_full_dev_smoke5` | full，level 9，参照 D-A16b `20261210-172357` | 完成；5 帧深度与参照逐字节相同 |
| `outputs/20261215-110210_r2_kitti_dav2_metric_vkitti_vits_none_full_dev_smoke5`（mg-repro） | full | 完成 |

冒烟运行只用于检查脚本，不进入任何分析。
