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

## 2. dev GPU（2026-12-15 11:03 起，干净提交 722dd55）

驱动脚本 `outputs/r2_dev_gpu.sh`（git 忽略），7 个运行串行，日志 `outputs/r2_dev_gpu.log`。运行目录在完成后补入此表。

| 变体 | 模式 | 运行 |
|---|---|---|
| depth_pro_none | full | `outputs/20261215-110325_r2_kitti_depth_pro_none_full_dev`（dirty False） |
| moge2_vitl_none | full | `outputs/20261215-115315_r2_kitti_moge2_vitl_none_full_dev` |
| dav2_metric_vkitti_vits_none | full（mg-repro） | `outputs/20261215-121030_r2_kitti_dav2_metric_vkitti_vits_none_full_dev` |
| unidepth_v2_vitl_none | flip_only，源 `20261210-171550` | `outputs/20261215-122525_r2_kitti_unidepth_v2_vitl_none_flip_only_dev` |
| unidepth_v2_vitl_K | flip_only，源 `20261210-172357` | `outputs/20261215-123412_r2_kitti_unidepth_v2_vitl_kitti_flip_only_dev` |
| depth_pro_K | flip_only，源 `20261210-173203` | `outputs/20261215-124302_r2_kitti_depth_pro_kitti_flip_only_dev` |
| moge2_vitl_K | flip_only，源 `20261210-175748` | `outputs/20261215-130903_r2_kitti_moge2_vitl_kitti_flip_only_dev` |

全部 completed、3193 帧、GT guard 0 次拦截；13:18 结束。flip_only 的 4 个运行逐文件核对了 V0 signals
`input_sha256.json` 记录的源深度哈希（脚本在不一致时中止），即 T0-a 在推理阶段已通过一次。

**脏标记**：除第一个外，6 个运行的 manifest `git.dirty = True`。原因：运行期间工作树里新增了 CPU 端代码（未跟踪文件）
并修改了本日志；推理脚本未改动，SHA256 `228ae84d…ecc3af` 与 722dd55 中的版本相同（2026-12-15 14:40 核对）。
用户决定（2026-12-15 14:41，"1A"）：保留这 6 个运行并在此注明；它们只用于冻结 dev 常数，不进 test 结果表。

## 3. CPU 端代码（2026-12-15，GPU 运行期间编写；用户"2提交"后提交）

- `scripts/run_r2_kitti_road_scale.py`、`run_r2_kitti_signals.py`、`run_r2_kitti_eval.py`、`run_r2_kitti_analysis.py`、
  `export_r2_ddad_combo.py`，`src/metric_grounding/eval/r2_rules.py`；测试 `tests/test_r2_rules.py`（7）、
  `tests/test_r2_kitti_scripts.py`（8），全部通过（mg-repro）。
- `run_r2_kitti_signals.py --dev-f1 VARIANT=RUN`：DA-V2 的 dev F1 运行在提交之后才产生，config 中该项仍为 TBD；
  用这个参数传入并记进运行的 config.yaml，路径随预注册一起写回 config。
- 预跑 `outputs/20261215-110952_r2_ddad_combo_prelim`（脏树）：用 R1 官方 dev 输入重建的 D-uncal 特征，
  leave-one-scene-out AUROC 0.7436446772893546，与 R1 `monitor.csv` 同一行逐位相等（差 0.0）。正式导出在干净提交上重跑。
