# α'-0 开发记录

计划：`docs/alpha/alpha0_plan.md` v2.2（737e1c7；初版 v2.1 见 1396f21，D-A34）。配置：`configs/experiments/alpha0_v1.yaml`。

## 2026-12-21 数据（第二步下载，用户一次性批准）

- vKITTI2：`vkitti_2.0.3_rgb.tar` 7,532,472,320 B，SHA256 `a9e32385…025f`；`vkitti_2.0.3_depth.tar` 8,145,715,200 B，
  SHA256 `ec67537b…3079`。两个 tar 保留在 `E:/research/datasets/vkitti2/download/`。只解包 Camera_0 的
  clone / fog / rain（5 个场景 × 3 个变体），rgb 和 depth 各 6,378 帧，与 textgt 一致。
- AV2 train 100 段（`av2_train_alpha0_files.csv`）：47,828 个文件，25,399,615,946 B，逐个文件核对字节数，0 个不符；
  s5cmd 错误日志为空。只下载了清单内的 train 文件，没有触碰 val / test 或 nuScenes。

## 2026-12-21 冒烟（未提交的代码，工作区不干净，仅作冒烟）

范围：KITTI `2011_09_26_drive_0005_sync`（154 帧）；DDAD dev `000000`（50 帧）；AV2 train 前 5 段（782 次扫描）；
vKITTI2 `Scene01_clone`（447 帧）。汇总：`outputs/20261221-134010_alpha0_smoke_checks/smoke_summary.json`。

| 阶段 | 运行目录 | 结果 |
|---|---|---|
| 帧表 | `outputs/20261221-123323_alpha0_frames_smoke` | completed |
| 掩码 AV2 整幅 | `outputs/20261221-123331_alpha0_masks_av2_full_smoke` | completed |
| 掩码 AV2 底部横幅 | `outputs/20261221-123528_alpha0_masks_av2_bottom_smoke` | completed |
| 掩码 vKITTI2 | `outputs/20261221-125719_alpha0_masks_vkitti2_full_smoke` | completed |
| token 缓存 | `…125737_kitti`、`…125827_ddad`、`…125911_av2`、`…130204_vkitti2`（`alpha0_cache_*_smoke`） | completed；GT guard 无拦截 |
| 特征 | `…130335_kitti`、`…130356_ddad`、`…130425_vkitti2`、`…131658_av2`（整幅）、`…132852_av2`（底部） | completed |
| 标签 | `…133437_kitti`、`…133527_ddad`、`…133546_av2`、`…133609_vkitti2` | completed |
| 训练（目标 DDAD，2 epoch，含 4 个消融） | `outputs/20261221-134058_alpha0_train_ddad_smoke` | completed |
| 评估（`--smoke`：4 帧伪场景，k = 10，20 次划分） | `outputs/20261221-134129_alpha0_eval_ddad_smoke` | completed；只验代码路径，数值无意义 |

更早的 `…123655_av2`、`…123955_kitti`、`…124046_ddad` 缓存，`…124145`、`…124217` 特征和 `…133742` 训练是同一轮冒烟中
修 bug 之前的运行，作废，不引用。

**第 6.3 节必检项：**
- (a) AV2 竖幅掩码：整幅缩放的路面占比中位数 0.32，F1 回退 0 / 782；底部 16:9 横幅占比 0.057，回退 27 / 782（3.5 %），
  叠加图上近处路面大块漏检。按计划选整幅（`av2_mask_mode: full`）。
- (b) |t_C − t_L|：9.0–11.0 ms（中位数 10.0 ms），50 ms 护栏丢弃 0 / 782。位姿链单元测试（直行、匀速转弯）通过。
- (c) E 盘冷读（`FILE_FLAG_NO_BUFFERING`，绕过系统缓存，2.49 GB 的 AV2 token 文件）：顺序 3.3 GB/s，随机整帧 4.3 GB/s；
  每 epoch 约 100 GB 的读取约 25–35 s，不是瓶颈，维持 Q4 的全 1,536 维。
- (d) vKITTI2 H_cal：物体框算法 1.650 m，稠密深度拟合平面中位数 1.639 m（IQR 0.4 mm），差 1.1 cm < 5 cm。只覆盖
  `Scene01_clone`；全量时对 15 组都算。
- (e) 每帧耗时：见下。

**与前置核查的一致性：** KITTI、DDAD 缓存的深度与 D-A33 推理逐像素相同（最大差 0.0 m，204 / 204 帧）；
KITTI 重算的 d̂ 与 D-A33 signals 逐帧相同；KITTI、DDAD 的 d* 与 D-A33 eval 逐帧相同。

**每帧耗时（冒烟实测）与全量推算：**
- GPU token 缓存（不含模型加载）：KITTI 0.091 s、DDAD 0.167 s、AV2 0.174 s、vKITTI2 0.081 s；显存峰值 6.9–7.2 GB。
  全量约 1.8 h。AV2 掩码 0.15 s/帧，约 0.7 h。
- CPU 特征（6 进程墙钟）：KITTI 0.11 s、DDAD 0.52 s、AV2 0.91 s、vKITTI2 1.68 s；全量约 8.6 h（AV2 4.0 h，vKITTI2 3.0 h）。
- 标签（墙钟）：KITTI 0.31 s、DDAD 0.33 s、AV2 0.026 s、vKITTI2 0.15 s；全量约 2.9 h。
- 训练：冒烟每 epoch 约 700 帧/s。全量每个目标折约 37,000 帧，每 epoch 约 1–2 min【推测】；每折 2 个 OOF 头、最终头、
  r̂ 和 4 个消融，三折合计约 12–18 h（上限，早停会缩短）【推测】。

**与计划 v2.1 的偏差（送审）：**
1. AV2 `ring_front_center` 有明显径向畸变（k1 −0.244、k2 −0.206、k3 0.322，图像角上约 14 %），先去畸变成同一 K 的针孔图像，
   再进入掩码、模型和 LiDAR 投影。计划没有写这一步。
2. 机型平衡用损失权重实现（每个训练机型的总权重相等，每个 batch 只含一个机型），配置键改为 `rig_balance: loss_weights`。
3. AV2 的 F1 采样步长从 3 改为 4（约 64,000 个路面点）：步长 3 时 LMedS 单帧 8 s。
4. QFR / EDS 的不确定度取 U = 1 / conf；EDS 的梯度算子原文未写，用中心差分（τ = 0.2，3 × 3 窗口）。
5. 评估脚本的 `--smoke` 把每组切成 4 帧的伪场景，只为走通代码路径；正式运行不允许（冒烟训练只能配 `--smoke` 评估）。

**测试：** `tests/test_alpha0.py` 20 个全部通过（mg-ff3d 和 mg-repro）。全套测试在 mg-repro 下 646 通过、1 失败：
`test_e3_ddad_inference.py::test_guard_blocks_lidar_and_scene_json` 在同一进程里排在 `test_alpha_pre.py` 之后会失败
（后者导入了 `metric_grounding.eval`，触发 guard 的"评估代码已导入"检查）；单独运行通过。这是已提交文件之间的顺序依赖，
不是本次改动引入的。

## 2026-12-21 复审修订（用户 2026-12-21 审阅冒烟后提出的 5 项）

冒烟 6.3 (a)–(e) 经用户确认通过；偏差 1、3、4、5 批准，偏差 2 按下面第 1 条重做。

1. **机型平衡（严重 bug，已修）：** 原实现在单机型 batch 上乘常数权重，pinball 和 BCE 除以 `w.sum()` 后被精确约掉，
   验证损失也按帧数加权，实际上等于按帧数加权（KITTI 主导）。现在每次参数更新累积每个训练机型各一个 batch，等权平均；
   早停用各机型验证平均损失的等权平均（`alpha0/training.py`，配置 `rig_balance: per_step_one_batch_per_rig`）。
   r̂ 的 minibatch 损失改为除以 batch 大小（无偏）。单测：两机型 2,000 / 50 帧、目标 0 / 10 时参数收敛到 5（按帧加权约 0.24）。
2. **vKITTI2 切分泄漏（已修）：** 85 / 15 和两折 OOF 按物理场景切分，同一场景的 clone / fog / rain 同侧（4 训练 / 1 验证；2 / 2）。
3. **保守度口径（已修）：** `eval/scene_cov.py` 只在 s 有限的接受障碍物帧上取中位数，原始行的漏检帧不再计入。
4. **辅报（已补）：** 训练阶段的 k = 0 零样本标定（`summary.json` 的 `zero_shot`）；评估阶段的 `zero_shot.csv`、
   `within_scene_auroc.csv`、`by_distance_and_empty.csv`。另补上计划第 2.4 节漏做的"只给 H_cal"消融（`h_cal_only`）。
5. **文档：** 计划升到 v2.2（第 12 节补记偏差和实现细节）；起草 `docs/alpha/alpha0_preregistration.md`。
   另加入口闸门：正式训练和评估要求已提交的预注册；`--smoke` 只接受冒烟的特征和标签运行。

修订后的冒烟（只验代码路径）：训练 `outputs/20261221-170729_alpha0_train_ddad_smoke`（含 5 个消融），
评估 `outputs/20261221-170759_alpha0_eval_ddad_smoke`（三个新 CSV 都写出）。`…170412`、`…170457`、`…170518` 训练和
`…170548`（失败）、`…170602` 评估是修订过程中的中间运行，不引用。测试：`tests/test_alpha0.py` 27 个全部通过（mg-ff3d、mg-repro）。

## 2026-12-21 至 12-23 正式运行（预注册第 3 节，commit 737e1c7，干净）

- 步骤 1–4（12-21 17:24 至 12-22 03:38）：
  - 帧表 `outputs/20261221-172445_alpha0_frames`；
  - 掩码 `…172455_alpha0_masks_av2_full`、`…180110_alpha0_masks_vkitti2_full`；
  - 缓存 `…180505` kitti、`…183829` ddad、`…185619` av2、`…194225` vkitti2；
  - 特征 `…195154` kitti、`…201226` ddad、`…203757` av2、`20261222-002434` vkitti2；
  - 标签 `20261222-022453` kitti、`…031356` ddad、`…032517` av2、`…033121` vkitti2；
  - H_cal 复核 `20261222-033730_alpha0_smoke_checks`：15 组，0 组超过 5 cm，最大差 1.4 cm（`Scene02_clone`，0.0141 m）。
- 步骤 5 的两次技术中断（同一配置重跑，中断的目录原样保留，没有 manifest，不算结果，没有在目标机型上评估过）：
  - `20261222-033835_alpha0_train_kitti`：05:32 中断，与 Claude 桌面应用重启同时；
  - `20261222-133212_alpha0_train_kitti`：15:12:31 之后中断，进程消失，没有报错，应用在 15:16:13 重启。
  - 之后由用户在自己的 cmd 窗口启动，没有再中断。
- 训练不是逐位确定的：同一种子的三次 KITTI 折训练，验证损失从 OOF 头第 3–6 个 epoch 起分开。
- 步骤 5–6 的正式运行和结果见 `docs/alpha/alpha0_results.md`。判定：不通过（A1 三个机型都过，A2、A3 都不过；A4 0 / 3）。
