# 预注册：α'-0 留一机型实验（KITTI、DDAD、AV2 三个目标机型）

**状态：** 草稿，待你批准（2026-12-21）。经你批准并提交后生效。正式的训练和评估入口
（`scripts/run_alpha0_train.py`、`scripts/run_alpha0_eval.py`）在以下条件都满足时才会启动（`src/metric_grounding/utils/prereg.py`）：
- 本文件已提交，且工作区里没有改动；
- 工作区干净；
- 下面声明的配置 SHA256 与盘上的配置一致。

config_sha256: 31c69e8f90b7acd18f742f33f0af4da160d5ac2ecc22855b68b32f6db2cbfbd1  configs/experiments/alpha0_v1.yaml

## 1. 冻结的内容

- 计划：`docs/alpha/alpha0_plan.md` v2.2，包括：
  - 第 1 节：损失和两种保证形式；
  - 第 2、3 节：方法、对照和消融；
  - 第 4 节：指标；
  - 第 6.1 节：判定规则 A1–A4 和结论规则；
  - 第 12 节：冒烟后经你批准的偏差。
- 配置：`configs/experiments/alpha0_v1.yaml`（上面的 SHA256）。它固定了：
  - 主口径半宽 1.0 m（1.5 m 作敏感性行）；
  - α = 0.10，k = 20，β = 0.10；
  - 200 次划分，种子 20261208；
  - 拒识率 0 / 10 % / 20 %，τ_clear 20 m（10 m 作敏感性）；
  - 头和训练的全部超参、5 个消融、GBDT 超参；
  - 三个折：
    - 目标 KITTI ← DDAD + AV2；
    - 目标 DDAD ← KITTI + AV2 + vKITTI2；
    - 目标 AV2 ← KITTI + DDAD + vKITTI2。
- 代码：提交本文件的那个 commit。每次运行的 manifest 都记录 commit 和 dirty 标志。

## 2. 冻结前已经看过的东西（如实列出）

- **KITTI 和 DDAD 的场景池不是未见数据。** α' 前置核查（D-A33）在同一批帧上算过 d̂ 和 d\*，并据此选定了：
  - 通道半宽 1.0 m；
  - MapAnything 单视图作骨干。
  
  α'-0 是开发期实验，最终的未见测试集（AV2 val 等）另行规划。
- **冒烟（`docs/alpha/alpha0_dev_log.md`）读过以下标签：**
  - KITTI `2011_09_26_drive_0005_sync`（154 帧）和 DDAD `000000`（50 帧）。用途有两个：
    - 与 D-A33 做一致性回归，结果逐帧相同；
    - 走通训练和评估的代码路径。冒烟评估用 4 帧伪场景，数值没有意义。
  - AV2 前 5 段和 vKITTI2 `Scene01_clone`。用途是做冒烟标签和训练。
  
  冒烟数字没有用于选择任何配置或阈值。
- **冒烟后的选择都出自冒烟必检项，与留出结果无关：**
  - AV2 掩码取整幅，依据是叠加图和 F1 回退率；
  - AV2 的 F1 步长取 4，依据是耗时。

## 3. 运行程序（只跑一次）

在包含本文件的干净 commit 上，GPU 和 CPU 阶段串行执行：
1. `run_alpha0_frames.py`：AV2 100 段的帧表和 vKITTI2 的 15 组。
2. GPU 阶段：
   - `run_alpha0_masks.py`：AV2 用 `--mode full`，另跑 vKITTI2；
   - `run_alpha0_cache.py`：四个机型。
   
   约 2.5 h。
3. CPU 阶段：
   - `run_alpha0_features.py`：四个机型，约 8.6 h；
   - `run_alpha0_labels.py`：四个机型，约 2.9 h。
4. `run_alpha0_smoke_checks.py`：用全量的帧表和掩码，对 vKITTI2 全部 15 组复核 H_cal（第 6.3 节 (d)）。
   相差 > 5 cm 时停下报告，不进入训练。
5. `run_alpha0_train.py --target {kitti, ddad, av2} --preregistration docs/alpha/alpha0_preregistration.md`：
   三个折各跑一次，合计约 12–18 h【推测】。
6. `run_alpha0_eval.py ... --preregistration docs/alpha/alpha0_preregistration.md`：三个折各跑一次，得到 `decision.json`。

## 4. 判定

- 按计划第 6.1 节由 `decision.json` 机械给出，你不再修改门槛。判定包括：
  - A1a、A1b、A2、A3 逐目标机型；
  - A4 单独判定。
- 结论：
  - **通过：** 三个机型上 A1–A3 都过；
  - **部分通过：** 两个机型上 A1–A3 都过，第三个机型只有 A2 不过。此时交你决定；
  - **不通过：** 其他情况。按 D-A27.5 不抢救。
- 辅报不参与判定，照实报告：
  - k = 0 零样本；
  - 场景内 AUROC；
  - 距离箱、FM 空通道帧上的分布；
  - 1.5 m 敏感性；
  - 消融。

## 5. 偏离

- 技术故障（崩溃、断电、磁盘）用同一配置续跑或重跑，并在开发记录里写明。
- 任何配置或代码的实质改动都会生成新版本：
  - 配置另存为 `alpha0_v2.yaml`；
  - 另写一份新的预注册。
  
  所有在目标机型上跑过的版本都要报告。
