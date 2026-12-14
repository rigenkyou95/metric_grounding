# R1 → R2：v2 假设清单（DDAD 开发集，探索性）

状态：**已确认提交（2026-12-15，用户回复"T1选A并提交"）**。写于看 DDAD test 之前（R1 计划步骤 D）。提交后此文件不再修改；
步骤 E（DDAD test 描述性对照）之后若要改，另起一节并标"看过 DDAD test 后的修改"。
证据全部来自 DDAD 开发集（75 场景、6,350 帧），见 `docs/r1/r1_ddad_results.md` 与
`outputs/20261215-022711_r1_ddad_analysis_dev`；它们是**探索性**的（D-A23.4），这里只提出要在新数据上确认的规律。
下面的阈值是给 R2 预注册的**建议值**，R2 预注册文件经你批准后才生效。

步骤 E 的闸门（`utils/r1_inputs.gate_test`）读取下面这一行；R1 配置改动后此行必须同步更新并重新提交：

config_sha256: 73e077da87e79d2f71c99d5ac4417216f595b22365d3f70e9cef05e39bc1dddb  configs/experiments/r1_ddad_explore.yaml

---

## 1. 记号

- 每个数据集分 dev 与 test。KITTI：dev = V0 的 7 个开发 drive（3,193 帧），test = Eigen test 697 帧（28 个 drive，
  按 drive 做 cluster bootstrap）。
- 7 个变体同 E3（UniDepthV2-L ± K、Depth Pro ± f、MoGe-2-L ± fov、DA-V2 Metric VKITTI Small）；D-cal / D-uncal 定义同
  R1 计划第 1 节。每个条件的"最好模型" = 该数据集 dev 上平均 AbsRel 最低者。
- b_m = 帧级 median log(pred / gt)（尺度偏差，GT 计算）；ρ(m, r) = dev 平均 AbsRel(r) / dev 平均 AbsRel(m)（单参考的
  精度比）；单参考分歧 = S3 网格上 median |log(m / r)|。
- 标签见第 4 节；"可监测" = AUROC ≥ 0.70 且 cluster CI 下界 > 0.60（同 E3 C1、R1 T1'）。

## 2. 假设

### H2（主规律）单参考规律：分歧信号测的是到参考模型的距离

- 内容：用参考模型 r 的分歧监测模型 m 的失败，效果由参考相对 m 的精度决定；r 明显更准时有效，r 更差时无效或反向。
- DDAD dev 证据【已核实，`summary.json` 的 `pair_law`】：42 个有序对（q80）Spearman(ρ, AUROC) = −0.78（只算跨架构的 36 对：−0.78；AbsRel > 0.15 标签 30 对：−0.64）；ρ < 0.5 的
  7 对全部 ≥ 0.80（0.805–0.983）；ρ ≥ 1 的 21 对中位 0.557，10 对 ≤ 0.55。（分箱是看过委员会表后定的。）
- R2 检验（建议）：ρ 在 KITTI dev 上算，AUROC 在 KITTI test 上算。
  - H2a：42 对的 Spearman(ρ, AUROC) ≤ −0.5，且 drive bootstrap CI 上界 < 0。
  - H2b：ρ < 0.5 的每一对 AUROC ≥ 0.80（KITTI dev 上这类对少于 3 个时记"无法判定"）。
  - H2a 不成立 → 主规律不复现 → R2-kill（与 `replanning_after_e3.md` 第 6 节一致：停止扩数据集）。
- 机制说明（描述性，不检验）：失败 ≈ |b_m| 大，分歧 ≈ |b_m − b_r|。b_r ≈ 0 或在另一侧时分歧随失败增大；b_r 与 m 的失败
  同向且至少同样强时反转（DDAD：UniDepthV2 RGB 以 MoGe-2 无 fov 为参考 0.169）。

### H3（决定无标定结论）D-uncal 的可监测性能否跨数据集迁移

- 内容：DDAD 上 D-uncal 最好模型（UniDepthV2 RGB）的组合 AUROC 0.744 [0.669, 0.813]，全部来自反向使用无标定委员会
  （s3u、s6p 系数为负；去掉后 0.564 [0.471, 0.654]），即依赖 Depth Pro 无 f、MoGe-2 无 fov 在 DDAD 上稳定偏浅
  （−0.25、−0.27）、DA-V2 偏深（+0.12）。【已核实】
- R2 检验（建议）：
  - H3a（偏差符号，KITTI dev，GT 计算，看 test 前完成）：Depth Pro 无 f、MoGe-2 无 fov 的 median b < 0，DA-V2 的 > 0。
  - H3b（迁移）：用 **DDAD dev 拟合、系数冻结**的 D-uncal 组合，在 KITTI test 上监测 UniDepthV2 RGB：AUROC ≥ 0.70 且 CI 下界
    > 0.60 → "无标定监测可迁移"；AUROC < 0.60 → "不可迁移"。另报 KITTI dev 拟合的组合作第二行。
  - H3b 不成立时的结论：无标定时没有一般可用的 GT-free 监测；论文中 D-uncal 部分写成"请提供标定"，主规律 H2 不受影响。
  - H3b 不成立是否算 R2-kill：R2 预注册时由用户定。我的建议是不算（只收窄 D-uncal 部分，H2a 才是 kill）；但
    `replanning_after_e3.md` 第 6 节的 R2-kill 例子包含"无内参行 AUROC < 0.70"，两者需要在 R2 预注册里统一。
- 预期【推测】：若 H3a 的符号在 KITTI 上翻转，H3b 应当反向（AUROC < 0.5），这本身就是"相对标定不迁移"的证据。

### H4 有标定最好模型的剩余失败是共同模式，分歧类信号看不到

- DDAD dev【已核实】：UniDepthV2 + K 的 q80 失败 66 % 为结构型；尺度对齐后误差与其他模型（除 MoGe-2 + fov）的 Spearman
  0.69–0.99；D-cal 全部信号组合 0.655 [0.577, 0.730]，S3 0.493。
- R2 检验（建议，条件式）：若 KITTI dev 上 D-cal 最好模型的 q80 失败 ≥ 50 % 为结构型，则 KITTI test 上：其 D-cal 组合 AUROC
  < 0.70，且其尺度对齐后误差与至少 3 个其他变体的 Spearman ≥ 0.5。若 KITTI dev 上它的失败主要是尺度型（E1 显示 KITTI 全幅
  输入下带 K 的模型普遍偏浅 8–14 %），H4 记"不适用"，改按 H2 看它能否被更准的参考监测。

### H5 仿射型失败由分歧的结构部分监测，不需要更准的参考

- DDAD dev【已核实】：MoGe-2 + fov 的 q80 失败 63 % 仿射型（近处偏深 +0.20，远处偏浅 −0.24）；分歧结构部分与任意参考
  AUROC 0.67–0.75。
- R2 检验（建议，条件式）：对 KITTI dev 上 q80 失败 ≥ 50 % 为仿射型的变体，KITTI test 上与 D-cal 最好模型的分歧结构部分
  AUROC ≥ 0.70。没有这样的变体时记"不适用"。

### H1（可信边界）有标定时粗失败罕见，无标定时不罕见

- DDAD dev【已核实】：AbsRel > 0.15 的帧比例，UniDepthV2 + K 1.4 %，UniDepthV2 RGB 24.4 %（17 倍）。
- **KITTI Eigen test 不能作为 H1 的干净确认**：E1 已在这 697 帧上报告过 7 个变体的整体精度与 oracle 尺度
  （`docs/e1_4_results.md`），且在 KITTI 全幅输入上 UniDepthV2 + K（AbsRel 0.112）比 RGB（0.088）差；E1 的 UniDepthV2 包装还没有
  设 `resolution_level`（E2-0）。建议：H1 在 KITTI 上只作描述，确认留给尚未看过的数据（R3）。阈值建议：最好 D-cal 模型 < 5 %，
  且 D-uncal 最好模型 ≥ 3 倍。

### 次要（描述性，R2 报告但不作判据）

- H6 σ：UniDepthV2 σ 帧内与 |log 误差| 的 Spearman 中位 ≤ 0（DDAD dev：带 K −0.144，RGB −0.044）；帧平均 σ 与 |log s*| 的
  |Spearman| < 0.2（DDAD：−0.014、+0.047）。
- H7 场景级：交叉拟合 CRC 下，帧级规则的接受比例不低于前 N 帧场景规则（DDAD dev：所有组合信号行成立）。KITTI 每个 drive
  在 Eigen test 中只有约 25 帧，场景级分析在 KITTI 上很弱。

## 3. 已经看过的数据（防止把"看过的"当确认）

| 数据 | 看过什么 | 对 R2 的影响 |
|---|---|---|
| DDAD dev | 全部 R1 分析 | 只用于提出假设 |
| DDAD test | E3 全部信号与评估（E3 官方结果） | 步骤 E 只作描述性对照 |
| KITTI dev（V0 的 7 个 drive） | V0：S1、S3 等信号与失败标签 | 用来冻结 ρ、q80 阈值、最好模型、组合系数 |
| KITTI Eigen test | E1：7 个变体在全幅输入上的整体精度与 oracle 尺度；E2-0：DIMED 2:1 视图（652 帧）上 UniDepthV2 / MoGe-2 / Depth Pro ± K 的尺度统计；**没有算过任何监测信号** | H2–H5 是干净确认；H1 只描述 |

## 4. R2 的标签建议（D-A23.3：R1 结束时定绝对阈值标签）

- **主标签：数据集 dev 的 q80（相对）+ AbsRel > 0.15（绝对）并列。** δ1 < 0.5 只作描述行。
- 理由【已核实，DDAD dev】：δ1 < 0.5 在 7 行中 4 行不稳定（正例 < 5 %：UniDepthV2 + K 0.0 %、MoGe-2 + fov 0.3 %、UniDepthV2 RGB
  3.3 %、DA-V2 3.4 %）；AbsRel > 0.15 只在 2 行不稳定（UniDepthV2 + K 1.4 %、MoGe-2 无 fov 98.3 %）。
- 不稳定行（正例或负例 < 5 %）照 V0 / E3 规则只报不解读。有标定最好模型在绝对标签上通常不稳定：它的绝对标签用于可信边界
  （H1，粗失败率），q80 用于可监测性（H4）。

## 5. 给 R2 计划的提醒（不是本清单的决定）

- UniDepthV2 的 `resolution_level` 必须显式固定（E2-0）；E1 的 KITTI 预测不能直接复用，需要 GPU 重跑（另行批准）。
- KITTI 输入视图（E1 的全幅 + Garg crop，还是 DIMED 的 2:1 视图）会强烈影响带 K 模型的偏差（E2-0 第 5 节），必须在 R2 预注册里
  先定，再看任何 KITTI test 结果。
- Depth Pro 与 DA-V2 Metric 训练时见过 VKITTI2（`docs/fm_training_data.md`），报告 KITTI 数字时要注明。
- 【待核查】V0 在 KITTI dev 上记录的是 UniDepthV2 RGB / + K、Depth Pro + f、MoGe-2 + fov 四个变体；Depth Pro 无 f、MoGe-2 无 fov、
  DA-V2 在 KITTI dev 上的预测是否已有，R2 计划要先查清（缺的需要 GPU 推理，另行批准）。
