# R2：在 KITTI Eigen test 上预注册确认 R1 的可监测性规律（计划草稿，待确认）

状态：**已确认（2026-12-15，用户回复"1确认2A3A4批准"）**：第 9 节 1 = 计划确认；2 = A（H2b 照 v2 清单原文）；
3 = A（不做 E3 式对照行）；4 = 批准步 1 的 dev GPU 推理。以下为确认时的草稿原文，未改动。

原状态：**草稿，2026-12-15，等待用户确认第 9 节。** 依据 D-A23（`docs/replanning_after_e3.md` 第 6 节 R2）、
D-A24 与 `docs/r1/r1_v2_hypotheses.md`（v2 清单，9916418）。
写本计划时**没有跑任何新计算**：第 0 节的数字是对已有开发集运行文件的只读读取，代码事实来自读源码和 manifest。
GPU 推理、预注册文档、判定规则和任何提交都要你明确确认；push 由你在 cmd 执行。

标签：【已核实】= 已有运行文件、源码、git 中可查；【推测】= 我的解读，未检验；【已定】= 你已决定。

---

## 0. 已定事项与写计划时查到的事实

### 0.1 已定（2026-12-15，本讨论串，用户回复"124使用推荐选项"与"3B"）

| 项 | 决定 |
|---|---|
| 1 输入视图 | **全幅 + Garg crop + monodepth2 GT**（E1 / V0 协议，`configs/protocols/eigen_kitti_e1.yaml`）【已定】 |
| 2 UniDepthV2 `resolution_level` | **配置里显式写 9**；全幅图上与默认值逐字节相同（V0，dev 3,193 帧两种配置）【已定 / 已核实】；test 上再核对一次（T0-c） |
| 3 GPU 推理 | **B：复用已有深度，只补缺的部分**；溯源靠 T0 核查（第 5 节）【已定】 |
| 4 R2-kill | **只有 H2a 不成立才算 kill**；H3b 不成立只收窄无标定部分（结论写成"请提供标定"）【已定】 |
| 绝对标签 | AbsRel > 0.15 为主标签之一，δ1 < 0.5 只作描述（D-A24.3 建议，你未反对）【已定】 |

### 0.2 已有输入【已核实，manifest】

| 数据 | 运行 | 状态 |
|---|---|---|
| test 7 个变体深度（697 帧，float32 全幅，逐帧预测内参在 `per_frame.csv`） | `outputs/20261208-0851…0945_clean_*_full`（E1，e38bf6e，dirty = False） | 可复用；无逐文件哈希 → T0-b |
| dev 4 个变体深度（UniDepthV2 RGB / + K、Depth Pro + f、MoGe-2 + fov；3,193 帧） | `outputs/20261210-171550…175748_clean_fm_*_dev`（D-A16b，60891a0，dirty = False） | 可复用；逐文件 SHA256 已记在 `20261210-220758` 与 `20261212-184623` 的 `input_sha256.json` → T0-a |
| dev UniDepthV2 σ（两种配置） | `outputs/20261212-115649`、`-120559`（V0，cdf1695） | 可复用（同一前向，深度逐字节等于 D-A16b） |
| dev F1 道路平面尺度（上面 4 个变体） | `outputs/20261210-180647…210958_clean_fm_road_scale_*_dev` | 可复用（S1） |
| 道路掩码（TwinLiteNet++） | dev `20261208-212106_clean_seq_inputs_dev`；test `20261208-202305_clean_seq_inputs_test`（b13abb2，18,894 帧，覆盖 Eigen test drive 全部帧） | 可复用（S1 在 test 上只需 CPU） |
| dev / test GT | dev `20261208-171014_clean_gt_cache`；test monodepth2 `gt_depths.npz`（E1 已逐字节核对） | 评估端 |

缺的东西（全部需要新算）：
- dev：Depth Pro 无 f、MoGe-2 无 fov、DA-V2 的深度与预测内参；7 个变体的翻转推理（B1）；DA-V2 的 F1（S1）。
- test：UniDepthV2 两种配置的 σ；7 个变体的翻转推理；4 个 D-cal 行的 F1（S1）。

### 0.3 KITTI dev 上已经看得到的一个反转【已核实，`20261210-220758` 的 `per_frame_metrics.csv`，4 个变体配对像素，开发集】

| 变体 | dev 平均 AbsRel | dev q80（近似） | AbsRel > 0.15 |
|---|---|---|---|
| UniDepthV2 RGB | **0.095** | 0.117 | 5.4 % |
| UniDepthV2 + K | 0.130 | 0.161 | **29.2 %** |
| MoGe-2 + fov | 0.160 | 0.195 | 54.0 % |
| Depth Pro + f | 0.164 | 0.218 | 44.4 % |

（R2 用 7 个变体的配对像素重算，数字会略变。）后果【推测】：
1. **在 KITTI 全幅输入上，有标定反而更差**（E1 的 b3：带 K 时 8–14 % 偏浅）。D-cal 最好模型（按 v2 清单定义，只在
   D-cal 行里选）大概率是 UniDepthV2 + K，粗失败率约 29 %，远高于 D-uncal 最好模型 UniDepthV2 RGB（约 5 %）。
   H1 在 KITTI 上本来就只作描述，这里预计**与 DDAD 相反**，报告时照实写。
2. **H2b 很可能"无法判定"**：KITTI 上各变体精度更接近（E1 test：0.088–0.237，且中间 5 行挤在 0.112–0.146）。
   dev 比值 < 0.5 的有序对【推测】大约只有 1 个（参考 UniDepthV2 RGB、被测 MoGe-2 无 fov），少于 v2 清单要求的 3 个。
   H2a（42 对 Spearman）仍然可检验，它是 kill 判据。见第 9 节问题 2。
3. **H4 大概率"不适用"**：UniDepthV2 + K 在 KITTI 上的失败主要应是尺度型（整体偏浅），按 v2 清单改按 H2 看。
4. **H3a 的前提可能在 KITTI 上部分翻转**：E1 在 test 上的内参诊断（`docs/e1_4_results.md`，已看过的 test 数据）显示
   Depth Pro 无 f 的 oracle 尺度 0.951（预测偏深，b > 0），与 DDAD 的偏浅相反；MoGe-2 无 fov 1.290（偏浅，同 DDAD）。
   所以"H3b 在 KITTI 上可能反向"这一预期部分来自已看过的 test 汇总量；**监测 AUROC 本身从未在 KITTI test 上算过**。
   报告里要写明这一点。

---

## 1. R2 的问题

用 KITTI dev（V0 的 7 个 drive，3,193 帧）冻结 v2 清单需要的数据相关常数，然后在 KITTI Eigen test（697 帧，28 个 drive）
上**只跑一次**，检验：

- **H2（主规律，kill 判据）**：单参考分歧的监测效果由参考相对被测模型的精度比 ρ 决定。
- **H3**：DDAD 上 D-uncal 的监测（靠无标定委员会的固定偏差）能否迁移到 KITTI。
- **H4 / H5（条件式）**：有标定最好模型的结构型失败不可监测；仿射型失败由分歧的结构部分监测。
- **H1、H6、H7**：只描述。

各假设的内容、阈值与 v2 清单第 2 节一致，本计划只补上 KITTI 上的操作定义（第 4 节），**不改阈值**。

---

## 2. 记号与定义（与 R1 / v2 清单一致的部分不重复）

- 7 个变体与 E1 相同：UniDepthV2-L ± K、Depth Pro ± f、MoGe-2-L ± fov、DA-V2 Metric VKITTI Small。权重 SHA256 同
  `eigen_kitti_e1.yaml`。KITTI 的 K / f / fov 取各日期 `P_rect_02`（E1 设置）。
- 条件（同 R1 配置 `conditions`）：
  - D-cal 行：UniDepthV2 + K、Depth Pro + f、MoGe-2 + fov、DA-V2；信号 S1、S3、S7、σ（mean、p90）、B1（median、p90）、B2（3 个）。
  - D-uncal 行：UniDepthV2 RGB、Depth Pro 无 f、MoGe-2 无 fov、DA-V2；信号 S3u、S6'、σ、B1、B2。
  - E3 式对照行（无标定模型配标定信号）在 KITTI 上**不做**（需要额外 3 组 F1，结论 F2 已在 DDAD 上成立）。见问题 3。
- 最好模型：该条件的行中，KITTI dev 平均 AbsRel 最低者（dev 冻结）。
- 信号定义与 E3 / R1 相同（`verify/signals.py`、`verify/pairwise.py`）：S3 网格 = Garg 区域、步长 8、偏移 4、裁剪 [1, 80]；
  S1 = |log s_F1|（D-A16b 的 F1，H = 1.65 m）；S6' = 无标定变体预测焦距之间的分歧（不用 f_cal）；B1 = 水平翻转推理的
  |log D − log flip(D_flip)| 帧中位与 p90；B2 = 灰度均值、Laplacian 方差、饱和像素比例。
- 评估（KITTI 协议 `standard_eigen`）：monodepth2 GT、Garg crop、1 < gt < 80、预测与 GT 都裁到 [1, 80]、**7 个变体取共同有效
  像素**（同 E1）、帧需 ≥ 50 个有效像素。test 上它与 E1 的配对完全相同，所以 E1 的逐帧原始指标是 T0-b 的参照。
- 失败类型（尺度 / 仿射 / 结构）与深度段：同 R1 `eval/failure_decomp.py`，深度段 1–10 / 10–20 / 20–40 / 40–80 m。
- 统计：AUROC 按 drive 的 cluster bootstrap，**10,000 次，seed 20261208**（CLAUDE.md 6.1；R1 用的是 2,000 次）。

---

## 3. 标签（D-A23.3、D-A24.3）

- **主标签两个并列**：q80 = 每个变体 KITTI dev 原始 AbsRel 的第 80 百分位（numpy linear，dev 冻结）；AbsRel > 0.15。
- 描述：δ1 < 0.5、AbsRel > 0.10。
- 不稳定行：test 上正例或负例 < 5 % → 只报不解读（V0 / E3 / R1 规则）。

---

## 4. 判定规则（写进预注册；括号内是相对 v2 清单补上的操作细节）

### H2a（kill 判据）
- ρ(m, r) = dev 平均 AbsRel(r) / dev 平均 AbsRel(m)，42 个有序对，dev 冻结。
- AUROC(m, r) = 在 test 上，用"m 与 r 的单参考分歧"（S3 网格上 median |log(m / r)|）预测 m 的 q80 失败。
- 统计量：42 对的 Spearman(ρ, AUROC)；CI = 对 test drive 做 cluster bootstrap（每次重采样重算 42 个 AUROC 与 Spearman）。
- （被测模型在 test 上 q80 不稳定时，它作被测的 6 对剔除并列出。剩余 < 21 对 → H2a 记"无法判定"。）
- **成立**：Spearman ≤ −0.5 且 CI 上界 < 0。**不成立**：其余情况。**不成立 → R2-kill**（停止扩数据集，DDAD + KITTI 写成
  负面 / 分析型结果）。**无法判定 → 不 kill，R3 是否启动由你决定。**
- 描述行：只算跨架构的 36 对；AbsRel > 0.15 标签。

### H2b
- ρ < 0.5 的每一对 test AUROC ≥ 0.80。dev 上这类对 < 3 个 → "无法判定"（v2 清单原文）。

### H3a（看 test 前完成，dev，GT 计算）
- Depth Pro 无 f、MoGe-2 无 fov 的 dev 帧级 median b 的中位 < 0，DA-V2 的 > 0。逐项记"一致 / 翻转"。

### H3b
- 主行：**DDAD dev 拟合、系数冻结**的 D-uncal 组合（标准化均值 / 标准差、系数全部来自 DDAD dev，R1 官方 dev 运行
  `20261215-025647` 的输入，q80 标签，l2 = 1，全部 DDAD dev 帧拟合一次），用在 KITTI test 的 UniDepthV2 RGB 上。
- 标签：q80 主，AbsRel > 0.15 次。
- **可迁移**：q80 AUROC ≥ 0.70 且 CI 下界 > 0.60。**不可迁移**：AUROC < 0.60。其余：不确定。
- 第二行：KITTI dev 拟合（同样全帧拟合、冻结）的 D-uncal 组合。
- 不可迁移 → 只收窄 D-uncal 结论（"无标定时请提供标定"），不 kill【已定】。
- 风险说明：B2 的亮度与 Laplacian 方差、σ 的绝对值依赖相机与分辨率；DDAD 拟合的组合在 KITTI 上的失效可能部分来自
  这些特征的分布偏移。这正是"迁移"要检验的内容，不另作修正；另报"去掉 B2 的 DDAD 拟合组合"作描述行。

### H4（条件式）
- 前提（dev）：D-cal 最好模型的 q80 失败 ≥ 50 % 为结构型。前提不成立 → "不适用"（预计如此，见 0.3）。
- 前提成立时（test）：它的 D-cal 组合（KITTI dev 拟合、冻结）AUROC < 0.70，且尺度对齐后帧 AbsRel 与至少 3 个其他变体的
  Spearman ≥ 0.5 → 成立。

### H5（条件式）
- 前提（dev）：q80 失败 ≥ 50 % 为仿射型的变体。没有 → "不适用"。
- 有时（test）：它与 D-cal 最好模型的分歧结构部分（median |r − median r|）AUROC ≥ 0.70 → 成立。

### 描述（不作判据）
- H1：各条件最好模型的 AbsRel > 0.15 比例与倍数；预计与 DDAD 相反（0.3）。
- H6：UniDepthV2 σ 帧内 Spearman 中位、帧平均 σ 与 |log s*| 的 Spearman。
- H7：KITTI 每个 drive 在 Eigen test 中约 25 帧，只报帧级与前 N 帧规则的接受比例（交叉拟合 CRC），不作结论。
- 每个条件、每行、每个信号及组合的 AUROC 表（同 R1 第 4 节格式）。

### 组合信号的缺失值
帧上任一组合特征非有限 → 该帧不进组合的 AUROC，单列剔除帧数（沿用 R1 / V0）。dev 上已知 F1 无有效平面的帧：
`2011_09_26_drive_0005_sync/0000000056`（V0）。

---

## 5. 完整性检查 T0（任何一项失败 → 停止并报告，不出结论）

- **T0-a dev 深度未被改动**：4 个复用的 dev 推理运行的全部 npy 与 `20261210-220758`、`20261212-184623` 记录的 SHA256 逐个相等。
- **T0-b test 深度未被改动**：用现有 npy 按 E1 协议重算 7 个变体的逐帧原始指标，与 E1 官方 `20261208-095448_clean_e1_headroom_full`
  的 `per_frame.csv` 比，最大差 ≤ 1e-9（指标层面，不是字节层面）。此后 R2 的所有运行都记录逐文件 SHA256。
- **T0-c test σ 推理与 E1 一致**：test 上 UniDepthV2（level 9，经 V0 的 σ 包装）的深度与 E1 的深度逐字节相等（同 V0 在 dev 上的检查）。
- **T0-d dev 新评估**：7 变体配对评估在 4 个旧变体上的逐帧指标与 D-A16b 只差在配对像素上；报告差值分布（不设阈值，描述）。
- **T0-e S3 网格**：由成对量重建的 S3 与 V0 dev 的 s3 列（4 个变体委员会）一致。
- **T0-f GT guard**：所有方法端运行 0 次拦截，未导入评估包。

---

## 6. 步骤（新文件，旧文件不改；Blueprint A 冻结文件只读导入）

| 步 | 内容 | 资源 | 闸门 |
|---|---|---|---|
| 0 | 代码与单元测试（见第 7 节） | — | — |
| 1 | **dev GPU**：Depth Pro 无 f、MoGe-2 无 fov、DA-V2 完整推理（深度 + 内参 + 翻转）；4 个旧变体只做翻转推理（读旧深度算 B1） | 【推测】≈ 3.1 h GPU，≈ 18 GB（float32） | **需你批准** |
| 2 | dev CPU：T0-a；DA-V2 的 F1；7 变体评估与失败分解；信号；dev 分析 → 冻结常数 `r2_kitti_v1_constants.json` | 【推测】F1 ≈ 1 h，其余 < 1 h | — |
| 3 | 写预注册 `docs/r2/r2_kitti_preregistration.md`（config 与常数的 SHA256、第 4 节规则、dev 冻结值），你审阅后**提交** | — | **需你"提交"** |
| 4 | **test GPU**：UniDepthV2 两种配置 σ（顺带 T0-c）；其余 5 个变体只做翻转推理 | 【推测】≈ 0.5 h | `utils/prereg.py`（已提交、哈希一致、工作树干净）+ **你批准** |
| 5 | test CPU：T0-b；4 个 D-cal 行的 F1；评估；信号；分析 → 判定 | 【推测】< 1.5 h | `utils/prereg.py` |
| 6 | 结果报告 `docs/r2/r2_kitti_results.md`、`docs/decisions.md` 新条目（研究主线检查），提交 | — | 需你"提交" |

- dev 分析（步 2）会算出 dev 上的各种 AUROC，只作描述，**不能用来改第 4 节的阈值或假设**；它只冻结数据相关常数
  （q80、ρ、最好模型、H4 / H5 前提、KITTI dev 拟合的组合、H3a 符号）。每次 dev 运行与选择记入 `docs/r2/r2_dev_log.md`。
- GPU 与 CPU 不并行（16 GB 内存规则），GPU 按变体分段跑，开跑前查磁盘。
- 估时依据：D-A16b 的单帧时间（UniDepthV2 ≈ 0.15 s、Depth Pro ≈ 0.5 s、MoGe-2 ≈ 0.5 s），E1 test 7 个变体约 20 分钟。

---

## 7. 代码与测试

- `scripts/run_r2_kitti_inference.py`（mg-fm；DA-V2 用 mg-repro，同 E1）：两种模式。`full` = 深度 + 预测内参 + σ（UniDepthV2，
  经 `fm_unidepth_unc.py`，level 9）+ 翻转统计；`flip_only` = 读一个已有推理运行的深度（核对其 SHA256），只做翻转前向，存 B1 统计。
  翻转时主点按宽度镜像（同 E3 的 `flipped_intrinsics`）。GT guard 下运行；`--role test` 走 `utils/prereg.py`。
- `scripts/run_r2_kitti_road_scale.py`：对指定推理运行和帧列表算 F1（只读导入 `geometry/fm_road_scale.py`）。
- `scripts/run_r2_kitti_eval.py`（评估端）：7 变体配对评估 + 失败分解（复用 `eval/failure_decomp.py`）+ T0-b / T0-d。
- `scripts/run_r2_kitti_signals.py`（方法端）：成对量（`verify/pairwise.py`）、S3 / S3u / S7 / S6 / S6'、σ 统计、B1、B2、S1。
- `scripts/run_r2_kitti_analysis.py`（评估端）：`--role dev` 写常数；`--role test` 读冻结常数、出第 4 节判定。
- `src/metric_grounding/eval/r2_rules.py`：H2a / H2b / H3b / H4 / H5 的判定函数（纯函数，单元测试覆盖边界：剔除对、"无法判定"、CI 规则）。
- DDAD 拟合组合的导出：`scripts/export_r2_ddad_combo.py` 从 R1 官方 dev 运行输入拟合一次，写进常数（带输入哈希）。
- 配置 `configs/experiments/r2_kitti_v1.yaml`（冻结）+ `r2_kitti_v1_constants.json`。改动则建 v2，所有跑过 test 的版本都报告。
- 测试：翻转内参、flip_only 的哈希核对、配对像素、规则函数、DDAD 组合导出的确定性。

---

## 8. 时间与资源【推测】

| 内容 | 时间 |
|---|---|
| 代码与单元测试 | 1–1.5 天 |
| 步 1 dev GPU | ≈ 3.1 h（可夜间跑） |
| 步 2 dev CPU 与冻结 | 半天（含核对与写 dev log） |
| 步 3 预注册审阅 | 取决于你 |
| 步 4–5 test | ≈ 0.5 h GPU + 1.5 h CPU |
| 步 6 报告 | 1 天 |

GPU 合计 ≈ 3.6 h；磁盘 ≈ 18 GB（E: 剩约 510 GB）；不下载。与 `replanning_after_e3.md` 的时间表（12-22 至 01-05）一致。

---

## 9. 需要你确认的事项

1. **计划整体**（第 2–7 节：定义、标签、第 4 节判定规则的操作细节、T0、步骤）。**推荐：确认。**
2. **H2b 在 KITTI 上大概率"无法判定"（0.3）**：
   - **A（推荐）**：照 v2 清单原文，不改。H2a 是 kill 判据且仍可检验；在 KITTI dev 上调阈值等于看数据定规则。
   - B：另加一个描述行"ρ < 0.67 的对"，只报不判。
3. **E3 式对照行（无标定模型配标定信号）**：**A（推荐）不做**，省 3 组 F1（dev 约 3 h CPU）；B 做，作描述。
4. **批准步 1 的 dev GPU 推理**（≈ 3.1 h、≈ 18 GB，按变体分段，不与 CPU 任务并行）。test GPU（步 4）在预注册提交后另行请你批准。

在你确认之前，我只写代码和单元测试，不在 KITTI 数据上运行任何东西。
