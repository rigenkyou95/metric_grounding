# 预注册：R2 KITTI Eigen test 确认（R1 v2 假设 H2–H5）

状态：**已确认**（2026-12-15，用户："预注册整体确认，规则不改"），提交即生效（D-A23 顺序 R1 → R2 → R3，D-A24）。
test 端入口在以下条件不全满足时拒绝启动（`src/metric_grounding/utils/prereg.py`）：本文件已提交且未改动、工作树干净、
config 的 SHA256 与下面声明的一致。test 分析另外核对常数文件的 SHA256。

config_sha256: 1ce4ff9a467ed1f0f83b7513068ffb02788bd76c482b957f4dc0688e7b9fa399  configs/experiments/r2_kitti_v1.yaml
config_sha256: b0c40beb36c007d614ec1e65b3e0640dbb13c20e5fe397c9ceb3d4f068fb1bb6  configs/experiments/r2_kitti_v1_constants.json

- 常数文件是 dev 分析正式运行 `outputs/20261215-160359_r2_kitti_analysis_dev`（提交 ca2347f，dirty False，manifest SHA256
  `9af32b73…bdbc7`）的 `constants.json`：内容与该运行的 `constants.json` 完全一致，仅把换行归一化为 LF（`.gitattributes`
  `eol=lf`；运行目录里的原文件为 CRLF，SHA256 `22391ff0…4114`）。该运行读的 config 是 ca2347f 的版本：manifest 与
  `constants.json` 记录的 `config_sha256` 为 `e69f1df6…eed69a6`，是当时工作树（CRLF）的哈希；同一文件在 git 中（LF）的哈希为
  `07257865…7c44c8`，两者内容相同、只差换行符。此后 config 只改了一处：DA-V2 的 dev F1 运行路径由 TBD 填为
  `outputs/20261215-144219_r2_kitti_f1_dav2_metric_vkitti_vits_none_dev`（dev 信号运行 `20261215-160240_r2_kitti_signals_dev`
  时由 `--dev-f1` 传入同一路径）。
- 常数固定了 DDAD 拟合组合：`outputs/20261215-144217_r2_ddad_combo/ddad_combo.json`，SHA256
  `f304fa26bec4cb47055ef574a898496d70288bb10270d98b10ac83fe61402e3d`（test 分析核对）。

计划：`docs/r2/r2_kitti_plan.md`（已确认）；假设：`docs/r1/r1_v2_hypotheses.md`；dev 运行与选择：`docs/r2/r2_dev_log.md`。

---

## 1. 检验什么（规则在 config 的 `rules` 段，由 `scripts/run_r2_kitti_analysis.py --role test` 执行，test 上不做任何拟合）

数据：KITTI Eigen test 697 帧（28 个 drive），协议 `standard_eigen`（monodepth2 GT、Garg crop、1 < gt < 80、clip [1, 80]、
7 个变体共同有效像素、≥ 50 像素）。7 个变体：UniDepthV2-L ± K、Depth Pro ± f、MoGe-2-L ± fov、DA-V2 Metric（VKITTI Small）。
置信区间：test drive 的 cluster bootstrap，10,000 次，种子 20261208。

- **H2a（kill 判据）** 单参考分歧度量的是"到参考模型的距离"。42 个有序对 (m, r)：ρ = dev 平均 AbsRel(r) / dev 平均 AbsRel(m)
  （常数 `pair_ratio`），AUROC = test 上 m 与 r 在 S3 网格上的 median |log(m / r)| 预测 m 的 q80 失败。
  统计量 Spearman(ρ, AUROC)，每次 bootstrap 重算 42 个 AUROC。被测模型 test 上 q80 不稳定（正例或负例 < 5 %）时，它作被测的 6 对剔除；
  剩余 < 21 对 → 无法判定。**成立**：Spearman ≤ −0.5 且 CI 上界 < 0。**不成立 → R2-kill**（停止扩数据集，DDAD + KITTI
  写成负面 / 分析型结果）。**无法判定 → 不 kill，R3 是否启动由用户决定。**
- **H2b** ρ < 0.5 的每一对 test AUROC ≥ 0.80。dev 上这类对有 4 个（被测都是 MoGe-2 无 fov，参考为 UniDepthV2+K、UniDepthV2 RGB、
  Depth Pro 无 f、DA-V2；ρ 0.33–0.48）→ 可判定。
- **H3b** DDAD dev 拟合、系数冻结的 D-uncal 组合（9 个特征：s3u、s6p、σ 均值 / p90、B1 中位 / p90、B2 × 3；DDAD 6,350 帧，
  正例 1,270，l2 = 1；B2 符号用 E3 冻结值）用在 KITTI test 的 UniDepthV2 RGB 上，q80 标签。**可迁移**：AUROC ≥ 0.70 且 CI 下界 > 0.60；
  **不可迁移**：AUROC < 0.60；其余不确定。不可迁移只收窄 D-uncal 结论，不 kill（决定 4A）。描述行：AbsRel > 0.15 标签；
  去掉 B2 的 DDAD 组合；KITTI dev 拟合的组合。
- **H4（条件式，前提在 dev 上成立）** D-cal 最好模型 = DA-V2（见第 2 节），dev q80 失败 64.0 % 为结构型 ≥ 50 %。test 上：
  它的 D-cal 组合（KITTI dev 拟合、冻结）q80 AUROC < 0.70，且尺度对齐后帧 AbsRel 与至少 3 个其他变体的 Spearman ≥ 0.5 → 成立，否则不成立。
- **H5（条件式）** dev 上没有变体的 q80 失败 ≥ 50 % 为仿射型（最高 0.8 %）→ **不适用**。

描述（不作判据）：H1（各条件最好模型的 AbsRel > 0.15 比例）；H6（UniDepthV2 σ 的帧内 Spearman 中位、帧平均 σ 与 |log s*|
的 Spearman）；H7（每个 drive 按帧号排序后的前 N 帧规则与帧级规则的交叉拟合 CRC，Eigen test 每 drive 约 25 帧，不作结论）；
每个条件、每行、每个信号与冻结组合的 AUROC 表；跨架构 36 对与 AbsRel > 0.15 标签的 H2a 描述行；test 上 H3a 的符号（描述）。

---

## 2. dev 上已固定的值（常数文件）与和计划的出入

1. q80 阈值（dev 第 80 百分位）：UniDepthV2+K 0.1610、UniDepthV2 RGB 0.1164、Depth Pro+f 0.2180、Depth Pro 无 f 0.1892、
   MoGe-2+fov 0.1951、MoGe-2 无 fov 0.3478、DA-V2 0.1678。
2. 最好模型（规则：dev 平均原始 AbsRel 最低，config `best_rule`）：D-cal = **DA-V2 0.12941**，与 UniDepthV2+K 0.12953 只差 0.0001，
   几乎并列；用户决定规则照写不改（2A，2026-12-15）。D-uncal = UniDepthV2 RGB 0.0945。
3. **H3a 已在 dev 上判定**（计划要求看 test 前完成）：MoGe-2 无 fov 帧级 median b 中位 −0.319，一致；Depth Pro 无 f +0.011，**翻转**；
   DA-V2 −0.001，**翻转**（后两者都接近 0）。H3a 不是"三项都一致"。
4. 和计划第 0.3 节预计的出入：H4 计划预计"不适用"（按 UniDepthV2+K 推），实际因最好模型为 DA-V2 而适用；H2b 计划预计可能无法判定，
   实际可判定。规则未因此改动。
5. 组合信号的缺失值：帧上任一组合特征非有限 → 该帧不进该组合的 AUROC，单列剔除数。dev 上只有 `2011_09_26_drive_0005_sync/0000000056`
   （F1 无有效平面，影响含 s1 的 D-cal 组合）。
6. dev GPU 的 7 个推理运行在 722dd55 上运行，其中 6 个 manifest 为 dirty（运行期间工作树新增了未跟踪的 CPU 端代码），推理脚本未改动；
   用户决定保留（1A）。它们只用于 dev 常数。

dev 上的 AUROC 只作描述，没有用来改第 1 节的阈值或假设。举例（dev 内，非 test 结果）：42 对 Spearman(ρ, AUROC) = −0.74；
DDAD 组合在 DDAD dev 上 LOSO AUROC 0.7436（与 R1 逐位相同）。

---

## 3. 流程（只跑一次）

在包含本文件的干净提交上，串行（GPU 与 CPU 不并行）：

1. **test GPU**（需用户另行批准；【推测】约 0.5 h）：`scripts/run_r2_kitti_inference.py --frames test --preregistration docs/r2/r2_kitti_preregistration.md`
   - UniDepthV2 ± K：`--mode full --reference-run` E1 test 运行（σ 与翻转；深度须与 E1 逐字节相同，T0-c）；
   - 其余 5 个变体：`--mode flip_only --source-run` E1 test 运行（只算 B1）。
2. **test CPU**（【推测】约 1–1.5 h）：4 个 D-cal 行的 F1（`run_r2_kitti_road_scale.py --frames test`）；评估 `run_r2_kitti_eval.py --frames test`
   （T0-b：7 个变体的逐帧原始 AbsRel / RMSE / δ1 与 E1 `20261208-095448_clean_e1_headroom_full` 相差 ≤ 1e-9）；信号 `run_r2_kitti_signals.py --frames test`；
   分析 `run_r2_kitti_analysis.py --role test` → `verdicts.json`。每一步都带本预注册。
3. 判定按输出如实报告，连同描述行。T0 任一项失败 → 停止并报告，不出结论。

技术原因失败（崩溃、磁盘）：用同一 config 和常数续跑或重跑，脚本缺陷的修正在 dev 日志里记录并单独提交，不改 config、常数和规则。
config 或常数的任何改动建 `r2_kitti_v2`，所有跑过 test 的版本都报告。
