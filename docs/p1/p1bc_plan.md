# P1b / P1c 计划：crop 一致性（精简版）与冻结特征探针（D-A27）

状态：**已确认（2026-12-15）**（第 6 节五项按推荐采纳，并按用户 7 处意见修订）。只是计划：没有实现，没有跑 GPU，没有看任何新数据。
范围：只用 DDAD dev 和 KITTI dev，不读任何 test 数据。依据：D-A26（不改写）、P1a 结果（`docs/p1/p1a_temporal_results.md`，
闸门未通过）、G5（`docs/g5_self_consistency_related_work.md`）。新决定记为 D-A27（`docs/decisions.md`，已确认）。

## 0. 与已有决定的关系

- **与 D-A26.2 的冲突。** D-A26.2 原文是："Feature probes stay in a second batch, only after the gate." P1a 没过闸门，
  而本计划的 P1c 在闸门通过之前就做特征探针。用户 2026-12-15 同意：D-A27 明确把 P1c 列为**探索性**的例外，
  不改写 D-A26 原文；P1c 的结果不能替代 D-A26.3 闸门。
- **与 D-A26.1 失败分支的冲突。** D-A26.1 的失败分支是"完成审计论文（RA-L / IV 级）"。用户 2026-12-15 明确：目标始终是
  CVPR / ICCV，不转审计论文。D-A27.5 取代这一分支（见第 4 节），D-A26 原文不改，只在 D-A27 中注明被取代的部分。
- **对研究主线的检查（D-A19a）。** D-A26 的护栏是："只回归误差、不做跨数据集迁移检验的特征探针会偏向降误差"。
  P1c 在 DDAD dev 上训练，在 KITTI dev 上判定，属于迁移检验，所以不偏离主线。它服务子问题 1（可靠性）和子问题 3
  （可迁移的验收规则）。
- **不改任何已冻结的判定**，包括 V0 NO_GO、E3 C1–C4、R1、R2、P1a。第 1 节的方向检查只做描述。

## 1. D-A20c 三方不一致与 UniDepthV2 σ 的方向

### 1.1 三方不一致（行号已在本机核对【已核实】）

D-A20c 的说法是：`confidence = exp(σ)`，σ 回归**米制 log 深度误差**（论文 arXiv 2502.20110v2 Sec. III-E Eq. 5）。
本机的三处来源互相不一致：

| 来源 | 文件与行号 | 说的是什么 |
|---|---|---|
| 论文（D-A20c 依据） | arXiv 2502.20110v2 Sec. III-E, Eq. 5 | σ 回归 \|log Z − log Z*\|，米制，不对齐尺度 |
| 仓库训练代码 + 仓库配置 | `E:/research/external/UniDepth/unidepth/ops/losses/confidence.py` L7–53（与 `third_party/UniDepth/...` 去掉 CR 后逐字相同；commit `8d8cfe4`）：L13 `rescale: bool = True`，L39–45 每张图按 median(gt)/median(pred) 对齐尺度，L47–49 `error = \|(input_fn(pred) − input_fn(gt)).norm − input\|`；L61 `config.get("rescale", True)`。`E:/research/external/UniDepth/configs/config_v2_vitl14.json` L57–65：`"name": "Confidence"`，`"input_fn": "linear"`，`"output_fn": "sqrt"`，没有 `rescale` 键，所以取默认 True。调用处 `unidepth/models/unidepthv2/unidepthv2.py` L223–230 传入 `outputs["confidence"].log()`；输出在 `decoder.py` L459：`confidence = exp(clip(logconfidence, −8, 8))` | σ = log confidence，回归的是**尺度对齐后的线性米制绝对误差**，不是 log 误差，也不含全局尺度误差 |
| 发布权重自带的配置 | `weights/unidepth_v2_vitl14/config.json` L166–174（SHA256 `09eb0ea8…0a816`，HF revision `52b349b`）：`"name": "Regression"`，`"fn": "l1"`，`"input_fn": "linear"`，`"output_fn": "sqrt"`，`alpha = gamma = 1.0` | 指向另一个损失类 `regression.py` L7–62。它的 `forward(input, target, mask)` 需要 `target` 参数，而 `unidepthv2.py` L224–229 只传 `target_gt` / `target_pred`，按发布代码无法运行。**发布权重实际用什么损失训练，无法从发布的代码确定** |

另外：我们的包装 `src/metric_grounding/models/fm_unidepth_unc.py` L9–11 按论文写了"σ 越大，预期误差越大"。V0 的 S2、R1 / R2 的
σ 行、H6 都沿用了这个方向。

已有的经验证据（都是描述，不是判定）：σ 在主体区域随深度**减小**（帧内与 gt 的 Spearman 中位：DDAD −0.67、KITTI −0.78，
用户此前提供；KITTI test 抽样 −0.75【已核实】，`docs/r2/r2_kitti_results.md` 第 5 节）。如果 σ 真是"对齐后的线性米制误差"，
它应该随深度**增大**。所以方向本身存疑。

### 1.2 描述性方向检查（0 GPU，DDAD dev，评估端）

- 入口：新脚本 `scripts/run_p1_sigma_direction.py`（评估端，可以读 GT）。输入沿用 R1 decomp 的输入：
  `outputs/20261213-004722_ddad_gt_prelim`（GT）、E3 的 UniDepthV2 ± K dev 推理目录（npz 中的 `sigma_q` 为 1/4 分辨率、
  float16），以及 R1 decomp dev `outputs/20261215-024406_r1_ddad_decomp_dev`（只用于 T0）。像素对应方式与
  `eval/failure_decomp.py::sigma_error_spearman` 相同：全分辨率像素 (y, x) 读 1/4 图的 (y // 4, x // 4)。
- 像素：r80 范围（1 < g < 80，clip [1, 80]），用 E3 的 `paired_mask`，每帧至少 50 个像素。
- 每帧、每个变体（UniDepthV2 RGB、+K）算以下 Spearman：
  1. ρ_lin：σ 与 \|p · median(g)/median(p) − g\|（米）。这是代码训练目标的形式，中位数取在同一组有效像素上。
  2. ρ_log_s：σ 与 \|log(s* p) − log g\|。T0 要求它与 R1 decomp 的 `sigma_rho_scaled` 相差 ≤ 1e-12。
  3. ρ_log_raw：σ 与 \|log p − log g\|，即论文的形式（与 R1 的 `sigma_rho_raw` 是同一个量，也作 T0）。
  4. ρ_depth：σ 与 g。
  5. 去掉深度混杂：在深度段 1–10、10–20、20–40、40–80 m 内各算 ρ_lin 和 ρ_log_s，每段至少 50 个像素。
  6. 尾部与分段（检查双峰和非单调）：按 σ 分三段，σ ≤ 0、0 < σ ≤ 0.5、σ > 0.5，报告各段的像素占比，以及段内对齐后米制误差
     和 \|log(s* p) − log g\| 的中位数（每帧算，再取帧中位；另报所有像素合并的值）。另把所有像素合并后按 σ 的十分位分箱，
     报告每箱的误差中位数和 σ 直方图（箱宽 0.05）。若十分位曲线不单调，或直方图有两个峰，就记为"σ 非单调或双峰"，只描述。
- 报告：各量的帧中位数、> 0 的帧比例、场景 bootstrap 95 % CI（10,000 次，seed 20261208）。
- 解读规则（写在算之前，只描述）：
  - 段内 ρ_lin 的中位数在 ≥ 3 个深度段里 > 0，且 CI 不含 0：记为"σ 按代码语义作为不确定度（越大越差）"。
  - 段内中位数在 ≥ 3 个深度段里 < 0，且 CI 不含 0：记为"σ 的方向与包装的假设相反（越大越可信）"。
  - 其余情况记为"方向未定"。
- 结果的用途：只写进 D-A20c 的说明和 P1c 的特征说明。V0、R1、R2 用过 σ 的地方只加脚注，不重算判定。

## 2. P1b-lite：crop / zoom 一致性（UniDepthV2 ± K，抽样子集）

### 2.1 抽样（写在看数据之前）

- DDAD dev：75 个场景，每个场景抽 8 帧，共 600 帧。KITTI dev：7 个 drive，每个 drive 抽 40 帧，共 280 帧。
- 方法：
  - 场景（drive）按名字排序，帧按时间顺序排列（DDAD 用 `time_rank`，KITTI 用帧号）。
  - 每个场景内把帧均分成 k 个连续的时间段（k = 8 或 40；用 `numpy.array_split`）。
  - 用 `numpy.random.default_rng(20261208)` 依次在每段里均匀抽 1 帧；DDAD 和 KITTI 各用一个新的 rng。
  - 只从 `frame_valid = 1` 的帧中抽（KITTI dev 没有缺 GT 的帧）。
- 抽到的帧列表先写成一个 prelim 运行目录（含 manifest 和帧列表的哈希），推理时读这个目录。

### 2.2 zoom 响应 α（方法端，GT guard 下）

- 变焦倍数 s ∈ {1.5, 2.0}（用户确认），再加上基准 s = 1。做法是中心裁剪：裁剪尺寸 h_c = round(H/s)、w_c = round(W/s)，
  左上角 x0 = (W − w_c) // 2、y0 = (H − h_c) // 2；然后用 `cv2.INTER_CUBIC` 放大回 (H, W)，再推理。
- 内参：RGB 版不给内参。+K 版给变焦后的正确内参 K'。因为取整，使用实际缩放比 s_x = W / w_c、s_y = H / h_c（不是名义 s），
  像素中心对齐：fx' = s_x·fx，fy' = s_y·fy，cx' = (cx − x0 + 0.5)·s_x − 0.5，cy' = (cy − y0 + 0.5)·s_y − 0.5。
  α 的拟合用 log s_eff，其中 s_eff = √(s_x·s_y)，并记录 s_x、s_y。理想的等变模型 α = 0。补单元测试：已知内参和裁剪时 K' 的手算值。
- 比较方式：把变焦后的预测用 `cv2.INTER_AREA` 缩回裁剪尺寸，与基准预测在同一裁剪区域内逐像素算
  r = log D_s − log D_1，只用两者都有限且为正的像素。m_s = median(r)。
- α = −Σ_s (log s_eff · m_s) / Σ_s (log s_eff)²，即过原点的最小二乘，与 2611.17903 的定义一致（D ∝ s^−α）。
  每帧另存 m_1.5、m_2.0 和像素数。
- 不用 GT，也不用路面掩码。

### 2.3 先输出的量与判死条件

1. 每个变体的 α 离散度：中位数、IQR、5–95 % 区间，以及场景间方差占比（场景均值的方差 / 总方差）。
2. α 是有符号量。报告三组 Spearman，都带场景 bootstrap 95 % CI：ρ(α, log s*)（有符号）、ρ(α, |log s*|)、ρ(|α|, |log s*|)。
   s* 取自 R1 decomp dev（DDAD）和 R2 eval dev（KITTI）的 `s_star`，即 median(gt / pred)。
3. **判死：** 看 UniDepthV2 RGB 上的 ρ(α, |log s*|)。在 DDAD dev 子集和 KITTI dev 子集上，只要有一个 |ρ| < 0.3，就停止 crop 路线
   （用户确认：两个子集都要 |ρ| ≥ 0.3，且两边符号相同，才算存活）。判死后不跑全量 P1b，α 也不进入 D-A26.3 闸门。
   另外两组相关与 +K 行只报告，不参与判死。
4. 存活时，α 作为信号在全部 dev 帧上按 D-A26.3 评估。那需要另一次 GPU 运行，不在本计划内，到时单独申请。

### 2.4 B1 的尺度 / 结构拆分（同一子集，s = 1）

这一节**独立执行**，不受 2.3 的 α 判死阻断：翻转推理和 zoom 推理在同一次运行中完成，α 判死只决定 crop 路线是否继续。

- 翻转推理：D_f = flip(D(flip(I)))；+K 版用翻转后的内参（cx' = W − 1 − cx）。
- r = log D − log D_f，只用两者都有限且为正的像素。
  - B1_scale = |median r|
  - B1_struct = median |r − median r|
  - B1 = median |r|，即原来的 `flip_absdlog_median`
- T0：子集上重算的 B1 必须与已存的值一致。DDAD 已存的是 E3 推理 `per_frame.csv` 的 `flip_absdlog_median`；
  KITTI 已存的是 R2 dev signals 的 `b1_flip_median`。容差：推理逐字节一致时要求完全相等；不一致就报告最大差，停下来问。
- 输出：两个变体在两个子集上，B1、B1_scale、B1_struct 对 q80 标签的 AUROC，以及它们与 |log s*|、与 `abs_rel_oracle_s`
  的 Spearman。全部只描述，子集上不作闸门判定。

## 3. P1c：冻结 UniDepthV2 特征探针（探索性）

### 3.1 特征提取（方法端，GT guard 下）

- 帧：DDAD dev 全部 6,350 帧，用于训练和选超参；KITTI dev 全部 3,193 帧，用于判定。
- 模型：冻结的 UniDepthV2 ViT-L/14，每个数据集沿用产生已存深度的那个包装和设置：
  - DDAD 用 `fm_unidepth_unc`，即 `run_e3_ddad_inference.py` 的设置；
  - KITTI 用 `run_fm_inference.py` 的 E1 包装（`20261210-171550` 和 `20261210-172357`）；
  - 环境都是 `mg-fm`。
  - RGB 版和 +K 版各提一次特征。
- **T0：** 新推理的深度必须与已存深度逐字节一致。DDAD 比对 npz 的 `depth`（float16），KITTI 比对 npy（float32）。
  任何一帧不一致就停止 P1c，报告差异，不改用"容差内一致"。
- 特征层：解码器 `depth_layer` 的第三个输出 `depth_features`，即 `proj_latents_16`
  （`decoder.py` L330–333、L449，由 `unidepthv2.py` L338 返回）。它在 patch 网格上，经过射线嵌入处理，所以 +K 版会受内参影响。
  编码器的特征与 K 无关，不用作主特征。通道数在运行时读取，预计是 `hidden_dim` 512（权重配置 L65）。
- **padding 必须裁掉（用户指出，已核实）。** `unidepthv2.py` L282–303：`get_paddings` 把宽高比限制在 `ratio_bounds` [0.5, 2.5]
  （权重配置 L17–20），超出时上下补边；L297 的 `F.pad(..., value=0.0)` 作用在归一化之后，所以补的是 0（像素空间里等于
  ImageNet 均值色）。L312–333 的 `confidence`、`points`、`rays`、`intrinsics` 都经过 `_postprocess` / `_postprocess_intrinsics`
  去掉 padding，但 L338 的 `depth_features` 原样返回。DDAD 1216 × 1936（宽高比 1.59）不补边；KITTI dev 的 5 种尺寸
  （宽高比 3.30–3.31）上下共补 119–121 行，占补边后高度的 24.2–24.5 %【已核实，按 L36–58 计算】。
- 池化：特征网格 (h, w) 均匀覆盖补边后的图像 (padded_H, padded_W)。只保留 patch 中心落在有效图像里的格子：
  第 i 行有效当且仅当 pad_top ≤ (i + 0.5)·padded_H / h < pad_top + H，列同理（用 pad_left、W）。在有效格子上取均值和标准差，
  拼成 2C 维（预计 1,024 维），存 float32，同时记录有效格子数。不存空间特征图。若特征是扁平的 token 序列，按编码器的
  patch 网格还原成 (h, w)，并断言 h·w 与 token 数一致。注意：补边区域通过注意力仍会影响有效格子的特征，这一点无法裁掉，
  只在结果中注明。
- 补单元测试：KITTI 375 × 1242 与 376 × 1241、DDAD 1216 × 1936 的有效行列范围与手算一致；对一个人造特征图（补边格子填大值），
  池化结果不受补边格子影响。

### 3.2 目标与模型（评估端：要用 GT 标签）

- 三个头，各自独立训练，标签都来自 DDAD dev 的 r80 范围（R1 decomp dev）：
  - 尺度头：y = |log s*|
  - 结构头：y = log `abs_rel_oracle_s`，即帧 oracle 尺度对齐后的 AbsRel
  - 直接头：y = log `abs_rel_raw`
- 模型：岭回归，用 numpy 闭式解（`mg-fm` 和 `mg-repro` 都没有 sklearn，不新增依赖）。
  - 特征在训练折内标准化（均值和方差只用训练折估计）。
  - 有截距，不做 PCA。
- 超参：只调岭系数 λ，网格 10^{−2, −1, 0, 1, 2, 3, 4, 5}，共 8 个。
  - 在 DDAD dev 上做按场景分组的 5 折交叉验证：场景按名字排序后用 rng(20261208) 打乱，均分 5 组。
  - 选验证 MSE 最小的 λ，再用全部 DDAD dev 重新拟合。
  - 不用 KITTI 选任何东西。
- 主分数（写在算之前，RGB 和 +K 两行相同）：不引入额外学习权重的解析合成
  ŷ_total = (exp(ŷ_scale) − 1) + exp(ŷ_struct)，
  即预测的相对尺度误差加上预测的尺度对齐后 AbsRel。理由（用户指出，已核实）：KITTI dev 上 UniDepthV2+K 的 q80 失败
  95.3 % 是尺度型、4.7 % 是结构型、0 % 是仿射型（`20261215-160359_r2_kitti_analysis_dev/decomposition.csv`，609 / 30 / 0 帧），
  只用结构头会人为必败。尺度头、结构头、直接头（原始 AbsRel）三个分数都完整报告。

### 3.3 KITTI dev 上的判据（三条同时满足）

对每个变体的主分数 ŷ_total，标签是 KITTI dev 冻结的 q80（`r2_kitti_v1_constants.json`）：
1. q80 AUROC ≥ 0.70；
2. 比 `b1_flip_median` 高 ≥ 0.05（同一组帧；基线取自 `20261215-160240_r2_kitti_signals_dev`）；
3. 场景内 AUROC ≥ 0.60（R1 第 7 节的方法；KITTI dev 只有 7 个 drive，同时报告 drive bootstrap CI，仅作参考）。

只要 RGB 或 +K 至少一行三条同时满足，P1c 就记为"探索性阳性"；两行都报告。（确认点 3）

### 3.4 对照（与主分数用同一套流程）

- **B2 探针：** 特征换成 B2 图像统计（平均亮度、Laplacian 方差、饱和像素比例；与 E3 的 B2 定义相同），模型、CV、目标都相同。
  如果 B2 探针在 KITTI 上也满足三条判据，P1c 的阳性记为"可由图像统计解释"，不算阳性。
- **场景块置换标签（按长度分层）：** DDAD dev 的场景只有两种长度【已核实】：100 帧 52 个、50 帧 23 个。在同一长度层内随机排列，
  把每个场景的标签序列整体换给同层的另一个场景，场景内顺序不变，不截断、不丢帧。然后重新选 λ、重新拟合，再在 KITTI 上算 AUROC。
  重复 200 次，seed 20261208，得到零分布。报告主分数在零分布中的分位数。
- **均值预测：** 常数预测取 DDAD dev 的均值，用于回归指标（KITTI 上的 MSE、R²）作参照。它的 AUROC 恒为 0.5，不另报。

### 3.5 标注

所有 P1c 结果标为**探索性**：看过 P1a 之后设计；探针的训练标签来自 GT；KITTI dev 在 R2 和 P1a 中都已用过。
即使阳性，也只能作为在未见数据集（D-A26.1 的 R3'）上重新预注册的依据，不是结论。

## 4. 停止规则（D-A27，不改写 D-A26）

- 顺序：先做方向检查（CPU），再 P1b-lite，再 P1c，串行执行，GPU 与 CPU 重任务不并行。
- 日期（JST）：
  - 2026-12-16：方向检查完成。
  - 2026-12-20：P1b-lite 的判死结论。
  - 2026-12-27：P1c 结果。
  - **2026-12-29 为硬截止**，即 D-A26 的两周试点期。
- 失败的处理：
  - P1b-lite 判死：停止 crop 路线，不做全量 P1b。
  - P1c 不阳性（含被 B2 探针解释的情况）：停止探针路线。
  - 两者都没有进展，或到 12-29 仍没有阳性结果：**停止 P1 试点**，在 2 月中的决策点围绕顶会目标（CVPR / ICCV）重新立题。
    E3 / R1 / R2 / P1a / P1b-lite / P1c 的证据保留，作为顶会论文的动机章节。**不转审计论文。**
    这一条取代 D-A26.1 的失败分支（"完成审计论文"），由 D-A27.5 记录，D-A26 原文不改。
  - 失败之后**不追加**新的变体、特征层、头、池化或判据去"抢救"。
- 阳性的处理：P1c 阳性或 α 存活，都只说明值得在未见数据集上重新预注册（D-A26.1 的成功分支，nuScenes 优先，下载与磁盘另批），
  不改变 P1a 闸门未通过这一记录。

## 5. GPU 时间与磁盘（串行，估算【推测】）

估算依据：E3 的 UniDepthV2 DDAD dev 推理每个变体 88 分钟，6,350 帧，每帧两次前向（含翻转），折合约 0.42 秒每次前向（含 IO）；
E1 的 KITTI dev 推理每个变体约 8 分钟，3,193 帧，约 0.15 秒每次前向。

| 阶段 | 前向次数 | GPU 时间 | 磁盘 |
|---|---|---|---|
| 方向检查 | 0 | 0（CPU 约 10–20 分钟） | < 50 MB |
| P1b-lite DDAD | 600 帧 × 2 变体 × 4（s = 1、1.5、2.0、翻转） = 4,800 | 约 35 分钟 | 每帧统计量，另存 1/4 分辨率 float16 图约 1.1 GB |
| P1b-lite KITTI | 280 × 2 × 4 = 2,240 | 约 6 分钟 | 约 0.1 GB |
| P1c DDAD | 6,350 × 2 = 12,700 | 约 90 分钟 | 特征约 52 MB |
| P1c KITTI | 3,193 × 2 = 6,386 | 约 16 分钟 | 特征约 26 MB |
| 合计 | 约 26,000 | **约 2.5 小时**（含模型加载，留余量按 3.5 小时） | **约 1.3 GB**（E: 剩余 493 GB） |

P1c 不重复存深度图，T0 在内存里比对，每帧只记录是否一致和哈希。

## 6. 已确认的点（用户 2026-12-15）

1. 同意用 D-A27 把 P1c 作为探索性例外，放在闸门之前（D-A27.4）。
2. P1b-lite 判死：DDAD 和 KITTI 两个子集都要 |ρ| ≥ 0.3，且两边符号相同，才算存活（第 2.3 节）。
3. P1c：RGB 或 +K 任意一行三条判据同时满足，即记为探索性阳性（第 3.3 节）。
4. 变焦倍数 {1.5, 2.0}（第 2.2 节）。
5. 计划提交后，先实现并在干净提交上运行第 1.2 节的 0 GPU 方向检查。
