# Zp 联合预检计划（Z-C 加 Z-B，MapAnything Apache 版）

**状态：** v2，用户已确认（2026-12-19）；D-A30 已写入 `docs/decisions.md`（第 6 节为同一文本）。

**v2 修订（用户 2026-12-19 审 v1 后）：**
1. Zp-C 改为两个候选监控器：M_probe 与 M_cos，各配编码器层对照；基线定为三项（第 2.5 节）。
2. Zp-C 加场景内 AUROC 要求，λ 改用合并折外 log-loss 选择（第 2.5 节）。
3. 标签与坐标的三处细节：DDAD 位姿、KITTI 标注深度对齐与裁剪区、KITTI 位姿链测试与平移门限（第 2.3 节）。
4. Zp-B 改用窗口 8 帧的中位数（第 2.4 节）。

**批准（用户 2026-12-19）：** Q-a 至 Q-e。可以建 `mg-ff3d`、下载权重与固定提交的 dinov2 代码；写完代码先送审 diff，再做冒烟，冒烟确认后才跑全量 dev GPU。`CLAUDE.md` 不改。

**依据：**
- `docs/replanning_after_x0.md` v2，以及用户 2026-12-19 的决定：Q1 选 Z-C 加 Z-B；Q2 / Q3 只批 Zp-0；Q4 三处修正；Q5 先只用 MapAnything。
- 文献事实：`docs/z/z_lit_notes.md`。

**标签：**
- 【已核实】：本次 Zp-0 直接读到的文件、代码或论文原文，来源逐条写明；
- 【推测】：未检验的判断；
- 【待核查】：尚未查清的外部事实。

---

## 1. Zp-0 核查结果（0 GPU、0 下载权重）

做法：
- 只读取以下元数据，均为小文件，存于 scratchpad，不进仓库：
  - Hugging Face 的模型 API、`config.json`、`README.md`；
  - `model.safetensors` 的文件头：HTTP Range 只取前 91,448 字节，不下载权重；
  - GitHub 的 `pyproject.toml`、`README.md`、`CHANGELOG.md`、`mapanything/models/mapanything/model.py`、`mapanything/utils/image.py`；
  - UniCeption 0.1.7 的 PyPI 元数据及其 `dinov2.py`；
  - arXiv 2509.13414v3 的 HTML 全文。
- GitHub 仓库 `facebookresearch/map-anything` 读的是 main 分支，当前提交 b9e220c（2026-12-12），版本 1.1.4。

### 1.1 权重文件【已核实】

| 仓库 | 提交 | 许可 | gated | 文件 |
|---|---|---|---|---|
| `facebook/map-anything-apache` | 00f9c245（2026-02-04） | apache-2.0 | 否 | `model.safetensors` 4,914,062,480 B（4.58 GiB），SHA256 `fa06c0fd…5201`；`config.json` 5,776 B；`README.md` 1,374 B |
| `facebook/map-anything`（NC，只作对照） | a1d87e90 | cc-by-nc-4.0 | 否 | 大小相同，SHA256 `981f060c…a3a0`；`config.json` 与 Apache 版逐字节相同 |

- 文件头里全部张量都是 F32，共 **1.2285B 参数**。分布如下：
  - 编码器 683.1M；
  - 多视角 Transformer（`info_sharing`）453.4M；
  - `ray_dirs_encoder` 31.8M；
  - `depth_encoder` 29.7M；
  - 稠密头 20.1M，位姿头 6.1M，尺度头 0.4M；
  - 其余为位姿和尺度的输入编码器，各约 1M。
- **更正两处旧数字：**
  1. v2 复盘里"约 0.56B、约 2 GB"有误。0.56B 来自 DA3 Table 2，对应 2025 年 9 月的 V1：ViT-L 编码器，加 736 维、24 层的随机初始化 Transformer（2509.13414v3，Fig. S.3 图注）。
  2. 现在 HF 上的是 V1.1（README："Latest release on Jan 20th 2026"；CHANGELOG 1.1.0 发布于 2026-01-18）。

### 1.2 架构，来自 `config.json` 与 `model.py`【已核实】

- **编码器：** DINOv2 ViT-G 的前 24 层，1536 维，patch 14，使用 register token。
- **多视角融合：** 16 层交替注意力（逐帧 / 全局），1536 维，24 头。
  - 中间输出取第 7、11 层（`indices: [7, 11]`），加上最后一层，一起送进 DPT 头。
  - 区分参考视角与非参考视角（`distinguish_ref_and_non_ref_views: true`）；输入列表的第一个视角是参考视角。
- **scale token：**
  - 一个可学习的 1536 维全局 token（`model.py` L225），作为额外输入 token 与所有视角一起进入多视角 Transformer（L1584–1595）。
  - 它在最后一层的输出（`additional_token_features`，L1668）进入 `scale_head`（MLP，exp 激活），得到 `metric_scaling_factor`，每个窗口一个标量（L1517–1532）。
  - 这个标量乘到无尺度的点图和深度上（L1700–1702）。
  - 所以模型本身就是"无尺度结构 × 一个窗口级度量尺度"的分解形式。这正好对应 Z-C（结构）加 Z-B（尺度）：
    - Z-C3 的尺度特征直接取 scale token 的末层输出；
    - Z-B 的比较对象就是 `metric_scaling_factor`。
- **原生置信度：** DPT 稠密头输出逐像素 `conf`（exp，下限 1），以及 `non_ambiguous_mask`。README 另有 `use_multiview_confidence`，即多视角深度一致性置信度，默认关闭。
- **+K 接口：**
  - `infer()` 可以接收 `intrinsics`（3×3），内部转成射线方向。它经 `ray_dirs_encoder` 编码，在多视角 Transformer 之前与编码器特征融合（L1575–1580）。
  - `intrinsics` 与 `ray_directions` 只能二选一。
  - 内参不含尺度信息，所以喂 K 之后度量尺度仍由图像预测。
  - 深度、位姿、`is_metric_scale` 等其他几何输入，Zp 一律不用：要么不可得，要么会泄漏度量信息。
- **输入分辨率：** `load_images` 默认 `fixed_mapping`，最长边 518，按最近的长宽比取尺寸。
  - DDAD 1936×1216（长宽比 1.592）→ 518×336；
  - KITTI 约 1242×375（3.31）→ 518×168（3.083 档）。
  - 训练时长宽比范围是 3:1 到 1:2（论文附录 B），**KITTI 略超出**。

### 1.3 训练数据：原文依据【已核实，2509.13414v3 HTML Table 1 与正文】

Table 1 原文结构：

| 段 | 数据集 |
|---|---|
| 训练，表头下的前 6 行 | BlendedMVS、Mapillary Planet-Scale Depth、ScanNet++ v2、Spring、TartanAirV2-WB、UnrealStereo4K |
| "Additionally used for our CC BY-NC model:" | Aria Synthetic Environments、DL3DV-10K、Dynamic Replica、MegaDepth、MVS-Synth、ParallelDomain-4D、SAIL-VOS 3D |
| 留出基准 | ETH3D、ScanNet++ v2、TartanAirV2-WB |

- 正文原句的意思：Apache 2.0 版"trained on six datasets"，CC BY-NC 版"trained on an additional seven datasets (see Table 1)"；讨论部分重复了"6 对 13"。
- 所以 Apache 版的训练集就是上表前 6 行。
- **结论：**
  - Apache 版训练集不含 KITTI、Virtual KITTI、DDAD、nuScenes、Waymo、Argoverse、Cityscapes；
  - NC 版另有 ParallelDomain-4D（合成驾驶）。
  - 论文 RobustMVD 表中，"评估集在训练分布内"会用灰字标出，KITTI 一列的 MapAnything 不是灰字，与此一致。
- **残余风险：**
  1. **【待核查】版本对应。** Table 1 没有按版本区分；Fig. S.3 图注只说 V1.1 与 V1 的"主要区别"是编码器和融合层。V1.1 的 CHANGELOG 新增了 AerialMegaDepth 的数据格式支持（航拍，不是驾驶数据），但没说它进了 Apache 版训练。我能找到的依据都指向 6 个数据集不变，没有找到更直接的说明。
  2. **【推测】地理重叠。** Mapillary Planet-Scale Depth 是众包街景（约 7.1 万场景），可能含与 DDAD（美国、日本）或 KITTI（卡尔斯鲁厄）同一城市的街景。那不是同一批帧，但存在外观上的分布重叠。在论文里写明即可，不影响"未见数据集"的定义。

### 1.4 依赖与环境【已核实】

- `pyproject.toml` 1.1.4：
  - `requires-python >=3.10`，不固定 torch / CUDA（README 原文）；
  - 固定 `opencv-python-headless==4.10.0.84`、`uniception==0.1.7`、`rerun-sdk~=0.46.0`，另需 `hydra-core`、`python-box`、`trimesh`、`pillow-heif` 等。
  - rerun 0.46 重新支持 Python 3.10（仓库提交 b9e220c 的说明）。
- UniCeption 0.1.7 需要 `torchaudio`、`jaxtyping`、`timm`、`einops`、`torchmetrics`、`minio`、`scikit-learn`、`rerun-sdk`。
- **`mg-fm` 不能直接用。** `mg-fm` 是 Python 3.10.11、torch 2.5.1+cu124、`opencv-python-headless==4.11.0.86`、numpy 2.2.6（`docs/envs/mg-fm.freeze.txt`）。装 MapAnything 会把 OpenCV 降到 4.10，并加入十几个新包，等于修改一个已冻结的环境。**结论：需要新建 `mg-ff3d`。**
- **构建时会联网取代码：**
  - UniCeption 的 DINOv2 编码器在构建模型时调用 `torch.hub.load("facebookresearch/dinov2", ..., pretrained=False)`（`dinov2.py` L88–102）；
  - `MapAnything._from_pretrained` 会把 `torch_hub_pretrained` 设为 False（`model.py` L96–104），所以**只拉 dinov2 仓库代码，不拉 DINOv2 权重**。
  - 但 torch hub 默认取 main 分支。为可复现，建环境时要把 dinov2 代码固定到一个提交，放进 hub 缓存并记录哈希；之后用 `HF_HUB_OFFLINE=1` 离线运行。
- **显存：**
  - 官方只有 H200 的曲线，没有 12 GB 数字。
  - 权重 fp32 占 4.9 GB；README 推荐 bf16 autocast 加 `memory_efficient_inference=True`（`minibatch_size=1` 最省）。4070 为 Ada 架构，支持 bf16。
  - DDAD 每视角 37×24 = 888 个 patch，8 视角约 7.1k 个 token。【推测】能放进 12 GB，Zp-1 的第 0 步实测。
  - 放不下时的退路：权重转 bf16（约 2.5 GB）。这会改变数值，必须记录。
- **磁盘：** 权重 4.6 GiB，环境约 6–8 GB【推测】，全部放 E:（剩 491 GB）。

---

## 2. Zp 设计（按用户 2026-12-19 的 Q4 修订）

### 2.1 数据与窗口

- **数据：** 只用 development。
  - DDAD dev 75 个场景，`CAMERA_01`，6,350 帧；
  - KITTI dev 7 个 drive：0005、0095、0026、0011、0001、0020、0042，共 3,193 帧。
- **窗口：**
  - 8 个连续帧，步长 4。
  - 因果：窗口以帧 t 结束，只含 t−7 … t。
  - **参考视角为最新帧 t**，视角顺序为 t, t−1, …, t−7，因为部署时关心的是最新帧。
  - 估计：DDAD 约 1,500 个窗口，KITTI 约 790 个。
- **+K：** 主行喂入标定内参，内参按我们自己的缩放和裁剪同步变换。
  - 理由：与 Z-B 的安装高度一样属于部署时可得的标定；我们 P1c 中只有 +K 一行有信号。
  - −K 只作次要行，见 Q-c。
- **预处理：**
  - 不用 `load_images`，自己做缩放加中心裁剪，到 DDAD 518×336、KITTI 518×168；
  - 内参同步变换，配单元测试（CLAUDE.md 第 2 节）；
  - KITTI 长宽比略超训练范围，结果按数据集分开报告。

### 2.2 方法端运行（Zp-1，GPU，在 GT guard 下）

对每个窗口存以下内容，都不含 GT：
- **几何：** 逐帧 `depth_z`（fp16，处理后分辨率）、`conf`、`non_ambiguous_mask`、相机位姿（四元数和平移）、预测内参、`metric_scaling_factor`。
- **特征**（逐视角，对 patch token 取均值池化，fp16）：
  1. 编码器输出：DINOv2 第 24 层，在 +K 射线融合之前，是逐图特征；
  2. 多视角 Transformer 第 7、11 层和最后一层；
  3. scale token 的末层输出（1536 维）。scale token 在中间层的输出能否取到，【待核查】，要看 UniCeption 的实现。
- **运行约束：**
  - 方法端入口沿用 `data/ddad_guard.py` 与 KITTI GT guard，拒绝 LiDAR、位姿、OXTS 和标注深度；
  - 离线运行；
  - 写 manifest，记录权重 SHA256 和 dinov2 hub 提交。
- **第 0 步冒烟：** 1 个 DDAD 场景、1 个 KITTI drive，各 3 个窗口，实测显存与耗时，不进结果。

### 2.3 评估端标签（Zp-2，CPU，只在评估入口）

- **GT 深度：**
  - DDAD：LiDAR 投影（E3D-1 已核对，与官方 `gt_val` 一致）；
  - **KITTI：官方标注深度 `data_depth_annotated.zip`**，沿用 A0 的 `data/kitti_annotated.py`，不用 monodepth2 原始投影（A0-1 的教训）。标注深度与 `image_02` **按 (0, 0) 直接对齐，不平移**；A0-1 里的 (1, 1) 只是 monodepth2 原始投影相对标注深度的偏移，与此处无关。KITTI 每个 drive 首尾各 5 帧没有标注，这些帧不进标签。
  - 两边都用 1 < gt < 80 m，裁剪到 [1, 80]。
  - 预测深度用双线性插值，**只映射回中心裁剪所对应的原图子区域**，在该子区域内的 GT 像素上评估。KITTI 再与 Garg crop 求交。
- **尺度标签：** s\*_w = 窗口内所有帧所有 GT 像素上 gt / pred 的中位数，pred 为模型自己的度量输出。
  - 尺度失败：|log s\*_w| > 0.10（D-A28.4 绝对容限）。
- **一级标签 1，结构：** 用窗口的单一尺度 s\*_w 对齐后，逐帧 AbsRel 的平均。用同一个尺度，所以窗口内各帧尺度不一致也算结构误差。
  - 结构失败：> 0.10；0.15 作敏感性行。
- **一级标签 2，位姿（与结构并列）：** 每个非参考帧 j 相对参考帧的位姿：
  - 旋转误差 e_R = ∠(R̂ᵀR)；
  - 平移方向误差 e_t = ∠(t̂, t)，只在真值平移 **≥ 2.0 m** 时计算，否则记为不可评估（停车或低速）。在 1.0 m 的短基线上，几厘米的抖动就会超过 5°。
  - 窗口取 max_j（e_R 取全部非参考帧；e_t 只取可评估的帧）。
  - 位姿真值只在评估端使用：
    - **DDAD：** `data/ddad.py` 中的 `T_world_cam`（来自 `img["pose"]`）本身就是 `CAMERA_01` 的世界位姿，**不再乘 `CAMERA_01` 外参**。相对位姿 = T_world_cam(t)⁻¹ · T_world_cam(j)。
    - **KITTI：** OXTS → IMU → Velodyne → 校正后的 cam2，组成 6-DoF 链路，**配专门的单元测试**：合成位姿的往返一致性；纯前向运动下平移落在 +Z；标定矩阵的组合顺序。
  - 位姿失败：max e_R > 1.0° 或 max e_t > 5.0°。敏感性行 2.0° / 10°。
  - 窗口约 0.7 s，正常行驶的帧间旋转很小，所以取比 AUC@5 更紧的 1°；最终阈值由你在看数据前定。
- **百分位标签：** q80 只作描述，不作判据（D-A28.4）。

### 2.4 Zp-B 的量（评估端；按用户修正拆成两项）

- **定义**（窗口 w；同一窗口的 8 帧共享一个 `metric_scaling_factor`，所以用上全部 8 帧）：
  - **c_FM,w（主口径）：** 窗口内各帧局部路面高度的中位数。逐帧做法：
    - 把 MapAnything 的度量深度双线性上采样回原图的裁剪框；
    - 配上该帧的路面掩码，拟合路面平面，求相机到平面的高度。
    - 路面掩码沿用方法端已有的 DDAD / KITTI 路面掩码（X0 配置里的 `road_masks`，以及 KITTI 的 TwinLiteNet++）；
    - 平面拟合规则沿用 `geometry/fm_road_scale.estimate_fm_plane_scale`，只读导入，不改冻结文件。
    - 路面像素不足的帧不计入；可用帧少于 4 帧的窗口记为锚点不可用。
  - **c_FM,ref（消融对照）：** 只用参考帧的局部路面高度。
  - **s_anchor,w = H_cal / c_FM,w。** H_cal：DDAD 用标定的 `CAMERA_01` 外参 z（D-A22.1）；KITTI 用 1.65 m。
  - **c_LiDAR,w：** 对称地取窗口内对应帧的 3D LiDAR 路面高度的中位数。逐帧平面复用 X0 的 `eval/x0_eval.py::lidar_road_plane`（LMedS，回退到标定平面时记录来源）。只在评估端。
- **分解恒等式：**

  log(s_anchor,w / s\*_w) = log(H_cal / c_LiDAR,w) − log(s\*_w · c_FM,w / c_LiDAR,w)

  - 第一项是数据集常数：标定高度与 LiDAR 路面的差。D-A22.1 中 DDAD 约 4 %；Blueprint A T3 中 KITTI 按日期在 1.65–1.70 m 之间。
  - 第二项是 FM 路面几何的偏差。
- **Zp-B(a) 离散度：** 两个数据集都满足

  p90_w |log(s_anchor,w / s\*_w) − m_D| ≤ 0.05

  - m_D 是该数据集 dev 窗口的中位数。日后在 test 上，m_D 从 dev 冻结，不重新估计。
  - 对照线是单帧锚点的 p90 0.07–0.10（D-A28.3）。
- **Zp-B(b) 几何偏差：** 两个数据集都满足

  |median_w log(s\*_w · c_FM,w / c_LiDAR,w)| ≤ 0.015

- **描述行：**
  - 锚点与模型自带尺度对比：|log(s_anchor,w / s\*_w) − m_D| 与 |log s\*_w| 的分布；
  - 锚点可用率：路面像素不足时窗口拒识，记入覆盖率。

### 2.5 Zp-C 的量（分析端，CPU）

- **探针：** 窗口特征 = 各视角池化向量的均值，与 2610.35806 相同。标准化后，在训练折里拟合 128 维 PCA，再接 ℓ2 逻辑回归；正则强度 λ 按**合并的折外预测 log-loss** 选择：
  - DDAD：按场景分组 5 折；
  - KITTI：只有 7 个 drive，改用 7 折留一 drive（LODO）。
- **层：**
  - 预注册主层是**多视角 Transformer 最后一层**，与 2610.35806 默认取末个全局注意力层对应；
  - 第 7、11 层只作描述。
- **迁移方向：**
  - DDAD dev → KITTI dev；
  - KITTI dev → DDAD dev（训练集只有 7 个 drive，偏小，结果按此解读）。
- **两个候选监控器**（都取预注册主层，即多视角 Transformer 最后一层）：
  - **M_probe：** 上述线性探针；
  - **M_cos：** 免训练跨视角分歧（2610.35806）= 1 − 视角间两两余弦相似度的均值。不需训练，所以没有迁移方向，直接在两个数据集上评估。
- **各自的编码器层对照：**
  - **E_probe：** 同一探针流程，只用逐图编码器特征；
  - **E_cos：** 同一余弦分歧，在编码器层上计算。
- **要击败的基线（三项）：**
  1. 原生置信度取负：−mean(conf) 与 −min(conf)，取较好者，并记录取了哪个。冒烟时顺带看 `use_multiview_confidence` 的额外耗时；如果几乎为零，其置信度也并列记录。
  2. 路面以上像素的中位 log 深度（参考帧），对应 X0 的 B_raw；
  3. **B2 图像统计探针**（P1c 定义：平均亮度、Laplacian 方差、饱和像素比例），流程与 M_probe 相同。
- **对照：**
  - **场景块置换（不分层）：** 在数据集内按场景整块打乱标签，200 次，λ 每次重选。
    - 不按长度分层。P1c 第 5 节显示，按长度分层的置换保留了"50 帧 / 100 帧场景"的外观差异，不是无信息零分布。
  - **长度混杂探针：** 只用"该 DDAD 场景是 50 帧"这一标签训练的探针，迁移到 KITTI 的 AUROC，作上界对照。
- **判据 Zp-C：** 结构、位姿两个一级标签中**至少一个**，**M_probe 或 M_cos 之一**在**两个方向上都**过线即算通过。
  - "两个方向"：M_probe 指 DDAD → KITTI 和 KITTI → DDAD；M_cos 指 DDAD 和 KITTI 两个数据集。
  - 过线指以下五条全部满足：
    1. 合并 AUROC ≥ 0.70，按场景 / drive 的聚类 bootstrap 95 % CI 下限 > 0.5；
    2. **场景内 AUROC ≥ 0.60**：在贡献正负配对的场景内计算后合并。只在这类场景 ≥ 3 个且正例 ≥ 20 时检查，否则记为不可检查，不算未过；
    3. 比三项基线中最好的高至少 0.05；
    4. 比自己的编码器层对照（E_probe 或 E_cos）高至少 0.05（Z-C2）；
    5. 高于置换零分布的 q95，也高于长度混杂探针。M_cos 不经训练，只看长度混杂探针这一项。
- **Z-C3（预注册的阴性对照，不是闸门）：**
  - 同一主层探针，加上单独的 scale token 探针，去预测尺度失败（|log s\*_w| > 0.10）；
  - 与基线 |log metric_scaling_factor 相对 dev 中位数的偏离| 和 log 深度比较。
  - **预期：** 不显著优于基线。
  - 如果 scale token 探针明显优于基线，作为与预期相反的信息报告，交你决定是否改动 Z-B 的设计。这不算抢救：它不改变 Zp-B 的判据。

### 2.6 判定与后续

| 结果 | 处理 |
|---|---|
| Zp-a：两个数据集上，结构失败率和位姿失败率都 < 10 %（或都 > 90 %） | Z-C 没有可监控的失败，Z-C 停 |
| Zp-a：两个数据集上，尺度失败率都 < 10 % | Z-B 没有要认证的量，Z-B 降为描述 |
| Zp-C 过、Zp-B 过 | 写 Z 的正式计划，在未见数据上预注册 |
| 只过一个 | 交你决定是否只做那一半 |
| 都不过 | 停 Z，不换模型、不调阈值抢救（D-A27.5），回到复盘 |

- **探索性定位：** KITTI dev 已用于 R2、P1a、P1c、A0、X0，DDAD dev 已用于 E3、P1、X0。所以 Zp 的阳性只说明值得在未见数据上预注册，不是结论。未见数据可以是 DDAD test 的新冻结配置，也可以是 nuScenes（需单独批准下载）。到时再定。
- 阈值在第一个 Zp 结果出来之前可以改；之后不改（D-A29.6 的规则延续）。

### 2.7 资源与时间【推测】

- **下载**（需批准）：
  - `facebook/map-anything-apache` 权重 4.58 GiB，SHA256 下载后核对；
  - dinov2 hub 代码（MB 级，固定提交）；
  - `mg-ff3d` 的 pip 包（约 3–5 GB，含 torch）。
- **环境** `E:\venvs\mg-ff3d`（需批准）：
  - Python 3.10.11，与现有环境一致；
  - torch 2.5.1+cu124，与 `mg-fm` 相同的已验证组合；
  - 按 `pyproject` 装 MapAnything 1.1.4，固定在 b9e220c；
  - freeze 写进 `docs/envs/`。
  - 如果某依赖不支持 3.10，就换 3.12，并先告诉你。
- **GPU：** 约 2,300 个窗口，每窗口 8 视角，估计 1–3 s，主行总计 ≤ 2 h；−K 次要行另需同样时间。CPU 任务不与 GPU 并行。
- **CPU：** 标签与路面平面约 1–2 h，探针与 200 次置换约 0.5–1 h，串行。
- **存储：** 深度 fp16 加特征，< 20 GB。
- **要写的代码**（批准后，每个几何 / 度量函数配单元测试）：
  - `models/fm_mapanything.py`：预处理、K 变换、特征钩子；
  - `scripts/run_zp_infer.py`：GT guard、manifest；
  - `eval/zp_labels.py`：窗口尺度、结构、位姿误差、路面高度；
  - `scripts/run_zp_eval.py`；
  - `scripts/run_zp_analysis.py`：探针、基线、置换；
  - `configs/experiments/zp_precheck.yaml`；
  - `docs/z/zp_dev_log.md`。

---

## 3. 需要你决定的

| 题 | 内容 | 我的建议 |
|---|---|---|
| Q-a 批准 | 下载权重（4.58 GiB）、dinov2 hub 代码与 pip 包；建 `mg-ff3d`；之后写代码、跑 dev-only GPU | 先建环境，做冒烟（第 2.2 节第 0 步）并报告显存，再跑全量 |
| Q-b 阈值 | 结构 0.10；位姿 1° / 5°；尺度 0.10；Zp-B 0.05 / 0.015；Zp-C 0.70 / +0.05 | 看数据前由你定稿 |
| Q-c −K 次要行 | 是否同时跑 −K，GPU 翻倍 | 先只跑 +K；如果 Z-C3 的结论依赖 K，再补 −K |
| Q-d 窗口 | 8 帧、步长 4、参考帧为最新帧 | 照此；16 帧取决于冒烟时的显存 |
| Q-e D-A30 | 按第 6 节草稿写入 `docs/decisions.md` | 你批准本计划时一并写入 |

---

## 4. 不做的事

- 不碰 test 切分。
- 方法端不用 LiDAR、位姿、OXTS、标注深度。
- 不用 MapAnything 的深度、位姿、尺度输入。
- 不改冻结的 Blueprint A 文件；`mg-repro`、`mg-fm` 不动。

---

## 5. 与研究主线的对照（D-A19a）

- 服务核心问题：
  - 子问题 1：度量距离可信，当且仅当结构与尺度都可信；
  - 子问题 2：结构失败与尺度失败各自的运行边界；
  - 子问题 3：带错误率控制的接受 / 拒识。
- 输出是接受或拒识，不是修正后的深度。不偏离主线。

---

## 6. D-A30（已写入 `docs/decisions.md`）

```
## 2026-12-19: D-A30 direction after X0: decomposed trust certificate for feed-forward multi-view 3D FMs (Z-C + Z-B), joint pre-check Zp first (status: accepted, user 2026-12-19)

Basis: docs/x0/x0_precheck_results.md (X0-b failed, 3b7a896); docs/replanning_after_x0.md v2 and
docs/z/z_lit_notes.md (8a434bc); user decisions of 2026-12-18 / 2026-12-19. No audit paper (D-A27.5 stands).
- D-A30.1 (route, Q1): the main line is Z: for feed-forward multi-view 3D foundation models, structure (scale-free
  geometry and relative pose) and metric scale are monitored separately. Z-C: a cross-view feature monitor for
  structure failure with risk-controlled acceptance; Z-B: a window-level metric-scale certificate from an explicit
  external anchor (mounting height). A metric distance is accepted only if both pass. Z-A (region-level
  flow-based structure certificate) is descriptive only. Y is not pursued; Y0-0 is cancelled. The v1 idea
  "parallax-backing certificate" is withdrawn (parallax is up to scale; the frozen-frame difference is logically
  inverted; Z is not tied to the X0 corridor).
- D-A30.2 (model, Q5): Zp uses MapAnything Apache 2.0 (facebook/map-anything-apache, V1.1, model.safetensors
  SHA256 fa06c0fd...5201), whose training data (2509.13414v3 Table 1, six datasets) exclude KITTI, DDAD and
  nuScenes. pi3 is added only after Zp-C passes. DA3 metric / nested are not used for metric comparison on DDAD
  (DDAD and Waymo are in their training data).
- D-A30.3 (pre-check): Zp = development-only joint pre-check, plan docs/z/zp_plan.md v2, with the binding
  corrections of the user (2026-12-19). Zp-B: computed from all 8 frames of a window (median of per-frame road
  heights, the reference frame alone as an ablation), split into (a) dispersion after removing the dataset constant
  and (b) geometric bias against the LiDAR road height. Labels: KITTI structure from the official annotated depth
  (aligned (0, 0) with image_02), relative pose error as a co-equal primary label (DDAD T_world_cam is already the
  CAMERA_01 pose; KITTI OXTS -> IMU -> Velo -> rect cam2 chain unit-tested; translation direction only for
  ground-truth translation >= 2.0 m), absolute tolerances. Zp-C: two candidate monitors, a linear probe (M_probe) and
  a training-free cross-view cosine divergence (M_cos), each with an encoder-layer control (E_probe, E_cos);
  baselines negative native confidence, median log depth above the road, B2 image-statistics probe; pooled AUROC
  >= 0.70 and within-scene AUROC >= 0.60 when checkable; lambda chosen by pooled out-of-fold log-loss (DDAD 5-fold by
  scene, KITTI leave-one-drive-out); unstratified scene-block permutation and a scene-length confound probe; the
  scale token for Z-C3.
- D-A30.4 (resources, Q-a / Q-c / Q-d): approved by the user on 2026-12-19: environment mg-ff3d on E: (mg-repro and
  mg-fm unchanged), download of the MapAnything Apache weights (4.58 GiB) and of dinov2 hub code at a pinned commit,
  then code and dev-only GPU runs. Main row +K only; windows of 8 frames, stride 4, latest frame as reference.
- D-A30.5: Zp thresholds can be changed by the user until the first Zp result exists; after a failure no rescue
  variants (D-A27.5).

Research-statement check (D-A19a): serves the core question. Sub-question 1 (a metric distance is trustworthy
when both its structure and its scale are), sub-question 2 (operating boundaries of structure failure and of
scale failure, separately), sub-question 3 (acceptance / abstention with controlled error rates). The output is an
acceptance decision, not a corrected depth. Not off the main line.
```
