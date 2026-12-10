# Glossary: terms used in the Blueprint A wrap-up and the next stage

Source: the user's supplementary notes from the chat discussion (2026-12-10), recorded at the
user's request and referenced from `docs/decisions.md` (D-A17). The wording of each entry
follows the user's notes; run directories and documents are added for traceability.
Labels: 【已核实】 = from an official run; 【推测】 = interpretation, not tested; 【待核查】 = not yet checked.

## D-A16b

度量 FM 路面尺度判定实验（`configs/experiments/fm_road_scale_check.yaml`，结果见
`docs/fm_road_scale_check_results.md`，正式运行 `outputs/20261210-220758_clean_fm_road_scale_eval_dev`）。

- 【已核实】主行判定 WEAK。
- 【已核实】路面尺度能修正明显偏掉的尺度：UniDepthV2 + K 提升 24.5%，Depth Pro 提升 30.7%。
  但修正后没有任何一行超过原始的 UniDepthV2 无内参（0.0946）。MoGe-2 修正后反而变差。
- 【推测】路面平面尺度约有 3% 的噪声，而且只测量近处的尺度。当模型误差随深度变化时，把它当作全局
  尺度是有偏的。DA V2 上"路面尺度 ≠ 全图尺度"是同一个现象。

## G1 / G2 / G3

文献检索报告 `docs/literature/lit_scan_20261210.md` 里的三个候选空白。

- 决定：G2（用外参做测试时尺度修正）不再作为冲顶会的主贡献。

## 2611.17903

"Zoom In, Scale Out: Metric Depth Models Mistake Digital Zoom for Moving Closer"。

【待核查】以下三点：
- 是否覆盖更宽 FoV（zoom-out，s > 1）的方向；
- 是否用了驾驶数据；
- 是否测试了真实宽 FoV 的全幅输入。

## E2-0

按 arXiv 2611.20518 的协议复现它在 KITTI 上的偏差数字（Table F.2）。协议要点：
- MoGe 官方评测代码；
- 652 帧 annotated GT；
- 主点居中的 2:1 视图。

这是检验我们推理 pipeline 是否正确的硬性前提。

## E2-1 至 E2-3

- E2-1：比较输入方式，包括全幅、居中裁剪、多视角虚拟相机拼接。
- E2-2：在最好的输入方式上重做修正空间分析。
- E2-3：在该输入方式上叠加路面尺度修正。

## E3

多数据集的度量 FM 失败图谱。

- 数据集：KITTI、DDAD、nuScenes、Argoverse 2。
- 范围：多个模型、多种输入方式，并做分层统计。
- "oracle 阶梯"：原始 → 逐帧尺度 → 逐帧仿射 → 逐深度段尺度 → 逐区域尺度 → 剩余误差。
- 筛选：按五条标准选出 CVPR 2028 的候选问题。五条标准是：误差够大、普遍存在、不是协议造成的、
  还没人解决、有可行的信号。
- 判定时间：2 月中旬。

## 小论文 B 线

用 M5 唯一的正面结果写一篇 IV/ITSC 小论文。这个正面结果是俯仰和横滚的估计：在开发集上，俯仰误差中位数
0.16°（M2 为 0.28°），横滚误差中位数 0.45°（M2 为 0.66°），见 `docs/blueprint_a_t9_results.md`。
用户已决定暂时放弃这条线。
