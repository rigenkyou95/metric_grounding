# α' 前置核查开发记录

计划：`docs/alpha/alpha_precheck_plan.md` v2。配置：`configs/experiments/alpha_pre_v1.yaml`。

## 2026-12-20 冒烟（未提交的代码，工作区不干净，仅作冒烟）

范围：DDAD dev 第一个场景 `000000`（50 帧）；KITTI dev 第一个 drive `2011_09_26_drive_0005_sync`（154 帧）。

| 阶段 | 运行目录 | 结果 |
|---|---|---|
| GPU 推理，DDAD | `outputs/20261220-164523_alpha_pre_infer_ddad_smoke` | completed；GT guard 无拦截 |
| GPU 推理，KITTI | `outputs/20261220-164614_alpha_pre_infer_kitti_smoke` | completed；GT guard 无拦截 |
| 方法端，DDAD | `outputs/20261220-164709_alpha_pre_signals_ddad_smoke` | completed；GT guard 无拦截 |
| 方法端，KITTI | `outputs/20261220-165016_alpha_pre_signals_kitti_smoke` | completed；GT guard 无拦截 |
| 评估端 | `outputs/20261220-165640_alpha_pre_eval_smoke` | completed |

**GPU（RTX 4070）：**
- 每帧前向的中位数：DDAD 0.115 s，KITTI 0.071 s。显存峰值 7.1 GB / 6.9 GB。
- 含读图、哈希和写盘的整段耗时：DDAD 约 0.45 s/帧，KITTI 约 0.16 s/帧（扣掉约 20 s 模型加载后的粗估）。
- 输出没有非有限值（fp16 下也没有）。预测内参与输入内参之比 fx_pred / fx_in：DDAD 0.87–0.92，KITTI 1.01–1.08。

**单视图度量尺度检查（计划第 2 节）：**
- H_cal / c_F1 的中位数：
  - MapAnything：DDAD **1.447**（p10–p90 1.39–1.50），KITTI 0.973（0.88–1.11）；
  - UniDepthV2+K：DDAD 1.066，KITTI 1.120。
- DDAD 超出 [0.8, 1.25]，按计划停下报告，不进入正式运行。
- 【推测】这与 Zp 多视图窗口在 DDAD 上约 29 % 的系统尺度偏差（`docs/z/zp_results.md`）同号、量级相近：单视图模式本身照常输出度量尺度（KITTI 正常），DDAD 上是同一个域偏差。

**CPU：**
- 方法端每行（一帧一个骨干）的中位耗时：DDAD 1.76 s，KITTI 1.13 s。主要耗时是 F1 的 LMedS 平面拟合（每帧约 1.4 s，Blueprint A 冻结代码，未改）。
- 评估端每帧的中位耗时：DDAD 0.49 s，KITTI 0.37 s。
- F1 回退：KITTI 0005 上 1 / 154 帧（两个骨干相同），DDAD 0 / 50。

**冒烟数字（单个场景 / drive，不作任何推断）：**
- DDAD `000000`：两个骨干在两套半宽下危险帧都是 0 / 50。
- KITTI 0005：MapAnything 危险率 0.52（1.5 m）/ 0.56（1.0 m），UniDepthV2+K 0.32 / 0.40；B_raw 场景内 AUROC MapAnything 0.74 / 0.72，UniDepthV2+K 0.91 / 0.86。
- CRC：每个数据集只有 1 个场景，全部记为 `pool_too_small`，代码路径由单元测试覆盖。

**单元测试：** `tests/test_alpha_pre.py` 16 个全部通过。

**经用户确认放行（2026-12-20）：**
- 用户确认：KITTI 冒烟比值 0.973 说明单视图模式正常输出度量尺度。
- DDAD 的 1.447 与 Zp 8 视图窗口已核实的 DDAD 系统尺度偏置一致（exp(+0.345) = 1.412），属于预期内的域偏差，不是模式失效。
- 处理：不改代码，不改阈值，不加重标定变体。按计划 v2 原样在干净提交上正式运行，DDAD 尺度偏差作为一条结果写进报告。

## 2026-12-20 至 12-21 正式运行（提交 e408af4，干净）

用一个驱动脚本串行运行，GPU 与 CPU 不并行。全部 completed，GT guard 无拦截。

| 阶段 | 运行目录 | 墙钟时间 |
|---|---|---|
| GPU 推理，DDAD | `outputs/20261220-170325_alpha_pre_infer_ddad` | 18 min |
| GPU 推理，KITTI | `outputs/20261220-172149_alpha_pre_infer_kitti` | 34 min |
| 方法端，DDAD | `outputs/20261220-175543_alpha_pre_signals_ddad` | 3.7 h |
| 方法端，KITTI | `outputs/20261220-213503_alpha_pre_signals_kitti` | 6.0 h |
| 评估端 | `outputs/20261221-033450_alpha_pre_eval` | 58 min |

- CPU 耗时约是冒烟推算的 3 倍：6 个进程并行时，每帧的 F1 LMedS 变慢。与 Zp 的教训相同。
- 结果见 `docs/alpha/alpha_precheck_results.md`（定稿，D-A33）。

