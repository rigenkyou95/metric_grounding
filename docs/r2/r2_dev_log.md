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

## 4. dev CPU 第一轮（2026-12-15，干净提交 cbe39d1）

| 运行 | 结果 |
|---|---|
| `outputs/20261215-144217_r2_ddad_combo` | 完成（dirty False）；LOSO AUROC 与 R1 `monitor.csv` 逐位相等（0.7436446772893546） |
| `outputs/20261215-144219_r2_kitti_f1_dav2_metric_vkitti_vits_none_dev` | 完成（dirty False），55 min；GT guard 0 次拦截 |
| `outputs/20261215-153718_r2_kitti_eval_dev` | **失败**，无 manifest。两个脚本错误：(1) T0-a 的计数把输入记录里同在哈希表中的 manifest 文件也算进去（12778 ≠ 12772）；逐文件哈希比对本身没有报错，即 4 个复用运行的 12772 个 npy 全部与记录一致；(2) T0-d 的描述性容差写成 inf，manifest 的严格 JSON 拒绝写入 |

修正：T0-a 改为在比对处计数；T0-d 容差记为 null。

## 5. 预跑（脏树，修正未提交；只用来发现脚本错误，不作正式记录）

| 运行 | 结果 |
|---|---|
| `outputs/20261215-154022_r2_kitti_eval_dev_prelim` | 完成。T0-a 通过（12772 / 12772）。T0-d（描述）：12772 行，79.1 % 逐位相同，差值中位 0，|差| p99 0.0021，最大 0.0237（7 变体配对比 4 变体配对像素少） |
| `outputs/20261215-154302_r2_kitti_signals_dev_prelim` | **失败**：T0-e 5599 / 12772 行不逐位相等，最大差 1.7e-16。原因：V0 每个无序对只算一次 log(a/b)（a 为排序靠前的模型），R2 用有序对 log(v/m)，取绝对值后差在末位。修正：按 V0 的方向读取有序对（`v0_s3`，新增单元测试与 `s3_per_model` 逐位相等） |
| `outputs/20261215-154452_r2_kitti_signals_dev_prelim` | 完成。T0-e 通过（12772 行，最大差 0.0） |
| `outputs/20261215-154610_r2_kitti_analysis_dev_prelim` | 完成，6 min |

预跑 dev 分析的数（描述，正式运行会重算）：
- dev 平均原始 AbsRel：UniDepthV2 RGB 0.0945、DA-V2 0.12941、UniDepthV2+K 0.12953、Depth Pro 无 f 0.1384、MoGe-2+fov 0.1596、
  Depth Pro+f 0.1634、MoGe-2 无 fov 0.2867。按 config 的规则（dev 平均 AbsRel 最低），D-cal 最好模型 = **DA-V2**，
  与 UniDepthV2+K 只差 0.0001（几乎并列）；D-uncal 最好 = UniDepthV2 RGB。
- H3a（dev，按计划在看 test 前判定）：MoGe-2 无 fov −0.319 一致；Depth Pro 无 f +0.011 翻转；DA-V2 −0.001 翻转（后两者都接近 0）。
- H4 前提：DA-V2 的 q80 失败 64 % 为结构型 → **适用**（计划 0.3 节预计"不适用"，按 UniDepthV2+K 推的）。H5：无变体仿射型 ≥ 50 % → 不适用。
- H2b：ρ < 0.5 的对有 4 个（被测都是 MoGe-2 无 fov）→ 可判定。dev 上 42 对 Spearman(ρ, AUROC) = −0.74（描述）。

用户决定（2026-12-15 15:59，"2A"）：D-cal 最好模型的规则照写不改（DA-V2 与 UniDepthV2+K 几乎并列），预注册中注明。

## 6. dev CPU 正式运行（2026-12-15，干净提交 ca2347f）

| 运行 | 结果 |
|---|---|
| `outputs/20261215-155950_r2_kitti_eval_dev` | 完成（dirty False）；T0-a 通过（12772 / 12772），T0-d 与预跑相同 |
| `outputs/20261215-160240_r2_kitti_signals_dev` | 完成（dirty False）；T0-e 通过（12772 行，最大差 0.0）；DA-V2 F1 用 `--dev-f1` 传入 `20261215-144219` |
| `outputs/20261215-160359_r2_kitti_analysis_dev` | 完成（dirty False）；`constants.json` SHA256 `22391ff0…4114` → 复制为 `configs/experiments/r2_kitti_v1_constants.json` |

正式 dev 分析的常数与预跑逐项相同（运行路径与 CSV 哈希除外），各描述表逐字节相同。第 5 节列出的 dev 数即正式值。

正式运行后的改动（提交前）：`run_r2_kitti_analysis.py` 的 H7（描述）改为按帧号排序每个 drive 的帧（Eigen test 的帧列表
不按时间排列；dev 分析不涉及 H7），新增单元测试；config 填入 DA-V2 dev F1 路径。

预注册审阅（2026-12-15 16:18，用户确认、规则不改）后的格式修正：常数文件、分析脚本、测试与本日志统一为 LF（`.gitattributes`
`eol=lf`），常数文件的声明哈希改为 LF 版本 `b0c40beb…1bb6`（内容与运行目录中的 `constants.json` 逐项相同）；
预注册补注 config 的 CRLF / LF 哈希对应（`e69f1df6…` ↔ `07257865…`）。
