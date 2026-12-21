# α'-0 第一步数据核实（2026-12-21）

## 1. vKITTI2 textgt（已下载）

- 文件：`E:/research/datasets/vkitti2/download/vkitti_2.0.3_textgt.tar.gz`
  - 24,451,078 字节，与 HTTP HEAD 的 Content-Length 一致；
  - SHA256 `14595cf20e615fb6feca0cfb4f465aa0260abb9eba117bb0a0e9f968cc7b005a`；
  - 300 个文件。
- 解包到 `E:/research/datasets/vkitti2/textgt/`：
  - 5 个场景：Scene01/02/06/18/20；
  - 每个场景 10 个变体：clone、fog、rain、morning、overcast、sunset，以及 15/30-deg-left/right；
  - 每个变体有 6 个文本文件：bbox、colors、extrinsic、info、intrinsic、pose。
- 选定的 clone、fog、rain 三个变体，每个场景的帧数如下。三个变体帧数相同，每个变体两个相机：

| 场景 | 帧/变体 |
|---|---|
| Scene01 | 447 |
| Scene02 | 233 |
| Scene06 | 270 |
| Scene18 | 339 |
| Scene20 | 837 |
| 合计 | 2,126 |

  Camera_0、3 个变体合计 **6,378 帧**。
- 内参（Scene01/clone，第 0 帧）：fx = fy = 725.0087，cx = 620.5，cy = 187。
- `extrinsic.txt` 每行是逐帧、逐相机的 4 × 4 矩阵（16 个数）。

## 2. AV2 train 100 段抽样与清单（只读 `s5cmd ls`，只列 train）

- **步骤 1：** `s5cmd ls train/*/map/*`，共 2,100 行，700 段 × 3 个文件。城市从 `log_map_archive_*____<CITY>_city_*.json` 的文件名取出。
- **步骤 2：** 按城市比例分配名额，余数用最大余数法；城市内用种子 20261208 无放回抽取。

| 城市 | train 段数 | 抽取 | 字节 | 文件数 |
|---|---|---|---|---|
| ATX | 25 | 4 | 1,042,970,742 | 1,903 |
| DTW | 75 | 11 | 2,704,635,202 | 5,236 |
| MIA | 254 | 36 | 9,050,361,055 | 17,132 |
| PAO | 12 | 2 | 489,984,141 | 954 |
| PIT | 247 | 35 | 8,939,540,427 | 16,652 |
| WDC | 87 | 12 | 3,172,124,379 | 5,951 |
| 合计 | 700 | 100 | 25,399,615,946 | 47,828 |

- **步骤 3：** 对抽中的 100 段逐段做 `ls`，列出 `sensors/cameras/ring_front_center/*` 和 `sensors/lidar/*`，错误 0。
  - `ring_front_center`：32,076 个 .jpg，9,617,363,890 字节；每段 59.9–152.2 MB，均值 96.2 MB。
  - LiDAR：15,752 个 .feather，15,782,252,056 字节；每段 86.9–198.5 MB，均值 157.8 MB；每段 156–197 次扫描。
  - 合计 25,399,615,946 字节（23.66 GiB）。
- 清单在 `E:/research/datasets/av2_sensor_train_alpha0_lists/`：
  - `av2_train_alpha0_sample.csv`：700 段，含城市和是否抽中，SHA256 `8aa2483104e38efcbd43c31aab2dfdf915530f0511b0317b8cf81b0091e4b755`；
  - `av2_train_alpha0_files.csv`：47,828 个文件，每个文件有 key 和字节数，SHA256 `6dcf9c76a4a5b666f95d1149d21d028c94f821b5b91dbd49f3057cd05e9b4f4f`；
  - `s5cmd_ls_train_map.txt`、`sample_av2_alpha0.py`。
- 没有列出、也没有访问 val、test 或 nuScenes。

## 3. 第二步下载（精确字节；用户 2026-12-21 批准，D-A34）

| 数据 | 字节 |
|---|---|
| `vkitti_2.0.3_rgb.tar` | 7,532,472,320 |
| `vkitti_2.0.3_depth.tar` | 8,145,715,200 |
| AV2 train 100 段（上表） | 25,399,615,946 |
| **合计** | **41,077,803,466（38.26 GiB）** |
