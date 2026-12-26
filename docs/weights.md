# Weights

All weights are read in place from the legacy repository (paths in `configs/paths.yaml`).
SHA256 verified 2026-11-24.

| Role | File (legacy repo) | SHA256 | Notes |
|---|---|---|---|
| DA V2 relative | `models/ckpts/depth_anything_v2/depth_anything_v2_vits.pth` | `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378` | Small (vits), 99,218,434 B; matches the official Hugging Face file. Legacy code calls it "Tiny". |
| TwinLiteNet++ road | `models/ckpts/twinlitenetpp_geodepth/twinlitenetpp_da_best.pth` | `2f4474557a48c20a149875dc1fefe15ee1355da97c91ed4357b3bf143ce4eb71` | Matches the 2026-10-25 reproduction manifest. |
| TwinLiteNet++ lane | `models/ckpts/twinlitenetpp_geodepth/twinlitenetpp_lanegeo_best.pth` | `333e2e7939ea1aae5f6b0f42f12a20a6eccbcbc37ea87caee557319960aa0429` | Matches the 2026-10-25 reproduction manifest. |
| DA V2 Metric (baseline, cached only) | `models/ckpts/depth_anything_v2_metric/depth_anything_v2_metric_vkitti_vits.pth` | `9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb` | Not compared with an official hash. Generation script for the cached predictions is missing. |

Do not use `checkpoints/twinlitenetpp_geodepth/*` in the legacy repo: same names, different hashes
(`twinlitenetpp_da_best.pth` = `0f74ed9b…545a`, `twinlitenetpp_lanegeo_best.pth` = `25012aed…6edd`).

Answered (Phase 0 step 7, 2026-12-04): the cached KITTI relative-depth npy were produced with the
vits checkpoint above (all 601 frames re-inferred bitwise identical).

Answered (E1-3, 2026-12-04): the cached DA-V2 Metric predictions were produced with the
**Metric-VKITTI Small (vits)** checkpoint (SHA256 `9203e538…f0cb`, equal to the official Hugging
Face file): re-inference with torch 2.2.2 (`mg-repro`) is bitwise identical for all 601 frames;
the Base and Large checkpoints are far off (max abs 18 m and 45 m on frame 0005/0000000000).

## E1 foundation models (`weights/`, git-ignored; `scripts/download_e1_weights.sh`)

Downloaded 2026-12-04 from pinned Hugging Face revisions; every SHA256 equals the Hub LFS
SHA256 of that revision. Hashes are also in `configs/protocols/eigen_kitti_e1.yaml`.

| Model | File | HF repo @ revision | SHA256 |
|---|---|---|---|
| UniDepthV2 ViT-L/14 | `unidepth_v2_vitl14/model.safetensors` (+ `config.json` `09eb0ea8…0816`) | `lpiccinelli/unidepth-v2-vitl14` @ `52b349b5` | `ba73d3de735302ccc64a50f1e557122050c4b1893e6060b28dba05d6af3e67c6` (same as the legacy baseline) |
| MoGe-2 ViT-L | `moge2_vitl/model.pt` | `Ruicheng/moge-2-vitl` @ `39c4d5e9` | `3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5` |
| Depth Pro | `depth_pro/depth_pro.pt` | `apple/DepthPro` @ `ccd1350a` | `3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce` |
| DA-V2 Metric VKITTI Small | `dav2_metric_vkitti/depth_anything_v2_metric_vkitti_vits.pth` | `depth-anything/Depth-Anything-V2-Metric-VKITTI-Small` @ `c725b858` | `9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb` |
| DA-V2 Metric VKITTI Base (variant check only) | `…_vitb.pth` | `…-VKITTI-Base` @ `e96fd0c8` | `4dad67a7cc10b462bca48e6b8569c762b8eb3c1adada170a3851a6d3ba37bb3e` |
| DA-V2 Metric VKITTI Large (variant check only) | `…_vitl.pth` | `…-VKITTI-Large` @ `070e97e4` | `239b1054a369e66da2576e9a118d6d7c12d90dc8ebe609579a9a09cd8e05fe38` |

## Optical flow: SEA-RAFT (T7, decision D-A2; `weights/`, git-ignored; `scripts/download_sea_raft_weights.sh`)

Downloaded 2026-12-08 from pinned Hugging Face revisions; both SHA256 equal the Hub LFS SHA256
of that revision. `MemorySlices` is the Hugging Face account of the first author (Yihan Wang),
linked from the upstream README. Code: `third_party/SEA-RAFT` at upstream commit `9137517b`
(`README_PIN.md`). Training data: `docs/fm_training_data.md`, section "SEA-RAFT".

| Role | File | HF repo @ revision | Bytes | SHA256 |
|---|---|---|---|---|
| primary (all T7/T8 runs) | `sea_raft/Tartan-C-T432x960-M/model.safetensors` | `MemorySlices/Tartan-C-T432x960-M` @ `0ab5da9ac5e6b9c174f420b876ae3d85449c07dd` | 78,778,760 | `41f9a087377a4d3578e57e461cc07642a41dfe5fde992215d4d26288ddba27c7` |
| secondary row only (KITTI-fine-tuned) | `sea_raft/Tartan-C-T-TSKH-kitti432x960-M/model.safetensors` | `MemorySlices/Tartan-C-T-TSKH-kitti432x960-M` @ `695dd3938858641b87d85b87d2e478004b4bdbbc` | 78,778,760 | `9a2d2a9b9e788736c0f177a17edb8cfaa3a18542242dcaeaab3f41f957e4de5a` |

Loading note: the safetensors file stores each shared tensor once. Upstream `BasicBlock`
registers its downsample BatchNorm twice (`bn3` and `downsample.1`), so the 16
`*.downsample.1.*` names are absent from the file; the wrapper accepts a missing key only if it
is the same storage as a loaded key (`flow/sea_raft.py::load_state_dict_checked`), and a test
checks that a different random initialisation gives a bitwise identical output.

## Feed-forward multi-view 3D: MapAnything Apache (Zp, D-A30; `weights/`, git-ignored; `docs/envs/build_mg-ff3d.sh`)

Downloaded 2026-12-19 from the pinned Hugging Face revision; the SHA256 equals the Hub LFS SHA256 of that revision.
Code: pip `mapanything` @ `b9e220cd` (v1.1.4) in env `mg-ff3d`; the DINOv2 encoder code comes from torch hub
(`facebookresearch/dinov2`, cloned into `weights/torch_hub/facebookresearch_dinov2_main` at `7764ea0f`, no DINOv2
weights; checked at model load). Training data: 2509.13414v3 Table 1, the six datasets above "Additionally used for
our CC BY-NC model" (no KITTI, DDAD or nuScenes); details and residual version caveat in `docs/z/zp_plan.md` 1.3.

| Model | File | HF repo @ revision | Bytes | SHA256 |
|---|---|---|---|---|
| MapAnything V1.1 (Apache 2.0) | `mapanything_apache/model.safetensors` (+ `config.json`) | `facebook/map-anything-apache` @ `00f9c245` | 4,914,062,480 | `fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201` |

## Feed-forward multi-view 3D: pi3 (motion1 row D2, D-A39 draft; `weights/`, git-ignored)

Downloaded 2026-12-26 from the pinned Hugging Face revision (approved by the user); the SHA256 of the weights equals the
Hub LFS SHA256 of that revision. Code: the copy inside pip `mapanything` @ `b9e220cd` (`mapanything/models/external/pi3`)
in env `mg-ff3d`, so no package is added. Training data: 2507.13347 Section 3.4, no DDAD, KITTI (evaluation only) or
nuScenes (`docs/z/z_lit_notes.md` Section 6). License: the project page restricts the weights to non-commercial research
use, the Hub tag says BSD-2-Clause; the stricter one is followed.

| Model | File | HF repo @ revision | Bytes | SHA256 |
|---|---|---|---|---|
| pi3 | `pi3/model.safetensors` | `yyfz233/Pi3` @ `ae722e70` | 3,834,909,248 | `33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d` |
| pi3 | `pi3/config.json` | same | 54 | `afc2626e3e7b25d27d08701ab9ff8a91a98fcd68441a86287803f3a73566c865` |
