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

Open question: whether the cached KITTI relative-depth npy were produced with the vits checkpoint
above (to be answered in Phase 0, step 7).
