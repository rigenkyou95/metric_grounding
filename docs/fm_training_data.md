# Training data of the E1 foundation models: is KITTI included? (CLAUDE.md 6)

Checked 2026-12-04 against the papers' **LaTeX sources** (arXiv `src`, kept outside the repo in
`E:\research\external\papers\<id>`), not against summaries. "KITTI" means real KITTI images
(raw / depth / KITTI-360); Virtual KITTI 2 (VKITTI2) is a synthetic re-creation of some KITTI
scenes and is reported separately because it shares scene layout and camera geometry.

| Model (checkpoint used) | Real KITTI in training | VKITTI2 in training | Source (file in arXiv source) |
|---|---|---|---|
| UniDepthV2 ViT-L (`lpiccinelli/unidepth-v2-vitl14`) | **No** | No | 2502.20110 `sections/4_experiments.tex` L9: training data = 23 named datasets (A2D2, Argoverse2, …, Waymo, WildRGBD); none is KITTI. L15: comparisons use the zero-shot checkpoints, "not fine-tuned on KITTI or NYU". KITTI-fine-tuned variants (Table `3_finetune_kitti`) are separate checkpoints. |
| MoGe-2 ViT-L (`Ruicheng/moge-2-vitl`) | **No** | No | 2507.02546 `sec/X_supp.tex` §"Training Data", Table A.1 (24 datasets, ApolloSynthetic … ObjaverseV1): no KITTI or VKITTI entry (KITTI occurs only in evaluation tables). `sec/4_experiments.tex` L17, L35: KITTI is one of the evaluation benchmarks. |
| Depth Pro (`apple/DepthPro`) | **No** | **Yes** | 2410.02073 `tab_supp/datasets.tex`: KITTI usage "Testing" (L61), VirtualKITTI2 usage "Train" (L92); `tab_supp/conf.tex` L50/L65: VKITTI2 in both training stages. |
| DA-V2 Metric VKITTI Small (`depth-anything/Depth-Anything-V2-Metric-VKITTI-Small`) | **No** | **Yes** (teacher data and metric fine-tune) | 2406.09414 `table/data_source.tex`: labelled synthetic sets BlendedMVS, Hypersim, IRS, TartanAir, VKITTI2; unlabelled real sets BDD100K, Google Landmarks, ImageNet-21K, LSUN, Objects365, … (no KITTI). `section/appendix.tex` L151: released metric models fine-tuned "purely on synthetic datasets" (Hypersim, Virtual KITTI). |

Consequences for E1 reporting:
- All four checkpoints are **zero-shot with respect to real KITTI** (verified from the papers'
  own training lists; we cannot verify the authors' actual training runs beyond their text).
- Depth Pro and DA-V2 Metric saw **VKITTI2** (synthetic KITTI-like scenes, same camera
  model family). Reports must state this next to their KITTI numbers.
- DA-V2 relative (used by the geometry candidate) shares DA-V2's teacher data (VKITTI2,
  no real KITTI). TwinLiteNet++ segmentation is outside this check (not a depth model).

## SEA-RAFT (optical flow, T7; added 2026-12-08)

Checked against the paper's LaTeX source (arXiv 2405.14793, `main.tex`, kept outside the repo
in `E:\research\external\papers\2405.14793`) and the upstream training script
(`scripts/train.sh` at commit `9137517b`).

| Checkpoint | Real KITTI in training | Training stages (source) |
|---|---|---|
| `Tartan-C-T432x960-M` (primary, D-A2) | **No** | ImageNet-initialised ResNet encoders; TartanAir rigid-flow pre-training (synthetic) → FlyingChairs → FlyingThings3D ("C+T"). `main.tex` L255 (Training Details); `train.sh` stages 0–2. |
| `Tartan-C-T-TSKH-kitti432x960-M` (secondary row) | **Yes** | The above, then the mixture FlyingThings3D + Sintel + KITTI-2015 + HD1K ("C+T+S+K+H"), then fine-tuning on the KITTI-2015 flow training set (200 pairs). `main.tex` L255; `train.sh` stages 3–4. |

Consequences:
- The primary checkpoint is zero-shot with respect to real KITTI images (as far as the paper
  text and the training script state; the actual runs cannot be verified beyond them).
- KITTI-2015 flow images are taken from KITTI raw drives. Whether any of them comes from our
  test drives has not been checked; it matters only for the secondary row, which must state
  that the checkpoint was trained on KITTI.
- The paper's zero-shot KITTI-2015 (train) numbers are for "C+T" without TartanAir for the M
  model (Fl-epe 4.29, Fl-all 14.2 %, `main.tex` L318–343); the released primary checkpoint adds
  TartanAir pre-training. We have no KITTI flow ground truth locally and do not re-measure it.
