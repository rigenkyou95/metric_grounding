# T7 results: SEA-RAFT integration and flow stage

Status: **official record = clean runs at commit 20f9fab** (Section 5; record file
`outputs/t7_clean_20f9fab.log`). T7 acceptance passed. Section 3 describes the preliminary
dirty-tree runs (base c3378bc) made before the commit.
Labels: [verified] = checked in a run listed here; [estimate] = computed from measured numbers,
not yet observed; [plan] = not run.

Plan: `docs/blueprint_a_plan.md` Section 8, T7 ("vendored code + weights hash in
`docs/weights.md`, training-data note, wrapper tests, `run_flow.py` run with determinism check,
runtime and memory"). Decisions: D-A2 (weights), D-A7 and D-A13 (storage, accepted 2026-12-08).

## 1. What was added

- `third_party/SEA-RAFT`: 12 upstream files at commit `9137517b` (model code, the KITTI
  evaluation config of the M model, two training configs, license), exact upstream blobs
  (`README_PIN.md`; a test compares every file with the upstream clone).
- Weights (`scripts/download_sea_raft_weights.sh`, `docs/weights.md`): primary
  `Tartan-C-T432x960-M` (no KITTI in training), secondary `Tartan-C-T-TSKH-kitti432x960-M`
  (KITTI-2015 fine-tuned, for the one secondary row of D-A2). Training data with source lines:
  `docs/fm_training_data.md`, section "SEA-RAFT".
- `src/metric_grounding/flow/sea_raft.py`: wrapper. Upstream inference path of `custom.py`
  with `scale` 0 (native resolution) and `iters` 4 (`kitti-M.json`); returns the final flow
  and the raw uncertainty head. Two deviations from upstream construction, both without effect
  on the output: the ResNet encoders are built without the torchvision ImageNet download, and
  the checkpoint load is checked (every parameter comes from the file; the 16 missing names are
  storage aliases of loaded BatchNorms, see `docs/weights.md`).
- `src/metric_grounding/flow/correspondences.py`: the stride-4 grid of frame t, bilinear
  sampling, the cycle residual, fixed-date npz bytes.
- `configs/methods/flow_sea_raft_v1.yaml` (frozen): model, gaps {1, 2, 3, 5}, grid, stored
  fields, dense part for development drives (D-A13).
- `scripts/run_flow.py` (method stage, GT guard; reads only image_02 PNGs and timestamps) and
  `scripts/compare_flow_runs.py` (determinism check, byte level; array differences recorded if
  bytes differ).
- `tests/test_flow.py`: 20 tests (vendored blobs; grid; bilinear sampling exact on affine
  fields, edges, NaN outside; cycle residual zero for consistent translation and affine motion,
  detects a 1 px inconsistency; npz bytes independent of wall time; upstream uncertainty
  formula; weights hash and alias count; refusal of a wrong hash; determinism; independence of
  the random initialisation; a known 6 px / 2 px image shift recovered to 0.1 px; input checks;
  refusal of a foreign module that would shadow the vendored code). The GPU tests run in
  `mg-fm` (they need `safetensors` / `huggingface_hub`) and skip in `mg-repro`. Results:
  `mg-fm` 20 / 20 passed; full suite in `mg-repro` 285 passed, 11 skipped (6 of them the GPU
  flow tests).

Environment: the flow stage runs in **`mg-fm`** (torch 2.5.1+cu124), which already has the two
packages upstream imports; `mg-repro` lacks them and was not changed. Neither environment was
modified.

## 2. What is stored per pair

A pair is (s, t) = (t − gap, t). SEA-RAFT runs twice per pair, `flow_ts = SEA-RAFT(I_t, I_s)`
and `flow_st = SEA-RAFT(I_s, I_t)`, one image pair per forward pass (batch 1, see Section 3).

| File | Drives | Content |
|---|---|---|
| `<drive>/sparse_g<gap>/<frame_t>.npz` | all | grid rows / cols (int32); `flow` = `flow_ts` at the grid (float32, exact copy); `cycle` = `flow_ts(p) + flow_st(p + flow_ts(p))` (float16, bilinear, NaN if the match leaves frame s); `info` = raw uncertainty head of `flow_ts` (float16, 4 channels) |
| `<drive>/dense_g1/<frame_t>.npz` | dev only | `flow_ts`, `flow_st` at full resolution (float32) |
| `<drive>/pairs.csv` | all | frame ids, gap, time difference, image size, grid count, descriptive flow and cycle statistics, timings, file SHA256 |

The grid covers the whole image (94 × 310 = 29,140 points for 375 × 1242 frames). No mask and no
threshold is applied when storing, so the road selection and the gates of T8 can be tuned on
development drives and applied unchanged to the stored test data.

## 3. Preliminary runs [verified]

| Run | Content | Result |
|---|---|---|
| probe (outside the repo, 0005 frames 0–11) | wrapper load, timing, determinism | re-run bitwise identical; **batch 1 vs batch 2 differs by up to 0.20 px** → `batch_size: 1` fixed in the config (dev log) |
| `outputs/20261208-220038_flow_smoke_dev` | dev drive 2011_09_28_drive_0001, 106 frames, 413 pairs (105 dense) | completed; GT guard: no blocked access, eval not imported; 994,718,423 B written |
| `outputs/20261208-220246_flow_determinism_dev` | same drive, frames t < 15 (49 pairs, 14 dense), new process | completed |
| `outputs/20261208-220300_compare_flow_determinism_dev` | 220246 vs 220038 | **passed: 49 / 49 sparse and 14 / 14 dense files byte-identical** |

Cost (smoke run, RTX 4070, `mg-fm`): median **90 ms per flow field**, **209 ms per pair**
(two flows, sparse extraction, hashing, writing; dense pairs included); peak GPU memory
allocated **0.58 GB** (reserved 0.81 GB). Sizes: **566 KB per sparse pair** and **7.25 MB per
dense pair** (370 × 1224 frames; 375 × 1242 frames are about 3 % larger).

Descriptive cycle statistics of the smoke drive (no gate is chosen from them): median over pairs
of the per-pair median cycle residual 0.09 / 0.16 / 0.22 / 0.49 px for gaps 1 / 2 / 3 / 5;
fraction of grid points with residual < 1 px 0.93 / 0.86 / 0.80 / 0.58.

## 4. Full runs: size and time [estimate]

- Test: 75,268 pairs (4 × 18,894 frames − 28 drives × (1 + 2 + 3 + 5)) → about **4.4 h** and
  **44 GB** (sparse only).
- Dev: 12,695 pairs, of which 3,186 dense → about **45 min**, **7.3 GB sparse + 23 GB dense**.
- Total about **74 GB**; 424 GB free on E: before the runs.

## 5. Official runs on the clean commit 20f9fab [verified]

Run in `mg-fm`, one after another (every manifest: git `20f9fab`, `dirty: false`):

```
python scripts/run_flow.py --split dev  --name clean_flow_dev
python scripts/run_flow.py --split test --name clean_flow_test
python scripts/run_flow.py --split test --max-frames 12 --name clean_flow_determinism_test
python scripts/compare_flow_runs.py --run outputs/<..._clean_flow_determinism_test> --reference outputs/<..._clean_flow_test> --name clean_compare_flow_determinism_test
```

Acceptance (fixed before the runs): both full runs completed with every drive's frame list equal
to the frozen TSV, the GT guard records no blocked access and no evaluation import, and the
determinism re-run (1,036 pairs, all 28 test drives) is byte-identical to the official test run.
| Run | Pairs | Dense | Written | Wall | Notes |
|---|---|---|---|---|---|
| `outputs/20261208-221505_clean_flow_dev` | 12,695 (7 drives, 3,193 frames) | 3,186 | 30,855,392,952 B | 2,512 s | pair list SHA256 `d3eea75b…`; GT guard: no blocked access, eval not imported; listed in `docs/blueprint_a_dev_log.md` |
| `outputs/20261208-225659_clean_flow_test` | 75,268 (28 drives, 18,894 frames) | 0 | 43,709,406,002 B | 14,420 s | pair list SHA256 `5df7efe3…`; GT guard: no blocked access, eval not imported |
| `outputs/20261209-025720_clean_flow_determinism_test` | 1,036 (all 28 test drives, t < 12) | 0 | 603,809,656 B | 201 s | new process |
| `outputs/20261209-030042_clean_compare_flow_determinism_test` | 1,036 | — | — | — | **passed: 1,036 / 1,036 pairs byte-identical** to the official test run |

Acceptance (fixed before the runs) [verified]: all runs completed; every drive's frame list
equals the frozen TSV (checked before the GPU stage); the GT guard records no blocked access
and no evaluation import; the determinism re-run is byte-identical.

Cost [verified]: 197 / 192 ms per pair (dev / test, last drive), median 84–86 ms per flow
field; peak GPU memory allocated 0.60 GB (reserved 0.83 GB). Measured size 74.6 GB in total
(estimate in Section 4: 74 GB); about 324 GB free on E: afterwards.

The secondary (KITTI-fine-tuned) checkpoint is run in T8 for the gap chosen there
(`run_flow.py --secondary --gaps <g> --no-dense`), so that its row uses the same pairs as the
main method.

## 6. Cost of the storage options (basis of D-A13) [estimate from the smoke run]

Measured on the smoke run: two flow fields 182 ms per pair, sparse extraction / hashing / writing
27 ms per pair; writing one dense pair (2 × float32 flow, 7.3 MB) 13 ms.

| Option | GPU + I/O time (test + dev, gaps {1, 2, 3, 5}) | Disk |
|---|---|---|
| sparse only (D-A7) | about 4.9 h (87,963 pairs) | about 51 GB |
| **sparse + dense gap 1 on dev (D-A13, chosen)** | about 4.9 h (+1 min) | about 74 GB |
| sparse + dense gap 1 on all drives | about 5.0 h (+5 min) | about 212 GB |
| dense, all gaps, all drives | about 5.2 h | about 640 GB (does not fit) |

Computation time hardly differs, because the flow fields are computed in every option. Recomputing
all flow later costs about 5 h, and dense gap-1 flow of the whole test set about 1.1 h, so dense
storage saves little time compared with recomputation from the frozen, bitwise-deterministic
config.
