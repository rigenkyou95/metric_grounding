# Blueprint A — T4: HOLD state machine port and reproduction (M1)

Status: **verified; official clean record** `outputs/20261208-182022_clean_t4_hold_reproduction/`
(commit 89e42f0, Section 6). Plan: `docs/blueprint_a_plan.md` Section 8, T4; decision D-A3.

## 1. What was ported

`src/metric_grounding/legacy_v1/hold_state_machine.py` — bit-compatible port of the
post-review legacy video pipeline `scripts/infer/test_full_system_video_scale_stable.py`
(SHA256 `1fa46fe5…c8aa`, the version that produced the revised paper's video results):

| Part | Legacy lines |
|---|---|
| `clip01`, `blend` | L94–103 |
| `normalize_mask`, `center_region_mask` | L709–716, L726–737 |
| lane / temporal / mask(with hood prior) scores, `fuse_confidence` (0.18/0.42/0.20/0.20) | L2355–2413 |
| `ScaleState`, `update_scale_state` (INIT / TRACKING / HOLD; INIT_WAIT, INIT_LOCK, FAST, SLOW, FORCE_SLOW, JUMP_REJECT, FREEZE, HOLD) | L402–408, L2421–2604 |
| per-frame order (temporal score uses `s_final` before the update) | L3086–3092 |
| parameter defaults | L3455–3466 |

Differences that change no output: the visualisation-only `history` deque is dropped (the
step's jump ratio is returned instead); parameters are an explicit `HoldParams`.
Parameters: `configs/methods/hold_legacy_v1.yaml` (legacy CLI defaults; the check script
asserts they equal the record's `protocol.args`). Nothing was tuned.

Tests: `tests/test_hold_state_machine.py` (16 tests: every transition branch, inclusive /
strict thresholds, INIT counter reset, HOLD recovery without FAST, scores, confidence order,
causal prefix invariance). Full suite: 246 passed, 5 skipped.

## 2. Reference and acceptance (fixed before the run)

Reference (read-only): legacy controlled cross-scene reproduction
`outputs/fusion/revision_2026/cross_scene_reproducibility_verified/` (seven 1920×1080 videos,
nominal calibration H = 1.22 m, pitch 1.996°, min 5 ratios, eps 1e-6). Its
`full_manifest.json` (SHA256 `96e039de…b53e`) records the video script hash `1fa46fe5…c8aa`.
Per frame it stores the exact JSON-double candidate, confidence, mode, action and `s_final`
(`cache_index.jsonl`), the 6-decimal `scale_debug.csv`, and npz caches (anchors, masks, hood
prior).

Criteria (`configs/experiments/t4_hold_reproduction.yaml`, written before the first run;
tolerance 0, i.e. bitwise):

| Check | What |
|---|---|
| S | open loop: recorded candidate + confidence → ported machine; mode, action, `s_final` identical |
| C | confidence recomputed (lane pixel count, mask score from cached road mask + hood soft prior, recorded `hood_conf`, temporal score from the ported state) |
| K | candidate recomputed from cached anchor Z and anchor relative depth (this repo's `iqr_keep_mask`) |
| L | closed loop: recomputed candidate and confidence → ported machine; no recorded candidate, confidence or state used |
| M | record metrics (port of the legacy `analyse_and_replay.py` `summarize`) vs `cross_scene_summary.csv` |
| D | closed-loop values formatted `%.6f` vs `scale_debug.csv` (mode, action, candidate, `s_final`, confidence, three scores, road pixels, anchor count) |

Correction made after the run, criterion unchanged: the criterion text for S first said
"all 9001 frames"; that was a counting error of mine (9002 CSV lines include 7 headers).
The record has 8995 frames; the text now says "all frames of the record".

## 3. Result (verified, preliminary run)

Run: `outputs/20261208-181059_t4_hold_reproduction/` (dirty tree, code not yet committed),
`scripts/compare_legacy_video.py`, env `mg-repro`, 250 s.

| Scene | Frames | S | C | K | L | D | M |
|---|---|---|---|---|---|---|---|
| straight_arterial_road | 1647 | 0 | 0 | 0 | 0 | 0 | pass |
| bridge_uphill | 1620 | 0 | 0 | 0 | 0 | 0 | pass |
| downhill | 1647 | 0 | 0 | 0 | 0 | 0 | pass |
| heavy_traffic_merging | 1647 | 0 | 0 | 0 | 0 | 0 | pass |
| curved_road | 1620 | 0 | 0 | 0 | 0 | 0 | pass |
| urban_road | 407 | 0 | 0 | 0 | 0 | 0 | pass |
| rainy_night_road | 407 | 0 | 0 | 0 | 0 | 0 | pass |

(numbers = failing frames; max abs difference 0 everywhere.) All 8995 frames reproduce
bitwise in all six checks, including the closed loop, and all 19 record metrics of all seven
scenes are identical. The scenes cover every action of the machine (INIT_LOCK, FAST, SLOW,
FORCE_SLOW, JUMP_REJECT, FREEZE, HOLD; downhill: 123-frame stale segment; curved_road:
68 % HOLD; urban/rainy: never initialised).

Scope of the verification: the state machine, the confidence fusion, the mask score and the
candidate from cached anchors. Not re-run here: segmentation, DA V2, hood estimation and
support sampling of the video pipeline (the legacy record itself replayed those on sampled
frames); they are not part of M1 in this project, where M1 consumes the M0 KITTI candidate.

D-A3 gate: **met** (clean re-run, Section 6).

## 4. Open question for M1 on KITTI (T6 / T10; not decided here)

The legacy confidence needs `hood_conf` and a hood soft prior, which the KITTI candidate
pipeline (M0, Phase 0) does not have (KITTI frames show no hood; the legacy KITTI script has no
hood stage). The video pipeline's candidate also differs from M0 (min 5 vs 8 ratios, eps 1e-6
vs 1e-8, lane-weighted and hood-penalised support). Running M1 on `kitti_seq_v1` therefore
needs a decision on these inputs. Options:
(a) **recommended:** M0 candidate (frozen KITTI protocol) + legacy confidence with
`hood_conf` and the hood prior replaced by fixed "no hood" values (hood prior 0, a fixed
`hood_conf` to be stated), labelled as a KITTI adaptation of M1;
(b) port the full video front end (hood estimation, lane-weighted support) and run it on KITTI.
The legacy repo has a note `notes/kitti_0005_full_state_smoke30_20261024.md`, which suggests
a legacy KITTI run of the state machine existed; it was not audited here. Either way M1 on KITTI
needs whole-drive M0 candidates, which come from T6.

## 5. Files

- `src/metric_grounding/legacy_v1/hold_state_machine.py`
- `tests/test_hold_state_machine.py`
- `configs/methods/hold_legacy_v1.yaml`
- `configs/experiments/t4_hold_reproduction.yaml`
- `scripts/compare_legacy_video.py`
- this document

## 6. Official record

Clean re-run at commit `89e42f0` (manifest `git.dirty = false`):
`outputs/20261208-182022_clean_t4_hold_reproduction/` — ALL PASS, 8995 frames, every check 0
differences, all record metrics identical. Its `metrics.csv` and all seven `per_frame/*.csv`
are byte-identical to the preliminary run `outputs/20261208-181059_t4_hold_reproduction/`.
