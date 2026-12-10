# Pre-registration: M5 main evaluation on the test drives (E-A4 to E-A7)

Status: **draft, not in force.** Under D-A16a (2026-12-10) M5 v1 is not frozen and not run on
test drives now; this skeleton is kept for a later joint pre-registration in which M5 v1 is an
ablation row. Nothing has been run on a test drive with M5 or M3. CLAUDE.md Section 6.1 requires this document, with the SHA256 of the frozen method
configuration, to be committed after the user's approval and before any test-drive run of M5.

Plan: `docs/blueprint_a_plan.md` v2, Sections 4 and 5 (E-A4 to E-A7), decisions D-A1 to D-A14
(`docs/decisions.md`). Development record: `docs/blueprint_a_t9_results.md` and
`docs/blueprint_a_dev_log.md`.

## 1. Frozen configurations

| File | Role | SHA256 |
|---|---|---|
| `configs/methods/selfcal_v1.yaml` | M5 constants (development selection, T9) | TBD |
| `configs/methods/m3_v1.yaml` | M3 smoothing constant (development selection, T9) | TBD |
| `configs/methods/flow_plane_v1.yaml` | M4 gates and gap (D-A14) | `110750f2a1e3e44b2bf8face5322c90d2d29d19c982e02cb70a1aa3c45f0003a` |
| `configs/methods/hold_legacy_v1.yaml` | M1 state machine (T4), KITTI adaptation D-A12 | TBD (as committed) |
| `configs/protocols/kitti_seq_v1.yaml` | protocol, splits, frame lists | TBD (as committed) |
| `configs/experiments/t9_selfcal_dev.yaml` v1 | measurement stage and M5 / M3 definitions | TBD |

A later change of `selfcal_v1.yaml` creates `selfcal_v2.yaml`; every version run on the test
drives is reported.

## 2. What is run on the test drives, once

TBD after the user's decision on HA4c (Section 4).

## 3. Hypotheses carried over from plan Section 5 (thresholds fixed before any result)

TBD (operational form of HA4a, HA4b, HA5, HA6).

## 4. Proposed additional criterion (decision pending)

TBD.
