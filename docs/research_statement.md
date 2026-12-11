# Research Statement — PhD long-term direction

Author: Li Yanqiao (Tokushima University, B1 Lab)
Created: 2026-12-11. This document anchors the whole PhD. Every stage-level decision
(new blueprint, pivot, paper target) should be checked against it and the check recorded
in `docs/decisions.md`.

## 1. Core question (original motivation, ~mid-2025)

> **When does a monocular-camera AI system have enough confidence to support real use
> in the physical world?**

Long-term direction: *Rules and standards for marginal confidence of monocular-camera AI
assistance in the physical world.*

Three sub-questions:

1. **Reliability** — under which conditions are the system's perceptual outputs trustworthy?
2. **Operational boundaries** — in which environments, scenes or conditions does it lose reliability?
3. **Standards** — can we build quantifiable, verifiable rules that decide whether the system
   is fit to provide reliable assistance in the physical world?

Geometric anchors, scale recovery, temporal stabilisation and confidence analysis are
*technical routes* to this question, not the question itself. Improving depth accuracy is
not the goal in its own right.

## 2. Course check (2026-12-11)

| Work | Relation to the core question |
|---|---|
| IET ITS paper (highway_perception_v2) | Partly aligned: reports operating limits and support-limited cases; confidence is heuristic and uncalibrated |
| Blueprint A (T0–T9) | **Drifted**: became an accuracy-improvement method. Its only reliability component (C3, uncertainty calibration) failed on dev |
| E1 / D-A16b | Back on track by accident: findings are boundary knowledge (FM bias under full-FoV calibrated input; road scale useful only when bias exceeds ~3% [inferred]; temporal smoothing harmful; near-field scale ≠ global scale) |
| E3 failure atlas (planned) | Directly maps operational boundaries, provided it is not framed purely as "find an error, then fix it" |

Root cause of the drift: the objective slid from *"can we trust this output?"* to *"how much
can we reduce the error?"*.

## 3. Working reframing: geometry as a verifier, not a corrector

Evidence motivating it (D-A16b, dev set): road-plane scale cannot improve an already
well-calibrated metric FM (≈3% noise floor, inferred), but it does expose and correct gross
failures (+24.5% UniDepthV2+K, +30.7% Depth Pro). A weak corrector can still be a strong
failure detector.

Working question (hypothesis, not a result):

> Without ground truth at test time, can independent geometric and consistency signals tell
> us whether a monocular metric-depth estimate for a given frame or region can be trusted —
> with statistically valid guarantees?

Mapping to the three sub-questions:

- **Reliability** → which test-time observable signals predict metric error
  (road-plane vs. prediction consistency, multi-view tiling agreement, temporal consistency,
  intrinsics consistency, cross-model agreement)?
- **Operational boundaries** → the E3 atlas: datasets × models × input views × depth bins ×
  regions × semantics × conditions.
- **Standards** → monitoring rules with explicit risk control (e.g. risk–coverage curves,
  conformal guarantees: "at error rate ≤ ε, these frames may be accepted").

## 4. Consequences for the current plan

1. E3 candidate criterion 5 changes from "a feasible correction signal exists" to
   "a test-time observable signal **predicts** this failure"; correction becomes optional.
2. E3 adds a predictability layer: AUROC, risk–coverage, conformal coverage per signal and
   failure mode.
3. Literature scan adds **G4**: uncertainty estimation, failure prediction, runtime monitoring
   and conformal prediction for monocular depth. Novelty of the reframing is **unverified**
   until G4 is done.

## 5. Realistic scope

- A PhD cannot issue an industry standard. Achievable: quantifiable decision rules with
  statistical guarantees, and an explicit mapping to existing automotive safety frameworks
  (e.g. SOTIF triggering conditions / operational design domain — exact standards and
  versions to be verified before citing).
- This is a research programme, not a single paper. Top-venue submissions still need one
  concrete, falsifiable problem; the intended source is the E3 atlas (decision mid-Feb 2027).

## 6. Status labels

Section 1 is the user's stated motivation. Sections 2–4 combine verified results (as recorded
in the referenced docs) with inferences marked [inferred]; the reframing in Section 3 is a
hypothesis awaiting E3 and G4 evidence.
