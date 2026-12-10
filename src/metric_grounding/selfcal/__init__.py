"""Blueprint A self-calibration filter M5 and its naive temporal baseline M3 (work item T9).

State (decision D-A10): ``x = (l, phi, psi)`` with ``l = log gamma`` (DA V2 scale; depth
``gamma * D_rel``), pitch ``phi`` and roll ``psi`` in radians; H is a fixed prior.
Design and constants: ``configs/experiments/t9_selfcal_dev.yaml``; frozen method config
``configs/methods/selfcal_v1.yaml``.

No ground truth is used in this package; oracle inputs (O2) are injected only by the
evaluation-side oracle sanity entry point and are labelled ``oracle_*``.
"""
