"""``legacy_v1``: code kept only for bit-for-bit compatibility with the IET reproduction.

Everything in this package reproduces a specific numerical choice of the legacy code or of
the Phase 0 reference (reproducibility_verified/controlled_reproduction.py) that a clean
implementation would make differently. Use it for Phase 0 and for labelled "legacy"
baselines only; new methods must not depend on it.

Modules:
- ``candidate_depth``: candidate depth as ``s / raw`` (division, not ``s * (1/raw)``).
- ``lidar_projection``: sparse LiDAR ground truth (np.round without -1, rectified cam0 Z).
"""
