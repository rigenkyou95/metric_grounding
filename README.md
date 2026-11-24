# metric_grounding

Research code for *Geometry-Grounded Metric Scale for Monocular Driving Video*
(Li Yanqiao, Tokushima University, B1 Lab). Working rules and protocols: `CLAUDE.md`.

Current stage: E1 / Phase 0 — rebuild and reproduce the IET ITS Table 3 geometry-candidate
results on KITTI 0005/0009 (`configs/protocols/iet_kitti_v1.yaml`).

## Tests

From the repository root, without installing the package:

    python -m unittest discover -s tests -t .

(`pytest` also collects these tests if it is installed.)

## Layout

- `configs/` — `paths.yaml` (machine paths), `protocols/` (frozen protocols)
- `src/metric_grounding/` — `data`, `models`, `geometry`, `eval`, `utils`
- `scripts/` — entry points
- `tests/` — unit tests
- `docs/` — IET manuscript, `legacy_audit.md`, `weights.md`
- `outputs/`, `data/`, `weights/` — git-ignored
