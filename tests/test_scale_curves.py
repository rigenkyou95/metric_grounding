"""Scale curves (scripts/make_scale_curves.py) equal eval.metrics.compute_metrics."""

import importlib.util
from pathlib import Path

import numpy as np

from metric_grounding.eval.metrics import compute_metrics

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("make_scale_curves",
                                                  REPO / "scripts" / "make_scale_curves.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scale_curves_match_compute_metrics():
    mod = _load()
    rng = np.random.default_rng(0)
    gt = rng.uniform(1.5, 79.0, 3000)
    d = gt / 40.0 * np.exp(rng.normal(0, 0.2, gt.size))
    scales = 40.0 * np.exp(np.linspace(-0.7, 0.7, 141))   # crosses both clip bounds
    cur = mod.scale_curves(gt, d, scales)
    for j in (0, 17, 70, 140):
        m = compute_metrics(gt, scales[j] * d)
        assert abs(cur[0, j] - m["AbsRel"]) < 1e-12
        assert abs(cur[1, j] - m["RMSE"]) < 1e-9
        assert cur[2, j] == m["delta1"]


def test_scale_curves_chunking_independent():
    mod = _load()
    rng = np.random.default_rng(1)
    gt = rng.uniform(2, 70, 500)
    d = rng.uniform(0.02, 2.0, 500)
    scales = np.exp(np.linspace(1, 5, 200))
    a = mod.scale_curves(gt, d, scales)
    b = np.concatenate([mod.scale_curves(gt, d, scales[i:i + 7]) for i in range(0, 200, 7)],
                       axis=1)
    assert np.array_equal(a, b)


def test_curve_lookup_interpolates_and_clamps(tmp_path):
    import csv
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("run_selfcal_eval",
                                                  REPO / "scripts" / "run_selfcal_eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    u = np.linspace(-0.7, 0.7, 1401)
    curves = np.zeros((2, 2, 3, u.size), dtype=np.float32)
    curves[:, 0, 0, :] = (0.1 + u ** 2).astype(np.float32)          # all / AbsRel
    np.savez(tmp_path / "drv.npz", frames=np.array(["0000000000", "0000000001"]),
             center=np.array([40.0, 50.0]), u=u, curves=curves,
             sets=np.array(["all", "road"]), metrics=np.array(["AbsRel", "RMSE", "delta1"]))
    with open(tmp_path / "per_frame.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drive", "frame", "status", "oracle_all_median"])
        w.writerow(["drv", "0000000000", "ok", "40.0"])
    c = ev.Curves(tmp_path, ["drv"])
    v, cl = c.value("drv", np.array([0, 1]), np.log([40.0 * np.exp(0.2), 50.0 * np.exp(0.9)]))
    assert abs(v[0] - (0.1 + 0.04)) < 1e-6 and not cl[0]
    assert abs(v[1] - (0.1 + 0.49)) < 1e-6 and cl[1]
    assert abs(c.l_oracle("drv", "0000000000") - np.log(40.0)) < 1e-12
