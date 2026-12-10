"""M5 filter (selfcal/): Jacobians, IEKF, gate, causality, M3 baselines, P8 table (T9)."""

import math

import numpy as np
import pytest

from metric_grounding.geometry.depth_plane_fit import raw_plane_coefficients
from metric_grounding.geometry.plane import normal_from_pitch_roll
from metric_grounding.selfcal import baselines, iekf
from metric_grounding.selfcal.measurements import (DeltaTable, FlowMeasurement, RoadMeasurement,
                                                   RoadNoise, TemporalMeasurement, delta_points,
                                                   delta_table, road_h, state_from_road,
                                                   state_from_road_jacobian)
from metric_grounding.selfcal.runner import FlowInput, FrameInputs, M5Config, run_drive

H = 1.65


def num_jac(f, x, eps=1e-7):
    f0 = f(x)
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = eps
        J[:, i] = (f(x + dx) - f(x - dx)) / (2 * eps)
    return J


def test_road_jacobian_matches_finite_differences():
    x = np.array([math.log(44.0), math.radians(0.7), math.radians(-0.4), math.log(43.0)])
    c = road_h(x, H) + np.array([0.01, -0.02, 0.003])
    m = RoadMeasurement(c, np.eye(3) * 1e-6, H, RoadNoise(0.02, 0.004, 0.006), 4)
    assert np.allclose(m.jacobian(x), num_jac(m.h, x), rtol=1e-6, atol=1e-8)


def test_temporal_and_flow_jacobians():
    lg = np.linspace(math.log(10), math.log(200), 33)
    tab = DeltaTable(lg, 0.01 + 0.002 * (lg - 3.8) ** 2, np.full(33, 0.01), 500)
    x = np.array([3.8, 0.01, -0.005, 3.79])
    m = TemporalMeasurement(tab, 3.79, 0.01, 4)
    assert np.allclose(m.jacobian(x), num_jac(m.h, x), atol=1e-9)
    f = FlowMeasurement(0.01, -0.01, 0.001, 0.002, 0.003, 0.004, 1.0, 4, gap=2)
    assert f.name == "flow_g2"
    assert np.allclose(f.jacobian(x), num_jac(f.h, x), atol=1e-9)
    assert np.allclose(np.diag(f.R), [0.003 ** 2 + 0.001 ** 2, 0.004 ** 2 + 0.002 ** 2])


def test_state_from_road_round_trip_and_jacobian():
    c = raw_plane_coefficients(45.0, 0.0, math.radians(1.1), math.radians(0.3), H)
    x = state_from_road(c, H)
    assert np.allclose(x, [math.log(45.0), math.radians(1.1), math.radians(0.3)], atol=1e-12)
    J = state_from_road_jacobian(c, H)
    Jn = num_jac(lambda cc: state_from_road(cc, H), c, eps=1e-5)
    assert np.allclose(J, Jn, rtol=1e-5, atol=1e-8)


def test_road_noise_in_state_space():
    """J R J^T = diag(s^2) + J cov_c J^T, because J = (dh/dx)^-1 at x_c."""
    c = raw_plane_coefficients(40.0, 0.0, math.radians(0.5), 0.0, H)
    cov = np.diag([1e-5, 2e-5, 4e-5])
    m = RoadMeasurement(c, cov, H, RoadNoise(0.03, 0.005, 0.007), 3)
    J = state_from_road_jacobian(c, H)
    lhs = J @ m.R @ J.T
    rhs = np.diag([0.03 ** 2, 0.005 ** 2, 0.007 ** 2]) + J @ cov @ J.T
    assert np.allclose(lhs, rhs, rtol=1e-8, atol=1e-14)


def test_iekf_linear_case_equals_kalman():
    x0 = np.array([3.0, 0.01, 0.0])
    P0 = np.diag([0.04, 1e-4, 1e-4])
    f = FlowMeasurement(0.02, 0.005, 0.0, 0.0, 0.01, 0.01, 0.0, 3)
    res = iekf.iterated_update(x0, P0, [f], p_huber=0.999999)
    J = f.jacobian(x0)
    S = J @ P0 @ J.T + f.R
    K = P0 @ J.T @ np.linalg.inv(S)
    assert np.allclose(res.x, x0 + K @ (f.z - J @ x0))
    assert np.allclose(res.P, (np.eye(3) - K @ J) @ P0)


def test_iekf_nonlinear_road_converges_to_truth_without_noise():
    xt = np.array([math.log(46.0), math.radians(0.9), math.radians(-0.6)])
    c = road_h(xt, H)
    m = RoadMeasurement(c, np.eye(3) * 1e-14, H, RoadNoise(1e-6, 1e-7, 1e-7), 3)
    x0 = np.array([math.log(40.0), 0.0, 0.0])
    res = iekf.iterated_update(x0, np.diag([0.1, 1e-3, 1e-3]), [m], p_huber=0.95)
    assert res.converged
    assert np.allclose(res.x, xt, atol=1e-6)


def test_huber_downweights_outlier_block():
    x0 = np.array([3.0, 0.0, 0.0])
    P0 = np.diag([1e-2, 1e-4, 1e-4])
    good = FlowMeasurement(0.001, 0.0, 0.0, 0.0, 0.002, 0.002, 0.0, 3, gap=1)
    bad = FlowMeasurement(0.05, 0.0, 0.0, 0.0, 0.002, 0.002, 0.0, 3, gap=2)
    res = iekf.iterated_update(x0, P0, [good, bad], p_huber=0.95)
    assert res.weights[0] == 1.0 and res.weights[1] < 0.2
    plain = iekf.iterated_update(x0, P0, [good, bad], p_huber=1 - 1e-15)
    assert abs(res.x[1] - 0.001) < abs(plain.x[1] - 0.001)


def test_gate_rejects_far_block():
    x0 = np.array([3.0, 0.0, 0.0])
    P0 = np.diag([1e-2, 1e-6, 1e-6])
    f = FlowMeasurement(0.1, 0.0, 0.0, 0.0, 0.001, 0.001, 0.0, 3)
    ok, d2 = iekf.gate(x0, P0, f, 0.9999)
    assert not ok and d2 > iekf.chi2_ppf(0.9999, 2)


def test_augment_marginalize_and_predict():
    x = np.array([3.0, 0.1, 0.2])
    P = np.array([[0.04, 0.001, 0.0], [0.001, 1e-4, 0.0], [0.0, 0.0, 2e-4]])
    xa, Pa = iekf.augment(x, P)
    assert np.allclose(xa, [3.0, 0.1, 0.2, 3.0])
    assert np.allclose(Pa[3], [0.04, 0.001, 0.0, 0.04])
    xp, Pp = iekf.predict(xa, Pa, (0.01, 0.0, 0.0), 0.1)
    assert Pp[0, 0] == pytest.approx(0.041) and Pp[3, 3] == pytest.approx(0.04)
    xm, Pm = iekf.marginalize(xp, Pp)
    assert xm.shape == (3,) and Pm.shape == (3, 3)


def test_temporal_measurement_recovers_scale_ratio():
    """A pure scale step between frames is observed by the temporal block."""
    lg = np.linspace(math.log(10), math.log(200), 33)
    tab = DeltaTable(lg, np.full(33, 0.05), np.full(33, 0.0), 1000)
    x0 = np.array([3.0, 0.0, 0.0, 3.0])
    P0 = np.diag([0.01, 1e-6, 1e-6, 1e-8])
    m = TemporalMeasurement(tab, 3.0, 1e-4, 4)
    res = iekf.iterated_update(x0, P0, [m], p_huber=0.999999)
    assert res.x[0] - res.x[3] == pytest.approx(0.05, abs=1e-3)


def test_delta_points_exact_on_synthetic_static_scene():
    rng = np.random.default_rng(3)
    gamma_t, gamma_s, Ht = 44.0, 46.0, 0.9      # H t_z = 0.9 m forward motion
    th = math.radians(0.5)
    R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    n = 400
    Zt = rng.uniform(5, 60, n)
    r = np.stack([rng.uniform(-0.5, 0.5, n), rng.uniform(-0.1, 0.2, n), np.ones(n)], axis=1)
    Xt = Zt[:, None] * r
    Xs = Xt @ R.T + np.array([0.02, 0.01, Ht])
    raw_t = gamma_t / Zt
    raw_s = gamma_s / Xs[:, 2]
    m = r @ R[2]
    lg = np.array([math.log(gamma_s)])
    D = delta_points(raw_t, raw_s, m, Ht, lg)
    assert np.allclose(D[0], math.log(gamma_t / gamma_s), atol=1e-12)
    tab = delta_table(raw_t, raw_s, m, Ht, np.linspace(math.log(10), math.log(200), 33))
    z, slope = tab.at(math.log(gamma_s))
    assert z == pytest.approx(math.log(gamma_t / gamma_s), abs=2e-3)   # interpolation
    assert slope > 0


def _synthetic_drive(n=60, seed=0, l_true=math.log(45.0)):
    rng = np.random.default_rng(seed)
    frames = []
    for t in range(n):
        phi, psi = math.radians(0.5 + 0.1 * math.sin(t / 10)), math.radians(-0.3)
        x = np.array([l_true + 0.01 * math.sin(t / 7), phi, psi])
        c = road_h(x, H) * (1 + rng.normal(0, 0.01, 3))
        fl = {1: FlowInput(valid=t > 0, pitch_rad=phi + rng.normal(0, 0.003),
                           roll_rad=psi + rng.normal(0, 0.005), std_pitch_rad=0.001,
                           std_roll_rad=0.001)}
        lg = np.linspace(math.log(10), math.log(200), 33)
        tab = DeltaTable(lg, np.full(33, 0.01 * (math.cos(t / 7) / 7)), np.zeros(33), 500) \
            if t > 0 else None
        frames.append(FrameInputs(frame=f"{t:010d}", dt=0.0 if t == 0 else 0.1,
                                  road_valid=(t % 13 != 5), c=c, cov_c=np.eye(3) * 1e-6,
                                  flow=fl, temporal=tab))
    return frames


CFG = M5Config(height=H, q=(1e-3, 1e-5, 1e-5), road_noise=(0.02, 0.005, 0.008),
               flow_noise=(0.004, 0.006), kappa_f=1.0, flow_gaps=(1,), temporal=True,
               s_delta=0.01, s_logH=0.03)


def test_runner_tracks_synthetic_truth():
    frames = _synthetic_drive()
    out = run_drive(frames, CFG)
    assert all(o.initialized for o in out)
    err = [abs(o.x[0] - (math.log(45.0) + 0.01 * math.sin(t / 7))) for t, o in enumerate(out)]
    assert np.median(err[10:]) < 0.01
    row = out[-1].as_row(CFG.s_logH)
    assert row["std_l_total"] > row["std_l"]


def test_runner_causality_future_frames_do_not_change_past():
    frames = _synthetic_drive(n=50, seed=1)
    base = run_drive(frames, CFG)
    t_cut = 30
    altered = _synthetic_drive(n=50, seed=99)
    mixed = frames[:t_cut + 1] + altered[t_cut + 1:]
    mixed[t_cut + 3].road_valid = False
    out = run_drive(mixed, CFG)
    for t in range(t_cut + 1):
        assert np.array_equal(out[t].x, base[t].x)
        assert np.array_equal(out[t].P, base[t].P)
    trunc = run_drive(frames[:t_cut + 1], CFG)
    for t in range(t_cut + 1):
        assert np.array_equal(trunc[t].x, base[t].x)


def test_runner_no_output_before_first_road():
    frames = _synthetic_drive(n=10)
    for f in frames[:3]:
        f.road_valid = False
    out = run_drive(frames, CFG)
    assert [o.initialized for o in out[:4]] == [False, False, False, True]


def test_runner_oracle_limit_equals_gls():
    """Pinned normal, huge process noise: l = log(H n^T R^-1 c / n^T R^-1 n)."""
    frames = _synthetic_drive(n=8, seed=5)
    cfg = M5Config(height=H, q=(1e6, 1e6, 1e6), road_noise=(0.02, 0.005, 0.008),
                   flow_noise=(1e-8, 1e-8), kappa_f=0.0, flow_gaps=(1,), temporal=False,
                   p_gate=1.0, p_huber=1 - 1e-15)
    for f in frames:
        f.road_valid = True
    out = run_drive(frames, cfg)
    for f, o in zip(frames[1:], out[1:]):
        n = normal_from_pitch_roll(f.flow[1].pitch_rad, f.flow[1].roll_rad)
        R = RoadMeasurement(f.c, f.cov_c, H, RoadNoise(0.02, 0.005, 0.008), 3).R
        Ri = np.linalg.inv(R)
        gam = H * (n @ Ri @ f.c) / (n @ Ri @ n)
        assert math.exp(o.x[0]) == pytest.approx(gam, rel=1e-6)


def test_m3_baselines():
    z = [None, np.array([1.0, 0, 0]), None, np.array([3.0, 0, 0]), np.array([2.0, 0, 0])]
    e = baselines.ema(z, 0.5)
    assert e[0] is None and e[1][0] == 1.0 and e[2][0] == 1.0 and e[3][0] == 2.0
    assert e[4][0] == 2.0
    full = baselines.ema(z, 1.0)
    assert [None if v is None else v[0] for v in full] == [None, 1.0, 1.0, 3.0, 2.0]
    rm = baselines.running_median(z, 3)
    assert rm[3][0] == 2.0 and rm[4][0] == 2.0
    with pytest.raises(ValueError):
        baselines.ema(z, 0.0)
