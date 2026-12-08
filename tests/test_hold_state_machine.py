"""Unit tests for the ported legacy HOLD state machine (T4)."""

import math

import numpy as np
import pytest

from metric_grounding.legacy_v1 import hold_state_machine as hs
from metric_grounding.legacy_v1.hold_state_machine import HoldParams, ScaleState

P = HoldParams()


def locked(s=10.0):
    """A state right after INIT_LOCK at scale s."""
    return ScaleState(mode="TRACKING", s_final=s, last_good_s=s)


def test_defaults_match_legacy_cli():
    assert P == HoldParams(conf_high=0.68, conf_mid=0.50, alpha_fast=0.08, alpha_slow=0.025,
                           alpha_jump=0.015, jump_slow_ratio=0.04, jump_reject_ratio=0.10,
                           jump_freeze_ratio=0.30, init_good_frames=3,
                           scale_stability_k=4.0, target_lane_pixels=1500)


def test_from_mapping_strict():
    cfg = {f: getattr(P, f) for f in P.__dataclass_fields__}
    assert HoldParams.from_mapping(cfg) == P
    with pytest.raises(ValueError):
        HoldParams.from_mapping({**cfg, "extra": 1})
    with pytest.raises(KeyError):
        HoldParams.from_mapping({k: v for k, v in cfg.items() if k != "conf_mid"})
    with pytest.raises(ValueError):
        HoldParams.from_mapping({**cfg, "init_good_frames": 2.5})
    assert isinstance(HoldParams.from_mapping(cfg).init_good_frames, int)


def test_blend_and_clip():
    assert hs.blend(None, 3.0, 0.1) == 3.0
    assert hs.blend(2.0, None, 0.1) == 2.0
    assert hs.blend(2.0, 3.0, 0.25) == 0.25 * 3.0 + 0.75 * 2.0
    assert hs.clip01(-1) == 0.0 and hs.clip01(2) == 1.0 and hs.clip01(0.3) == 0.3


def test_init_needs_consecutive_good_frames():
    st = ScaleState()
    acts = [hs.update_scale_state(st, 10.0, 0.7, P).action for _ in range(2)]
    assert acts == ["INIT_WAIT", "INIT_WAIT"] and st.good_count == 2
    # a low-confidence frame resets the counter
    assert hs.update_scale_state(st, 10.0, 0.5, P).action == "INIT_WAIT"
    assert st.good_count == 0
    # a missing candidate also resets
    hs.update_scale_state(st, 10.0, 0.7, P)
    hs.update_scale_state(st, None, 0.9, P)
    assert st.good_count == 0
    for _ in range(2):
        hs.update_scale_state(st, 11.0, 0.7, P)
    r = hs.update_scale_state(st, 12.0, 0.68, P)  # conf_high is inclusive
    assert (r.action, r.mode, r.s_final) == ("INIT_LOCK", "TRACKING", 12.0)
    assert st.last_good_s == 12.0 and st.good_count == 0 and st.hold_count == 0


def test_init_has_no_s_final_output():
    st = ScaleState()
    r = hs.update_scale_state(st, 10.0, 0.9, P)
    assert r.s_final is None and r.jump_ratio is None


def test_tracking_fast_slow_freeze():
    st = locked(10.0)
    r = hs.update_scale_state(st, 10.2, 0.9, P)  # jump 0.02 <= 0.04, high conf
    assert r.action == "FAST" and r.s_final == 0.08 * 10.2 + 0.92 * 10.0
    assert r.jump_ratio == pytest.approx(0.02)
    st = locked(10.0)
    r = hs.update_scale_state(st, 10.2, 0.6, P)  # mid conf
    assert r.action == "SLOW" and r.s_final == 0.025 * 10.2 + 0.975 * 10.0
    st = locked(10.0)
    r = hs.update_scale_state(st, 10.2, 0.49, P)  # below conf_mid
    assert (r.action, r.mode, r.s_final, st.hold_count) == ("FREEZE", "HOLD", 10.0, 1)


def test_jump_gate():
    st = locked(10.0)
    r = hs.update_scale_state(st, 10.5, 0.9, P)  # 0.05 -> FORCE_SLOW even with high conf
    assert r.action == "FORCE_SLOW" and r.s_final == 0.025 * 10.5 + 0.975 * 10.0
    st = locked(10.0)
    r = hs.update_scale_state(st, 12.0, 0.9, P)  # 0.2 -> JUMP_REJECT
    assert r.action == "JUMP_REJECT" and r.s_final == 0.015 * 12.0 + 0.985 * 10.0
    st = locked(10.0)
    r = hs.update_scale_state(st, 13.5, 0.9, P)  # 0.35 -> FREEZE, state untouched
    assert (r.action, r.mode, r.s_final, st.hold_count) == ("FREEZE", "HOLD", 10.0, 1)
    # boundaries are strict ">"
    st = locked(10.0)
    assert hs.update_scale_state(st, 10.0 * 1.25, 0.9, P).action == "JUMP_REJECT"


def test_jump_gate_before_low_confidence_in_tracking():
    st = locked(10.0)
    r = hs.update_scale_state(st, 10.5, 0.3, P)  # moderate jump, low conf -> FREEZE
    assert r.action == "FREEZE" and r.s_final == 10.0


def test_missing_candidate():
    st = locked(10.0)
    assert hs.update_scale_state(st, None, 0.9, P).action == "FREEZE"
    r = hs.update_scale_state(st, None, 0.9, P)
    assert (r.action, r.mode, st.hold_count, r.s_final) == ("HOLD", "HOLD", 2, 10.0)


def test_hold_recovery():
    st = ScaleState(mode="HOLD", s_final=10.0, last_good_s=10.0, hold_count=3)
    r = hs.update_scale_state(st, 10.1, 0.9, P)  # no FAST on recovery
    assert (r.action, r.mode) == ("SLOW", "TRACKING")
    assert r.s_final == 0.025 * 10.1 + 0.975 * 10.0 and st.hold_count == 0
    st = ScaleState(mode="HOLD", s_final=10.0, hold_count=3)
    r = hs.update_scale_state(st, 11.5, 0.9, P)
    assert (r.action, r.mode) == ("JUMP_REJECT", "TRACKING")
    # mid confidence with a controlled jump: slow approach, stays HOLD
    st = ScaleState(mode="HOLD", s_final=10.0, hold_count=3)
    r = hs.update_scale_state(st, 10.5, 0.6, P)
    assert (r.action, r.mode, st.hold_count) == ("FORCE_SLOW", "HOLD", 4)
    assert st.last_good_s == r.s_final
    # mid confidence, small jump: HOLD
    st = ScaleState(mode="HOLD", s_final=10.0, hold_count=3)
    r = hs.update_scale_state(st, 10.1, 0.6, P)
    assert (r.action, r.mode, r.s_final, st.hold_count) == ("HOLD", "HOLD", 10.0, 4)


def test_temporal_score():
    assert hs.temporal_scale_stability_score(None, 10.0) == 0.0
    assert hs.temporal_scale_stability_score(10.0, None) == 0.5
    assert hs.temporal_scale_stability_score(11.0, 10.0, k=4.0) == math.exp(-0.4)
    assert hs.temporal_scale_stability_score(10.0, 10.0) == 1.0


def test_lane_score():
    assert hs.lane_visibility_score(750, 1500) == 0.5
    assert hs.lane_visibility_score(3000, 1500) == 1.0
    assert hs.lane_visibility_score(5, 0) == 1.0  # max(target, 1)
    m = np.zeros((4, 4), np.uint8)
    m[0, :3] = 1
    assert hs.lane_pixel_count(m) == 3


def test_center_region_and_mask_score():
    region = hs.center_region_mask(100, 200)
    # cx=100, half_w=int(200*0.45*0.5)=45, rows from int(100*0.55)=55
    assert region[55:, 55:145].all() and region.sum() == 45 * 90
    road = np.zeros((100, 200), np.uint8)
    hood = np.zeros((100, 200), np.float32)
    assert hs.mask_visibility_score_with_prior(road, hood) == (0.5, 0)
    road[:] = 255
    assert hs.mask_visibility_score_with_prior(road, hood) == (1.0, 20000)
    hood[:] = 0.5
    score, n = hs.mask_visibility_score_with_prior((road > 0).astype(np.uint8), hood)
    assert score == 0.75 and n == 20000  # {0,1} masks are normalised


def test_fuse_confidence():
    assert hs.fuse_confidence(1, 1, 1, 1) == 1.0
    assert hs.fuse_confidence(1, 0.5, 0.5, 0) == 0.18 + 0.42 * 0.5 + 0.20 * 0.5
    assert hs.CONFIDENCE_WEIGHTS == (0.18, 0.42, 0.20, 0.20)


def test_step_with_confidence_uses_previous_s_final():
    st = locked(10.0)
    step, conf, s_temp = hs.step_with_confidence(st, 11.0, 1500, 1.0, 1.0, P)
    assert s_temp == math.exp(-0.4)
    assert conf == hs.fuse_confidence(1.0, s_temp, 1.0, 1.0)
    assert step.action == "FORCE_SLOW"  # jump 0.10 is not > 0.10


def test_causal_prefix_invariance():
    rng = np.random.default_rng(0)
    cands = [None if rng.random() < 0.1 else float(10 + rng.normal(0, 0.5))
             for _ in range(300)]
    confs = [float(rng.uniform(0.3, 1.0)) for _ in range(300)]

    def run(c, q):
        st = ScaleState()
        return [hs.update_scale_state(st, a, b, P) for a, b in zip(c, q)]

    base = run(cands, confs)
    t = 150
    c2 = cands[:t] + [float(x) for x in rng.uniform(1, 30, 150)]
    q2 = confs[:t] + [float(x) for x in rng.uniform(0, 1, 150)]
    assert run(c2, q2)[:t] == base[:t]
    assert {r.action for r in base} >= {"INIT_LOCK", "FAST", "SLOW"}
