"""Legacy HOLD scale state machine and frame confidence (method M1, Blueprint A work item T4).

Bit-compatible port of the post-review legacy video pipeline
``scripts/infer/test_full_system_video_scale_stable.py`` (SHA256 ``1fa46fe5...c8aa``):

- ``clip01`` / ``blend``                         L94-103
- ``center_region_mask``                         L726-737
- ``normalize_mask``                             L709-716
- confidence scores and fusion                   L2355-2413
- ``ScaleState`` and ``update_scale_state``      L402-408, L2421-2604
- parameter defaults                             L3455-3466 (``--target-lane-pixels`` ...
  ``--init-good-frames``)

Differences from the legacy code, none of which changes any output:
- the per-step ``history`` deque of ``ScaleState`` (visualisation only) is not kept; the
  jump ratio of the last step is returned in :class:`StepResult` instead;
- parameters are an explicit :class:`HoldParams` instead of an ``argparse`` namespace.

The state machine consumes a per-frame scale candidate (``None`` when the frame has none) and
a confidence in [0, 1]; it never sees ground truth. It is causal by construction: the output
at frame t depends only on the inputs of frames <= t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional, Tuple

import numpy as np

# Update actions (legacy names). Effective scale updates in the legacy record metrics are
# FAST, SLOW, FORCE_SLOW and JUMP_REJECT; INIT_LOCK is counted separately.
INIT_WAIT = "INIT_WAIT"
INIT_LOCK = "INIT_LOCK"
FAST = "FAST"
SLOW = "SLOW"
FORCE_SLOW = "FORCE_SLOW"
JUMP_REJECT = "JUMP_REJECT"
FREEZE = "FREEZE"
HOLD = "HOLD"
UPDATE_ACTIONS = (FAST, SLOW, FORCE_SLOW, JUMP_REJECT)

MODE_INIT = "INIT"
MODE_TRACKING = "TRACKING"
MODE_HOLD = "HOLD"


@dataclass(frozen=True)
class HoldParams:
    """Parameters of the legacy state machine and confidence (legacy CLI defaults)."""

    conf_high: float = 0.68
    conf_mid: float = 0.50
    alpha_fast: float = 0.08
    alpha_slow: float = 0.025
    alpha_jump: float = 0.015
    jump_slow_ratio: float = 0.04
    jump_reject_ratio: float = 0.10
    jump_freeze_ratio: float = 0.30
    init_good_frames: int = 3
    scale_stability_k: float = 4.0
    target_lane_pixels: int = 1500

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "HoldParams":
        """Build from a config mapping; unknown keys are an error, missing keys a KeyError."""
        names = {f.name for f in fields(cls)}
        unknown = set(cfg) - names
        if unknown:
            raise ValueError(f"unknown HOLD parameters: {sorted(unknown)}")
        missing = names - set(cfg)
        if missing:
            raise KeyError(f"missing HOLD parameters: {sorted(missing)}")
        kwargs = {}
        for f in fields(cls):
            v = cfg[f.name]
            if f.type == "int":
                if int(v) != v:
                    raise ValueError(f"{f.name} must be an integer, got {v!r}")
                kwargs[f.name] = int(v)
            else:
                kwargs[f.name] = float(v)
        return cls(**kwargs)


@dataclass
class ScaleState:
    """Mutable state; field names and initial values as in the legacy ``ScaleState``."""

    mode: str = MODE_INIT
    s_final: Optional[float] = None
    last_good_s: Optional[float] = None
    good_count: int = 0
    hold_count: int = 0


@dataclass(frozen=True)
class StepResult:
    action: str
    mode: str
    s_final: Optional[float]
    jump_ratio: Optional[float]


# ----------------------------------------------------------------------------------------
# helpers (legacy L94-103, L709-737)
# ----------------------------------------------------------------------------------------

def clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def blend(prev_v: Optional[float], curr_v: Optional[float], alpha: float) -> Optional[float]:
    if curr_v is None:
        return prev_v
    if prev_v is None:
        return curr_v
    return alpha * curr_v + (1.0 - alpha) * prev_v


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """uint8 mask with foreground 255 (a {0,1} mask is multiplied by 255)."""
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    if mask.max() <= 1:
        mask = mask * 255
    return mask


def center_region_mask(h: int, w: int, x_ratio: float = 0.50, width_ratio: float = 0.45,
                       y_ratio0: float = 0.55) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cx = int(w * x_ratio)
    half_w = int(w * width_ratio * 0.5)
    x0 = max(0, cx - half_w)
    x1 = min(w, cx + half_w)
    y0 = int(h * y_ratio0)
    m[y0:, x0:x1] = 1
    return m


# ----------------------------------------------------------------------------------------
# confidence (legacy L2355-2413)
# ----------------------------------------------------------------------------------------

CONFIDENCE_WEIGHTS = (0.18, 0.42, 0.20, 0.20)  # lane, temporal, mask, hood


def lane_visibility_score(lane_pixels: int, target_lane_pixels: int = 1500) -> float:
    """Legacy ``compute_lane_visibility_score`` given the lane pixel count."""
    return clip01(lane_pixels / float(max(target_lane_pixels, 1)))


def lane_pixel_count(lane_mask: np.ndarray) -> int:
    return int((normalize_mask(lane_mask) > 0).sum())


def temporal_scale_stability_score(s_candidate: Optional[float], s_prev: Optional[float],
                                   k: float = 4.0) -> float:
    if s_candidate is None:
        return 0.0
    if s_prev is None:
        return 0.5
    ratio = abs(s_candidate - s_prev) / max(abs(s_prev), 1e-6)
    return clip01(math.exp(-k * ratio))


def mask_visibility_score_with_prior(road_mask: np.ndarray,
                                     hood_soft_mask: np.ndarray) -> Tuple[float, int]:
    """Legacy ``compute_mask_visibility_score_with_prior``: (score, road pixel count)."""
    road_mask = normalize_mask(road_mask)
    h, w = road_mask.shape[:2]
    region = center_region_mask(h, w, x_ratio=0.5, width_ratio=0.45, y_ratio0=0.55)
    road_valid = ((road_mask > 0).astype(np.float32) * (1.0 - hood_soft_mask))
    valid = road_valid * (region > 0).astype(np.float32)
    denom = float((region > 0).sum())
    if denom <= 0:
        return 0.0, int((road_mask > 0).sum())
    ratio = float(valid.sum()) / max(denom, 1.0)
    score = 0.5 + 0.5 * ratio
    return clip01(score), int((road_mask > 0).sum())


def fuse_confidence(score_lane_visibility: float, score_temporal_scale_stability: float,
                    score_mask_visibility: float, score_hood_quality: float) -> float:
    conf = (
        0.18 * score_lane_visibility +
        0.42 * score_temporal_scale_stability +
        0.20 * score_mask_visibility +
        0.20 * score_hood_quality
    )
    return clip01(conf)


# ----------------------------------------------------------------------------------------
# state machine (legacy L2421-2604)
# ----------------------------------------------------------------------------------------

def update_scale_state(state: ScaleState, s_candidate: Optional[float], confidence: float,
                       params: HoldParams) -> StepResult:
    """One causal step. Mutates ``state`` in place (as the legacy code) and returns the step."""
    update_action = HOLD
    jump_ratio = None

    if state.s_final is not None and s_candidate is not None:
        jump_ratio = abs(s_candidate - state.s_final) / max(abs(state.s_final), 1e-6)

    def result() -> StepResult:
        return StepResult(update_action, state.mode, state.s_final, jump_ratio)

    # 1) INIT: no jump gate
    if state.mode == MODE_INIT:
        if s_candidate is not None and confidence >= params.conf_high:
            state.good_count += 1
            if state.good_count >= params.init_good_frames:
                state.s_final = s_candidate
                state.last_good_s = s_candidate
                state.mode = MODE_TRACKING
                state.good_count = 0
                state.hold_count = 0
                update_action = INIT_LOCK
            else:
                update_action = INIT_WAIT
        else:
            state.good_count = 0
            update_action = INIT_WAIT
        return result()

    # 2) no candidate: enter / stay in HOLD
    if s_candidate is None:
        if state.mode == MODE_TRACKING:
            state.mode = MODE_HOLD
            state.hold_count = 1
            update_action = FREEZE
        else:
            state.hold_count += 1
            update_action = HOLD
        return result()

    # 3) jump gate
    force_alpha = None
    force_action = None
    if jump_ratio is not None:
        if jump_ratio > params.jump_freeze_ratio:
            state.mode = MODE_HOLD
            state.hold_count += 1
            update_action = FREEZE
            return result()
        elif jump_ratio > params.jump_reject_ratio:
            force_alpha = params.alpha_jump
            force_action = JUMP_REJECT
        elif jump_ratio > params.jump_slow_ratio:
            force_alpha = params.alpha_slow
            force_action = FORCE_SLOW

    # 4) TRACKING
    if state.mode == MODE_TRACKING:
        if confidence < params.conf_mid:
            state.mode = MODE_HOLD
            state.hold_count = 1
            update_action = FREEZE
        else:
            if force_alpha is not None:
                state.s_final = blend(state.s_final, s_candidate, force_alpha)
                state.last_good_s = state.s_final
                state.hold_count = 0
                update_action = force_action
            elif confidence >= params.conf_high:
                state.s_final = blend(state.s_final, s_candidate, params.alpha_fast)
                state.last_good_s = state.s_final
                state.hold_count = 0
                update_action = FAST
            else:
                state.s_final = blend(state.s_final, s_candidate, params.alpha_slow)
                state.last_good_s = state.s_final
                state.hold_count = 0
                update_action = SLOW

    # 5) HOLD
    elif state.mode == MODE_HOLD:
        if confidence >= params.conf_high:
            state.mode = MODE_TRACKING
            if force_alpha is not None:
                state.s_final = blend(state.s_final, s_candidate, force_alpha)
                update_action = force_action
            else:
                state.s_final = blend(state.s_final, s_candidate, params.alpha_slow)
                update_action = SLOW
            state.last_good_s = state.s_final
            state.hold_count = 0
        elif confidence >= params.conf_mid and force_alpha is not None:
            state.s_final = blend(state.s_final, s_candidate, force_alpha)
            state.last_good_s = state.s_final
            state.hold_count += 1
            update_action = force_action
        else:
            state.hold_count += 1
            update_action = HOLD

    return result()


def step_with_confidence(state: ScaleState, s_candidate: Optional[float], lane_pixels: int,
                         score_mask_visibility: float, hood_conf: float,
                         params: HoldParams) -> Tuple[StepResult, float, float]:
    """Legacy per-frame order (L3086-3092): temporal score uses ``s_final`` before the update.

    Returns ``(step, confidence, score_temporal_scale_stability)``.
    """
    s_lane = lane_visibility_score(lane_pixels, params.target_lane_pixels)
    s_temp = temporal_scale_stability_score(s_candidate, state.s_final, params.scale_stability_k)
    conf = fuse_confidence(s_lane, s_temp, score_mask_visibility, hood_conf)
    return update_scale_state(state, s_candidate, conf, params), conf, s_temp
