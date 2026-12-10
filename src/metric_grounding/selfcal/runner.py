"""Causal M5 loop over one drive (T9; config ``t9_selfcal_dev.yaml`` section ``m5``).

Input: a list of :class:`FrameInputs` in frame order (built by ``scripts/run_selfcal.py`` from a
measurement run). Frame t is processed with the records of frames <= t only: the loop never
looks ahead, and the only state carried forward is ``(x, P)``.

Per frame:
1. before initialization: if the road block is valid, ``x0 = decompose_b0(c)``,
   ``P0 = J R_road J^T`` (``J = d(l, phi, psi)/dc``); otherwise no output;
2. otherwise predict (random walk, ``Q dt``); with temporal coupling, clone ``l_{t-1}`` first;
3. build the blocks (temporal, flow of each enabled gap, road), gate each against the prior,
   one joint robust iterated update over the accepted blocks, drop the clone.

No ground truth is used here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from metric_grounding.selfcal import iekf
from metric_grounding.selfcal.measurements import (DeltaTable, FlowMeasurement, RoadMeasurement,
                                                   RoadNoise, TemporalMeasurement,
                                                   state_from_road, state_from_road_jacobian)


@dataclass(frozen=True)
class M5Config:
    height: float
    q: tuple                       # (q_l, q_phi, q_psi) per second
    road_noise: tuple              # (s_l, s_phi_r, s_psi_r)
    flow_noise: tuple              # (s_phi_f, s_psi_f)
    kappa_f: float
    flow_gaps: tuple = (1,)
    temporal: bool = False
    s_delta: float = 0.0
    s_logH: float = 0.0
    p_gate: float = 0.9999
    p_huber: float = 0.95
    max_iter: int = 10
    tol: float = 1e-10

    @classmethod
    def from_dict(cls, d: Mapping) -> "M5Config":
        d = dict(d)
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown M5 config keys: {sorted(unknown)}")
        for k in ("q", "road_noise", "flow_noise", "flow_gaps"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


@dataclass
class FlowInput:
    valid: bool
    pitch_rad: float = float("nan")
    roll_rad: float = float("nan")
    std_pitch_rad: float = float("nan")
    std_roll_rad: float = float("nan")


@dataclass
class FrameInputs:
    frame: str
    dt: float                                  # seconds since the previous frame (0 for t = 0)
    road_valid: bool = False
    c: Optional[np.ndarray] = None
    cov_c: Optional[np.ndarray] = None
    flow: Dict[int, FlowInput] = field(default_factory=dict)
    temporal: Optional[DeltaTable] = None
    height: Optional[float] = None             # per-frame H override (oracle sanity only)


@dataclass
class FrameOutput:
    frame: str
    initialized: bool
    x: Optional[np.ndarray] = None
    P: Optional[np.ndarray] = None
    blocks: Dict[str, dict] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = True

    def as_row(self, s_logH: float) -> dict:
        row = {"frame": self.frame, "initialized": int(self.initialized)}
        if not self.initialized:
            return row
        x, P = self.x, self.P
        row.update({"l": float(x[0]), "gamma": math.exp(float(x[0])),
                    "pitch_deg": math.degrees(float(x[1])), "roll_deg": math.degrees(float(x[2])),
                    "std_l": math.sqrt(max(P[0, 0], 0.0)),
                    "std_l_total": math.sqrt(max(P[0, 0], 0.0) + s_logH ** 2),
                    "std_pitch_deg": math.degrees(math.sqrt(max(P[1, 1], 0.0))),
                    "std_roll_deg": math.degrees(math.sqrt(max(P[2, 2], 0.0))),
                    "P_l_phi": float(P[0, 1]), "P_l_psi": float(P[0, 2]),
                    "P_phi_psi": float(P[1, 2]),
                    "iterations": self.iterations, "converged": int(self.converged)})
        acc = []
        for name, b in self.blocks.items():
            row[f"{name}_d2"] = b["d2"]
            row[f"{name}_accepted"] = int(b["accepted"])
            if b["accepted"]:
                acc.append(name)
                row[f"{name}_weight"] = b.get("weight", float("nan"))
        row["accepted"] = ";".join(acc)
        return row


def _blocks(fi: FrameInputs, cfg: M5Config, x_prior: np.ndarray, height: float, dim: int,
            lbar: Optional[float]) -> List:
    out = []
    if cfg.temporal and lbar is not None and fi.temporal is not None:
        out.append(TemporalMeasurement(fi.temporal, lbar, cfg.s_delta, dim))
    for g in cfg.flow_gaps:
        f = fi.flow.get(int(g))
        if f is not None and f.valid:
            out.append(FlowMeasurement(f.pitch_rad, f.roll_rad, f.std_pitch_rad, f.std_roll_rad,
                                       cfg.flow_noise[0], cfg.flow_noise[1], cfg.kappa_f, dim,
                                       gap=int(g)))
    if fi.road_valid:
        out.append(RoadMeasurement(fi.c, fi.cov_c, height, RoadNoise(*cfg.road_noise), dim))
    return out


def run_drive(frames: Sequence[FrameInputs], cfg: M5Config) -> List[FrameOutput]:
    """Causal filter over one drive (see module docstring)."""
    outputs: List[FrameOutput] = []
    x = P = None
    for fi in frames:
        height = float(fi.height) if fi.height is not None else float(cfg.height)
        if x is None:
            if not fi.road_valid:
                outputs.append(FrameOutput(frame=fi.frame, initialized=False))
                continue
            road = RoadMeasurement(fi.c, fi.cov_c, height, RoadNoise(*cfg.road_noise), 3)
            x = state_from_road(fi.c, height)
            Jc = state_from_road_jacobian(fi.c, height)
            P = Jc @ road.R @ Jc.T
            P = 0.5 * (P + P.T)
            outputs.append(FrameOutput(frame=fi.frame, initialized=True, x=x.copy(), P=P.copy(),
                                       blocks={"road": {"d2": 0.0, "accepted": True,
                                                        "weight": 1.0}}))
            continue
        lbar = float(x[0])
        x, P = iekf.predict(x, P, cfg.q, fi.dt)
        dim = 3
        if cfg.temporal:
            x, P = iekf.augment(x, P)
            dim = 4
        blocks = _blocks(fi, cfg, x, height, dim, lbar if cfg.temporal else None)
        info, accepted = {}, []
        for b in blocks:
            ok, d2 = iekf.gate(x, P, b, cfg.p_gate)
            info[b.name] = {"d2": d2, "accepted": ok}
            if ok:
                accepted.append(b)
        res = iekf.iterated_update(x, P, accepted, p_huber=cfg.p_huber, max_iter=cfg.max_iter,
                                   tol=cfg.tol)
        for b, w in zip(accepted, res.weights):
            info[b.name]["weight"] = w
        x, P = iekf.marginalize(res.x, res.P, 3)
        outputs.append(FrameOutput(frame=fi.frame, initialized=True, x=x.copy(), P=P.copy(),
                                   blocks=info, iterations=res.iterations,
                                   converged=res.converged))
    return outputs
