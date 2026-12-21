"""alpha'-0 training helpers: scene splits by physical unit and rig-balanced batching (plan v2.1 Section 2.3).

- Splits are made over physical scene units. vKITTI2 groups are ``<Scene>_<variant>``: the clone / fog / rain variants
  of one physical scene are one unit and always fall on the same side of a split. Other rigs: one group = one unit.
- Rig balance: every optimizer step takes one batch of ``bs`` frames from EACH training rig, and the step loss is the
  equal-weight mean of the per-rig batch means (gradient accumulation). An epoch has ceil(max_rig frames / bs) steps,
  so the largest rig is seen once per epoch and smaller rigs cycle; each rig's frame stream is reshuffled per pass
  by group (groups in random order, frames shuffled within a group).
- Validation loss for early stopping: equal-weight mean over rigs of the per-rig mean frame loss.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np


def physical_unit(rig: str, group: str) -> str:
    """Split unit of a group: the vKITTI2 scene prefix (``Scene01``) or the group itself."""
    if rig == "vkitti2":
        return group.split("_", 1)[0]
    return group


def split_units(rig: str, groups: Iterable[str], frac: float, seed: int) -> Tuple[Set[str], Set[str]]:
    """(first, second) group sets; the second gets max(1, round(frac * units)) physical units (seeded)."""
    groups = sorted(set(groups))
    units = np.array(sorted({physical_unit(rig, g) for g in groups}))
    if units.size == 0:
        return set(), set()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(units.size)
    n2 = max(1, int(round(frac * units.size)))
    second = set(units[perm[:n2]].tolist())
    return ({g for g in groups if physical_unit(rig, g) not in second},
            {g for g in groups if physical_unit(rig, g) in second})


class RigStream:
    """Endless stream of frame indices of one rig, reshuffled by group on every pass."""

    def __init__(self, idx: np.ndarray, group_of_idx: np.ndarray, rng: np.random.Generator):
        self.idx = np.asarray(idx)
        self.grp = np.asarray(group_of_idx)
        if self.idx.shape != self.grp.shape:
            raise ValueError("idx and group_of_idx must align")
        self.rng = rng
        self.buf = np.empty(0, dtype=self.idx.dtype)
        self.passes = 0

    def _new_pass(self) -> np.ndarray:
        groups = np.unique(self.grp)
        self.rng.shuffle(groups)
        self.passes += 1
        return np.concatenate([self.rng.permutation(self.idx[self.grp == g]) for g in groups])

    def take(self, n: int) -> np.ndarray:
        if self.idx.size == 0:
            raise ValueError("empty stream")
        while self.buf.size < n:
            self.buf = np.concatenate([self.buf, self._new_pass()])
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def steps_per_epoch(n_by_rig: Mapping[str, int], bs: int) -> int:
    n = [v for v in n_by_rig.values() if v > 0]
    return max(math.ceil(v / bs) for v in n) if n else 0


def balanced_epoch(streams: Mapping[str, RigStream], n_by_rig: Mapping[str, int], bs: int) -> List[List[Tuple[str, np.ndarray]]]:
    """Steps of one epoch; each step = [(rig, idx of bs frames)] with one batch per rig that has frames."""
    rigs = sorted(r for r, n in n_by_rig.items() if n > 0)
    return [[(r, streams[r].take(bs)) for r in rigs] for _ in range(steps_per_epoch(n_by_rig, bs))]


def equal_rig_mean(sum_by_rig: Mapping[str, float], n_by_rig: Mapping[str, int]) -> float:
    """Mean over rigs (with frames) of the per-rig mean loss."""
    v = [sum_by_rig[r] / n_by_rig[r] for r in sorted(n_by_rig) if n_by_rig[r] > 0]
    return float(np.mean(v)) if v else float("nan")


def balanced_backward(losses: Sequence) -> float:
    """Backpropagate the equal-weight mean of per-rig batch losses (one tensor per rig); returns its value."""
    total = 0.0
    for loss in losses:
        (loss / len(losses)).backward()
        total += float(loss) / len(losses)
    return total


ABLATIONS = ("no_branch_a", "no_branch_b", "no_occupancy", "no_h_ratio", "h_cal_only")


def ablate_branch_b(b: np.ndarray, ablation: str, h_cal: np.ndarray, i_log_d_hat_road: int, i_log_d_hat: int,
                    i_log_h_ratio: int) -> np.ndarray:
    """Branch-B input of a scale ablation (plan 2.4); other ablations return a copy unchanged.
    no_h_ratio: log(H_cal / c_F1) -> 0 and log d_hat_road -> log d_hat; h_cal_only: log(H_cal / c_F1) -> log H_cal
    (no c_F1) and log d_hat_road -> log d_hat."""
    b = np.array(b, dtype=np.float32, copy=True)
    if ablation in ("no_h_ratio", "h_cal_only"):
        b[:, i_log_d_hat_road] = b[:, i_log_d_hat]
        b[:, i_log_h_ratio] = 0.0 if ablation == "no_h_ratio" else np.log(np.asarray(h_cal, dtype=np.float32))
    return b
