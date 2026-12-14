"""R1 scene-level and sequential monitoring statistics (evaluation side; ``docs/r1/r1_ddad_plan.md`` step C5).

- ``between_scene_share``: SS_between / SS_total of a per-frame quantity (eta squared), the share of
  its variance explained by the scene.
- ``within_scene_auroc``: AUROC over (positive, negative) frame pairs of the same scene only,
  pooled over scenes (each scene weighted by its number of such pairs); ties count one half.
- ``first_n_split``: per scene (frames in time order), score = median of the signal over the first
  N frames; the remaining frames are the ones the scene-level decision is applied to.
- ``crc_threshold_fast``: the same threshold as ``eval.crc.crc_threshold`` (scan the distinct scores
  upwards, stop at the first violation), computed with one sort and a cumulative sum: the mean
  scene loss at t is the sum over frames with score < t of failed / (n_scenes * n_frames_of_scene).
- ``crossfit_crc``: conformal risk control with scenes as units, honest on the development set by
  cross-fitting: scenes are split into K folds (R repetitions, seeded); the threshold is calibrated
  on K-1 folds and applied to the held-out fold.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from metric_grounding.eval.crc import scene_losses


def between_scene_share(values: Sequence[float], scenes: Sequence[str]) -> float:
    x = np.asarray(values, dtype=np.float64)
    s = np.asarray(scenes)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite value")
    sst = float(np.sum((x - x.mean()) ** 2))
    if sst == 0:
        return float("nan")
    ssb = 0.0
    for name in dict.fromkeys(s.tolist()):
        v = x[s == name]
        ssb += v.size * (v.mean() - x.mean()) ** 2
    return float(ssb / sst)


def within_scene_auroc(scores: Sequence[float], labels: Sequence[bool], scenes: Sequence[str]) -> Dict[str, float]:
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scenes)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite score")
    u_sum, pairs, used = 0.0, 0, 0
    for name in dict.fromkeys(s.tolist()):
        sel = s == name
        yy = y[sel]
        n1, n0 = int(yy.sum()), int((~yy).sum())
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(x[sel], method="average")
        u_sum += float(r[yy].sum() - n1 * (n1 + 1) / 2.0)
        pairs += n1 * n0
        used += 1
    return {"auroc": u_sum / pairs if pairs else float("nan"), "pairs": pairs, "scenes_used": used}


def first_n_split(scores_in_time: Sequence[float], labels_in_time: Sequence[bool], n: int) -> Tuple[float, np.ndarray]:
    """``(scene score, labels of the remaining frames)``; score = median of the first ``n`` finite scores."""
    x = np.asarray(scores_in_time, dtype=np.float64)
    y = np.asarray(labels_in_time, dtype=bool)
    if n < 1 or n >= x.size:
        raise ValueError("n must be in [1, number of frames)")
    head = x[:n][np.isfinite(x[:n])]
    return (float(np.median(head)) if head.size else float("nan")), y[n:]


def cumulative_median(scores_in_time: Sequence[float]) -> np.ndarray:
    """Causal running median: value at t = median of the finite scores at frames 0..t (NaN if none)."""
    x = np.asarray(scores_in_time, dtype=np.float64)
    out = np.full(x.size, np.nan)
    seen: List[float] = []
    for t, v in enumerate(x):
        if np.isfinite(v):
            seen.append(float(v))
        if seen:
            out[t] = float(np.median(seen))
    return out


def crc_threshold_fast(scores: Sequence[np.ndarray], failed: Sequence[np.ndarray], alpha: float,
                       bound: float = 1.0) -> float:
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scenes")
    s = np.concatenate([np.asarray(x, np.float64) for x in scores])
    if not np.all(np.isfinite(s)):
        raise ValueError("non-finite score")
    w = np.concatenate([np.asarray(f, bool).astype(np.float64) / (n * max(len(f), 1)) for f in failed])
    order = np.argsort(s, kind="stable")
    ss, cw = s[order], np.concatenate([[0.0], np.cumsum(w[order])])
    cands = np.concatenate([np.unique(s), [np.inf]])
    risk = cw[np.searchsorted(ss, cands, side="left")]       # mean scene loss when accepting s < t
    viol = np.flatnonzero((n * risk + bound) / (n + 1) > alpha)
    if viol.size == 0:
        return float(np.inf)
    return float("-inf") if viol[0] == 0 else float(cands[viol[0] - 1])


def crossfit_crc(scores: List[np.ndarray], failed: List[np.ndarray], alpha: float, folds: int, repeats: int,
                 seed: int) -> Dict[str, float]:
    """Held-out realised loss and accepted fraction of the CRC rule (accept if score < t)."""
    n = len(scores)
    if n < folds:
        raise ValueError("fewer scenes than folds")
    rng = np.random.default_rng(int(seed))
    losses, acc_frames, all_frames, rep_loss, rep_acc = [], 0, 0, [], []
    for _ in range(repeats):
        perm = rng.permutation(n)
        parts = np.array_split(perm, folds)
        r_loss, r_acc, r_n = [], 0, 0
        for k in range(folds):
            hold = set(parts[k].tolist())
            tr = [i for i in range(n) if i not in hold]
            t = crc_threshold_fast([scores[i] for i in tr], [failed[i] for i in tr], alpha)
            ho = sorted(hold)
            r_loss += scene_losses(t, [scores[i] for i in ho], [failed[i] for i in ho]).tolist()
            for i in ho:
                r_acc += int((np.asarray(scores[i]) < t).sum())
                r_n += int(np.asarray(scores[i]).size)
        losses += r_loss
        acc_frames += r_acc
        all_frames += r_n
        rep_loss.append(float(np.mean(r_loss)))
        rep_acc.append(r_acc / r_n)
    return {"loss_mean": float(np.mean(losses)), "accepted_frac": acc_frames / all_frames,
            "loss_rep_min": float(np.min(rep_loss)), "loss_rep_max": float(np.max(rep_loss)),
            "accepted_rep_min": float(np.min(rep_acc)), "accepted_rep_max": float(np.max(rep_acc)),
            "folds": folds, "repeats": repeats, "seed": int(seed)}
