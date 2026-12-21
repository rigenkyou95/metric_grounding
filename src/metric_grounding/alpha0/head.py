"""alpha'-0 head and abstention head (plan ``docs/alpha/alpha0_plan.md`` v2.1, Sections 1.2, 2.2, 2.3).

Head: branch A (frozen MapAnything patch tokens, 1536 -> d, plus patch geometry; learnable queries with
cross-attention layers and one query self-attention layer) and branch B (high-resolution corridor summary MLP) are
fused into two quantiles of log d*_c, q50 (tau = 0.5) and q10 (tau = 0.1), and 74 occupancy logits.
u = softplus(q50 - q10) + eps; log d_safe(lambda) = min(log d_max, q50 - lambda u).
Abstention head r_hat: MLP on model-invariant inputs only (q50, q10, u, occupancy probabilities, branch B, corridor
mean-pooled frozen tokens through its own linear layer); never on the main head's hidden vectors (v2.1).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def pinball_terms(pred: torch.Tensor, y: torch.Tensor, tau: float) -> torch.Tensor:
    """Per-element pinball loss of the tau-quantile."""
    e = y - pred
    return torch.maximum(tau * e, (tau - 1.0) * e)


def pinball(pred: torch.Tensor, y: torch.Tensor, tau: float, w: Optional[torch.Tensor] = None) -> torch.Tensor:
    loss = pinball_terms(pred, y, tau)
    if w is None:
        return loss.mean()
    return (loss * w).sum() / w.sum().clamp_min(1e-12)


def u_from_quantiles(q50: torch.Tensor, q10: torch.Tensor, eps: float) -> torch.Tensor:
    return F.softplus(q50 - q10) + eps


class CrossBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, q, kv, mask=None):
        a, _ = self.att(self.n1(q), kv, kv, key_padding_mask=mask, need_weights=False)
        q = q + a
        return q + self.ff(self.n2(q))


class Alpha0Head(nn.Module):
    def __init__(self, token_dim: int, tokgeo_dim: int, b_dim: int, n_bins: int, d: int = 256, queries: int = 6,
                 cross_layers: int = 2, heads: int = 8, b_hidden: int = 256, fusion_hidden: int = 512,
                 dropout: float = 0.1, eps_u: float = 0.01, use_a: bool = True, use_b: bool = True):
        super().__init__()
        self.use_a, self.use_b, self.eps_u = use_a, use_b, eps_u
        fused = 0
        if use_a:
            self.tok = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, d))
            self.geo = nn.Sequential(nn.Linear(tokgeo_dim, d), nn.GELU(), nn.Linear(d, d))
            self.queries = nn.Parameter(torch.randn(queries, d) * 0.02)
            self.cross = nn.ModuleList([CrossBlock(d, heads, dropout) for _ in range(cross_layers)])
            self.self_att = CrossBlock(d, heads, dropout)
            fused += queries * d
        if use_b:
            self.bnet = nn.Sequential(nn.LayerNorm(b_dim), nn.Linear(b_dim, b_hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(b_hidden, b_hidden), nn.GELU())
            fused += b_hidden
        if fused == 0:
            raise ValueError("at least one branch")
        self.fuse = nn.Sequential(nn.Linear(fused, fusion_hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(fusion_hidden, fusion_hidden), nn.GELU())
        self.out_q = nn.Linear(fusion_hidden, 2)
        self.out_occ = nn.Linear(fusion_hidden, n_bins)

    def forward(self, tokens: Optional[torch.Tensor], tokgeo: Optional[torch.Tensor],
                b: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """tokens (B, N, C), tokgeo (B, N, G), b (B, D)."""
        parts = []
        if self.use_a:
            kv = self.tok(tokens) + self.geo(tokgeo)
            q = self.queries.unsqueeze(0).expand(kv.shape[0], -1, -1)
            for blk in self.cross:
                q = blk(q, kv)
            q = self.self_att(q, q)
            parts.append(q.flatten(1))
        if self.use_b:
            parts.append(self.bnet(b))
        h = self.fuse(torch.cat(parts, dim=1))
        qq = self.out_q(h)
        q50, q10 = qq[:, 0], qq[:, 1]
        return {"q50": q50, "q10": q10, "u": u_from_quantiles(q50, q10, self.eps_u), "occ_logit": self.out_occ(h)}


class AbstentionHead(nn.Module):
    """r_hat logit from (q50, q10, u, occupancy probabilities, branch B, pooled frozen tokens)."""

    def __init__(self, n_bins: int, b_dim: int, token_dim: int, tok_proj: int = 128, hidden: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.tok = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, tok_proj))
        self.net = nn.Sequential(nn.LayerNorm(3 + n_bins + b_dim + tok_proj), nn.Linear(3 + n_bins + b_dim + tok_proj, hidden),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, q50, q10, u, occ_prob, b, pooled_tok):
        x = torch.cat([q50[:, None], q10[:, None], u[:, None], occ_prob, b, self.tok(pooled_tok)], dim=1)
        return self.net(x)[:, 0]


def pooled_tokens(tokens: torch.Tensor, tokgeo: torch.Tensor, in_cor_idx: int, road_idx: int) -> torch.Tensor:
    """Mean of the frozen tokens over the lane region (weights = corridor + road-in-lane share per patch);
    uniform mean when the region is empty."""
    w = (tokgeo[..., in_cor_idx] + tokgeo[..., road_idx]).clamp_min(0)
    s = w.sum(dim=1, keepdim=True)
    w = torch.where(s > 0, w / s.clamp_min(1e-12), torch.full_like(w, 1.0 / w.shape[1]))
    return (tokens * w.unsqueeze(-1)).sum(dim=1)
