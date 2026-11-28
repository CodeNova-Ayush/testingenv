"""Permutation-aware masked attention encoder for visible entities (`models/entity_encoder.py`)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from doom_env import spaces as S

ENTITY_FEATURE_DIM = len(S.ENTITY_FEATURES)  # 5
NUM_ENTITY_TYPES = len(S.ENTITY_TYPES)  # 12


class EntityAttentionEncoder(nn.Module):
    """Encodes up to 32 visible entity slots with validity masking and safe empty-scene fallback.

    Uses masked self-attention followed by learned multi-head query pooling so
    representations are permutation-invariant across entity slots and strictly
    ignore zero-padded slots (`mask == 0`).
    """

    def __init__(
        self,
        *,
        feature_dim: int = ENTITY_FEATURE_DIM,
        num_entity_types: int = NUM_ENTITY_TYPES,
        type_dim: int = 16,
        token_dim: int = 64,
        num_heads: int = 4,
        output_dim: int = 96,
    ):
        super().__init__()
        self.num_entity_types = num_entity_types
        self.token_dim = token_dim
        self.num_heads = num_heads
        self.output_dim = output_dim

        self.type_emb = nn.Embedding(num_entity_types, type_dim, padding_idx=0)
        self.token_mlp = nn.Sequential(
            nn.Linear(feature_dim + type_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
        )

        # Lightweight single-layer masked self-attention (manual for full NaN safety on all-masked rows)
        self.q_proj = nn.Linear(token_dim, token_dim)
        self.k_proj = nn.Linear(token_dim, token_dim)
        self.v_proj = nn.Linear(token_dim, token_dim)
        self.attn_out = nn.Linear(token_dim, token_dim)
        self.attn_norm = nn.LayerNorm(token_dim)

        # Learned query pooling (PMA) over valid entities
        self.pool_query = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.pool_k = nn.Linear(token_dim, token_dim)
        self.pool_v = nn.Linear(token_dim, token_dim)

        # Explicit learned fallback vector when 0 entities are visible
        self.empty_scene_emb = nn.Parameter(torch.zeros(1, output_dim))

        self.out_proj = nn.Sequential(
            nn.Linear(token_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        entity_features: torch.Tensor,
        entity_type: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            entity_features: `(B, 32, 5)` normalized features.
            entity_type: `(B, 32)` int64 class IDs (`0` = pad).
            entity_mask: `(B, 32)` binary validity mask (`1` = valid, `0` = pad).
        Returns:
            float32 tensor `(B, output_dim)`.
        """
        bsz, n_slots, _ = entity_features.shape
        valid = entity_mask > 0.5  # (B, 32)
        has_any = valid.any(dim=1)  # (B,)

        etype = entity_type.long().clamp(0, self.num_entity_types - 1)
        etype = torch.where(valid, etype, torch.zeros_like(etype))
        e_in = torch.cat([entity_features * valid.unsqueeze(-1).float(), self.type_emb(etype)], dim=-1)
        tokens = self.token_mlp(e_in) * valid.unsqueeze(-1).float()  # (B, 32, token_dim)

        # Masked self-attention over valid entities; dummy slot 0 unmasked when row is empty to avoid softmax(-inf) NaN
        safe_key_valid = valid.clone()
        empty_rows = ~has_any
        if empty_rows.any():
            safe_key_valid[empty_rows, 0] = True

        h_dim = self.token_dim // self.num_heads
        q = self.q_proj(tokens).view(bsz, n_slots, self.num_heads, h_dim).transpose(1, 2)
        k = self.k_proj(tokens).view(bsz, n_slots, self.num_heads, h_dim).transpose(1, 2)
        v = self.v_proj(tokens).view(bsz, n_slots, self.num_heads, h_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(h_dim)  # (B, H, 32, 32)
        key_mask = safe_key_valid.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 32)
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_slots, self.token_dim)
        tokens = self.attn_norm(tokens + self.attn_out(ctx)) * valid.unsqueeze(-1).float()

        # Attention-pooled summary + masked max pool
        pq = self.pool_query.expand(bsz, -1, -1)  # (B, 1, token_dim)
        pk = self.pool_k(tokens)
        pv = self.pool_v(tokens)
        p_scores = torch.matmul(pq, pk.transpose(-2, -1)) / math.sqrt(self.token_dim)  # (B, 1, 32)
        p_scores = p_scores.masked_fill(~safe_key_valid.unsqueeze(1), -1e9)
        p_attn = torch.softmax(p_scores, dim=-1)
        pooled_attn = torch.matmul(p_attn, pv).squeeze(1)  # (B, token_dim)

        # Masked max pool (zero out empty rows via has_any)
        masked_for_max = tokens.masked_fill(~safe_key_valid.unsqueeze(-1), -1e9)
        pooled_max = masked_for_max.amax(dim=1)
        pooled_max = torch.where(has_any.unsqueeze(-1), pooled_max, torch.zeros_like(pooled_max))

        encoded = self.out_proj(torch.cat([pooled_attn, pooled_max], dim=-1))
        fallback = self.empty_scene_emb.expand(bsz, -1)
        return torch.where(has_any.unsqueeze(-1), encoded, fallback)
