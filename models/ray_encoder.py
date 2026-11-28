"""Circular 360-degree ego-centric raycast encoder (`models/ray_encoder.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn
from doom_env import spaces as S

NUM_RAYS = S.NUM_RAYS  # 64
NUM_RAY_HIT_TYPES = len(S.RAY_HIT_TYPES)  # 6


class _CircularResBlock(nn.Module):
    """Residual 1D convolution block with circular padding preserving 0/360-deg wrap."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, padding_mode="circular")
        self.norm1 = nn.GroupNorm(4, channels)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, padding_mode="circular")
        self.norm2 = nn.GroupNorm(4, channels)
        self.act2 = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act2(h + residual)


class CircularRayEncoder(nn.Module):
    """Encodes 64 ordered 360-deg raycasts (distance + categorical hit_type) into a fixed vector.

    Preserves exact angular ordering (index 0 straight ahead, counter-clockwise)
    and extracts both directional quadrant pools and global geometric context.
    """

    def __init__(
        self,
        *,
        num_hit_types: int = NUM_RAY_HIT_TYPES,
        dist_dim: int = 16,
        type_dim: int = 16,
        conv_channels: int = 48,
        output_dim: int = 128,
    ):
        super().__init__()
        self.num_hit_types = num_hit_types
        self.output_dim = output_dim

        self.dist_proj = nn.Sequential(
            nn.Linear(1, dist_dim),
            nn.SiLU(),
        )
        self.hit_emb = nn.Embedding(num_hit_types, type_dim)

        self.stem = nn.Sequential(
            nn.Conv1d(dist_dim + type_dim, conv_channels, kernel_size=5, padding=2, padding_mode="circular"),
            nn.GroupNorm(4, conv_channels),
            nn.SiLU(),
        )
        self.res1 = _CircularResBlock(conv_channels, kernel_size=5)
        self.res2 = _CircularResBlock(conv_channels, kernel_size=3)

        # Downsample 64 angular bins -> 8 coarse sectors (45-deg each) + global mean/max
        self.sector_pool = nn.AdaptiveAvgPool1d(8)
        pooled_dim = conv_channels * 8 + conv_channels * 2
        self.out_proj = nn.Sequential(
            nn.Linear(pooled_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )

    def forward(self, ray_distance: torch.Tensor, ray_hit_type: torch.Tensor) -> torch.Tensor:
        """Args:
            ray_distance: float32 tensor `(B, 64)` in `[0, 1]`.
            ray_hit_type: int64 tensor `(B, 64)` in `[0, num_hit_types - 1]`.
        Returns:
            float32 tensor `(B, output_dim)`.
        """
        hit_idx = ray_hit_type.long().clamp(0, self.num_hit_types - 1)
        d_tok = self.dist_proj(ray_distance.unsqueeze(-1))  # (B, 64, dist_dim)
        h_tok = self.hit_emb(hit_idx)  # (B, 64, type_dim)

        tokens = torch.cat([d_tok, h_tok], dim=-1).permute(0, 2, 1)  # (B, D, 64)
        feat = self.res2(self.res1(self.stem(tokens)))  # (B, C, 64)

        sectors = self.sector_pool(feat).flatten(1)  # (B, 8*C)
        g_mean = feat.mean(dim=-1)  # (B, C)
        g_max = feat.amax(dim=-1)  # (B, C)
        return self.out_proj(torch.cat([sectors, g_mean, g_max], dim=-1))
