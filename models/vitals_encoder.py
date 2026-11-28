"""Structured encoder for the 17-dimensional player vitals vector (`models/vitals_encoder.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn
from doom_env import spaces as S

VITALS_DIM = len(S.VITALS_FIELDS)  # 17


class VitalsEncoder(nn.Module):
    """Encodes player vitals while respecting continuous vs categorical vs binary fields.

    Layout (`doom_env.spaces.VITALS_INDEX`):
      - `[0:2]`: health, armor (continuous)
      - `[2]`: selected_weapon slot `0..7` (categorical -> Embedding)
      - `[3:8]`: selected_weapon_ammo + 4 ammo pools (continuous)
      - `[8:14]`: 6 binary keycard/skull flags
      - `[14:17]`: ego velocities (vel_forward, vel_right, vel_up)
    """

    def __init__(self, *, weapon_emb_dim: int = 8, output_dim: int = 64):
        super().__init__()
        self.output_dim = output_dim
        self.weapon_emb = nn.Embedding(8, weapon_emb_dim)
        # 2 (hp/armor) + 5 (ammo) + 6 (keys) + 3 (vel) = 16 numeric + weapon_emb_dim
        in_dim = 16 + weapon_emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )

    def forward(self, vitals: torch.Tensor) -> torch.Tensor:
        """Args:
            vitals: `(B, 17)` normalized vitals tensor (where `vitals[:, 2]` is `weapon_slot / 7.0`).
        Returns:
            float32 tensor `(B, output_dim)`.
        """
        weapon_idx = torch.round(vitals[:, 2] * 7.0).long().clamp(0, 7)
        w_emb = self.weapon_emb(weapon_idx)
        numeric = torch.cat([vitals[:, 0:2], vitals[:, 3:17]], dim=-1)  # (B, 16)
        return self.mlp(torch.cat([numeric, w_emb], dim=-1))
