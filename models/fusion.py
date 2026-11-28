"""Learned multimodal feature fusion (`models/fusion.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultimodalFusion(nn.Module):
    """Combines ray, entity, vitals, and optional visual embeddings with learned gating."""

    def __init__(
        self,
        *,
        ray_dim: int,
        entity_dim: int,
        vitals_dim: int,
        visual_dim: int = 0,
        proj_dim: int = 96,
        fusion_dim: int = 256,
    ):
        super().__init__()
        self.visual_dim = visual_dim
        self.proj_dim = proj_dim
        self.fusion_dim = fusion_dim

        self.ray_proj = nn.Sequential(nn.Linear(ray_dim, proj_dim), nn.LayerNorm(proj_dim), nn.SiLU())
        self.ent_proj = nn.Sequential(nn.Linear(entity_dim, proj_dim), nn.LayerNorm(proj_dim), nn.SiLU())
        self.vit_proj = nn.Sequential(nn.Linear(vitals_dim, proj_dim), nn.LayerNorm(proj_dim), nn.SiLU())
        self.vis_proj = (
            nn.Sequential(nn.Linear(visual_dim, proj_dim), nn.LayerNorm(proj_dim), nn.SiLU())
            if visual_dim > 0
            else None
        )

        n_modalities = 4 if visual_dim > 0 else 3
        total_in = proj_dim * n_modalities
        self.gate_net = nn.Sequential(
            nn.Linear(total_in, n_modalities),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Linear(total_in, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.SiLU(),
        )
        self.res_mlp = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.SiLU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.out_act = nn.SiLU()

    def forward(
        self,
        ray_emb: torch.Tensor,
        entity_emb: torch.Tensor,
        vitals_emb: torch.Tensor,
        visual_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [
            self.ray_proj(ray_emb),
            self.ent_proj(entity_emb),
            self.vit_proj(vitals_emb),
        ]
        if self.vis_proj is not None:
            if visual_emb is None:
                raise ValueError("MultimodalFusion configured with visual_dim > 0, got visual_emb=None")
            parts.append(self.vis_proj(visual_emb))

        concat = torch.cat(parts, dim=-1)  # (B, M * proj_dim)
        gates = self.gate_net(concat)  # (B, M)
        gated = torch.cat([p * gates[:, i : i + 1] for i, p in enumerate(parts)], dim=-1)

        h = self.mix(gated)
        return self.out_act(h + self.res_mlp(h))
