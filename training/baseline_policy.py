"""Temporary Developer 2 baseline policy for environment & pipeline testing.

NOTE ON OWNERSHIP:
  Developer 1 independently owns the final AI architecture (`models/` and
  `algorithms/`). This compact baseline module exists strictly so Developer 2
  can run end-to-end environment, curriculum, checkpointing, evaluation, and
  `validate.py` smoke tests before Developer 1's modules are merged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from environments.interfaces import PolicyOutput
from environments.observation_utils import (
    ENTITY_FEATURE_DIM,
    MAX_ENTITIES,
    NUM_ENTITY_TYPES,
    NUM_RAY_HIT_TYPES,
    NUM_RAYS,
    VITALS_DIM,
    preprocess_observation,
)


@dataclass
class BaselineConfig:
    ray_embed_dim: int = 16
    entity_embed_dim: int = 16
    hidden_dim: int = 128
    num_actions: int = 9


def obs_batch_to_tensors(
    obs_list_or_batch: dict[str, Any],
    device: torch.device | str,
    *,
    batched: bool = True,
) -> dict[str, torch.Tensor]:
    """Convert raw `doom_env` obs (single dict or batched dict) into preprocessed PyTorch tensors."""
    if not batched:
        proc = preprocess_observation(obs_list_or_batch, include_pixels=False)
        return {
            k: torch.as_tensor(v, device=device).unsqueeze(0)
            for k, v in proc.items()
        }

    n = obs_list_or_batch["vitals"].shape[0]
    items = []
    for i in range(n):
        single = {
            "rgb": obs_list_or_batch["rgb"][i],
            "depth": obs_list_or_batch["depth"][i],
            "vitals": obs_list_or_batch["vitals"][i],
            "rays": {
                "distance": obs_list_or_batch["rays"]["distance"][i],
                "hit_type": obs_list_or_batch["rays"]["hit_type"][i],
            },
            "visible_entities": {
                "features": obs_list_or_batch["visible_entities"]["features"][i],
                "entity_type": obs_list_or_batch["visible_entities"]["entity_type"][i],
                "mask": obs_list_or_batch["visible_entities"]["mask"][i],
            },
        }
        items.append(preprocess_observation(single, include_pixels=False))

    keys = items[0].keys()
    return {
        k: torch.as_tensor(np.stack([it[k] for it in items], axis=0), device=device)
        for k in keys
    }


class BaselineRecurrentPolicy(nn.Module):
    """Lightweight GRU Actor-Critic baseline for Developer 2 smoke & integration tests."""

    def __init__(self, config: BaselineConfig | None = None):
        super().__init__()
        self.cfg = config or BaselineConfig()
        h = self.cfg.hidden_dim

        self.ray_type_emb = nn.Embedding(NUM_RAY_HIT_TYPES, 8)
        self.ray_net = nn.Sequential(
            nn.Conv1d(1 + 8, 24, kernel_size=5, padding=2, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(32 * 4, 64),
            nn.ReLU(),
        )

        self.ent_type_emb = nn.Embedding(NUM_ENTITY_TYPES, 8)
        self.ent_mlp = nn.Sequential(
            nn.Linear(ENTITY_FEATURE_DIM + 8, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        self.vitals_mlp = nn.Sequential(
            nn.Linear(VITALS_DIM, 32),
            nn.ReLU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(64 + 32 + 32, h),
            nn.ReLU(),
        )
        self.gru = nn.GRU(h, h, batch_first=False)
        self.actor = nn.Linear(h, self.cfg.num_actions)
        self.critic = nn.Linear(h, 1)

    def initial_state(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.cfg.hidden_dim, dtype=torch.float32, device=device)

    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        # Rays: (B, 64) -> (B, 9, 64)
        r_dist = obs["ray_distance"].unsqueeze(1)  # (B, 1, 64)
        r_type = self.ray_type_emb(obs["ray_hit_type"]).permute(0, 2, 1)  # (B, 8, 64)
        r_feat = self.ray_net(torch.cat([r_dist, r_type], dim=1))

        # Entities: masked mean + max pooling over (B, 32, ...)
        e_type = self.ent_type_emb(obs["entity_type"])  # (B, 32, 8)
        e_in = torch.cat([obs["entity_features"], e_type], dim=-1)
        e_emb = self.ent_mlp(e_in)  # (B, 32, 32)
        mask = obs["entity_mask"].unsqueeze(-1)  # (B, 32, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        e_feat = (e_emb * mask).sum(dim=1) / denom

        # Vitals
        v_feat = self.vitals_mlp(obs["vitals"])
        return self.fusion(torch.cat([r_feat, e_feat, v_feat], dim=-1))

    def forward_step(
        self,
        obs: dict[str, torch.Tensor],
        state: torch.Tensor | None,
        done_mask: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> PolicyOutput:
        b = obs["vitals"].shape[0]
        if state is None:
            state = self.initial_state(b, obs["vitals"].device)
        if done_mask is not None:
            keep = (1.0 - done_mask.float()).view(1, b, 1)
            state = state * keep

        x = self.encode(obs).unsqueeze(0)  # (1, B, H)
        out, next_state = self.gru(x, state)
        feat = out.squeeze(0)  # (B, H)
        logits = torch.nan_to_num(self.actor(feat), nan=0.0, posinf=10.0, neginf=-10.0)
        value = self.critic(feat).squeeze(-1)

        dist = torch.distributions.Bernoulli(logits=logits)
        if action is None:
            if deterministic:
                act = (logits > 0.0).to(torch.int8)
            else:
                act = dist.sample().to(torch.int8)
        else:
            act = action

        log_prob = dist.log_prob(act.float()).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return PolicyOutput(
            action=act,
            log_prob=log_prob,
            entropy=entropy,
            value=value,
            next_state=next_state,
            logits=logits,
        )

    def get_value(
        self,
        obs: dict[str, torch.Tensor],
        state: torch.Tensor | None,
        done_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.forward_step(obs, state, done_mask=done_mask, deterministic=True)
        return out.value
