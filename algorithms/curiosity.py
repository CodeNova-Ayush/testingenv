"""Random Network Distillation (RND) intrinsic curiosity (`algorithms/curiosity.py`).

Uses ONLY permitted observation features (never `privileged_state`).
Target network is strictly frozen; predictor network learns online with
checkpointable running reward normalization, warmup, decay, and clipping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from doom_env import spaces as S

NUM_RAY_HIT_TYPES = len(S.RAY_HIT_TYPES)  # 6
NUM_ENTITY_TYPES = len(S.ENTITY_TYPES)  # 12
VITALS_DIM = len(S.VITALS_FIELDS)  # 17


@dataclass
class RNDConfig:
    enabled: bool = False
    coef: float = 0.01
    clip_value: float = 5.0
    warmup_steps: int = 256
    decay_steps: int = 0  # 0 = constant coef after warmup
    lr: float = 1e-4
    feature_dim: int = 64
    hidden_dim: int = 128

    def __post_init__(self) -> None:
        if self.coef < 0.0:
            raise ValueError(f"RND coef must be >= 0, got {self.coef}")
        if self.clip_value <= 0.0:
            raise ValueError(f"RND clip_value must be > 0, got {self.clip_value}")
        if self.warmup_steps < 0:
            raise ValueError(f"RND warmup_steps must be >= 0, got {self.warmup_steps}")


class RunningMeanStd:
    """Welford running mean/variance tracker with checkpoint serialization."""

    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x: torch.Tensor) -> None:
        arr = x.detach().float().reshape(-1)
        if arr.numel() == 0:
            return
        batch_mean = float(arr.mean().item())
        batch_var = float(arr.var(unbiased=False).item()) if arr.numel() > 1 else 0.0
        batch_count = float(arr.numel())

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = max(1e-8, m2 / tot_count)
        self.count = tot_count

    @property
    def std(self) -> float:
        return float(self.var**0.5)

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = float(state["count"])


def extract_rnd_features(obs_t: dict[str, torch.Tensor]) -> torch.Tensor:
    """Build compact permitted observation vector `(B, 64 + 6 + 12 + 17 = 99)` for RND."""
    r_dist = obs_t["ray_distance"]  # (B, 64)
    # Histogram of ray hit types (normalized by 64)
    hit_oh = F.one_hot(obs_t["ray_hit_type"].long().clamp(0, NUM_RAY_HIT_TYPES - 1), NUM_RAY_HIT_TYPES).float()
    hit_hist = hit_oh.mean(dim=1)  # (B, 6)

    # Masked visible entity class counts (normalized by 32)
    mask = obs_t["entity_mask"].unsqueeze(-1)
    ent_oh = F.one_hot(obs_t["entity_type"].long().clamp(0, NUM_ENTITY_TYPES - 1), NUM_ENTITY_TYPES).float()
    ent_hist = (ent_oh * mask).mean(dim=1)  # (B, 12)

    vitals = obs_t["vitals"]  # (B, 17)
    return torch.cat([r_dist, hit_hist, ent_hist, vitals], dim=-1)


class RNDCuriosity(nn.Module):
    """Random Network Distillation intrinsic novelty module."""

    INPUT_DIM = 64 + NUM_RAY_HIT_TYPES + NUM_ENTITY_TYPES + VITALS_DIM  # 99

    def __init__(self, config: RNDConfig | None = None):
        super().__init__()
        self.cfg = config or RNDConfig()

        h = self.cfg.hidden_dim
        f = self.cfg.feature_dim
        self.target = nn.Sequential(
            nn.Linear(self.INPUT_DIM, h),
            nn.LeakyReLU(),
            nn.Linear(h, f),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.predictor = nn.Sequential(
            nn.Linear(self.INPUT_DIM, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, f),
        )
        self.rms = RunningMeanStd()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=self.cfg.lr)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs_t: dict[str, torch.Tensor],
        *,
        global_step: int = 0,
    ) -> torch.Tensor:
        """Compute normalized, clipped intrinsic reward `(B,)` without updating predictor."""
        bsz = obs_t["vitals"].shape[0]
        if not self.cfg.enabled or self.cfg.coef <= 0.0:
            return torch.zeros(bsz, dtype=torch.float32, device=obs_t["vitals"].device)

        x = extract_rnd_features(obs_t)
        tgt = self.target(x)
        pred = self.predictor(x)
        raw_err = ((pred - tgt) ** 2).mean(dim=-1)  # (B,)

        self.rms.update(raw_err)
        if global_step < self.cfg.warmup_steps:
            return torch.zeros(bsz, dtype=torch.float32, device=x.device)

        normed = (raw_err / max(self.rms.std, 1e-4)).clamp(0.0, self.cfg.clip_value)
        scale = self.cfg.coef
        if self.cfg.decay_steps > 0:
            progress = min(1.0, max(0.0, float(global_step - self.cfg.warmup_steps) / float(self.cfg.decay_steps)))
            scale *= 1.0 - progress
        return torch.nan_to_num(normed * scale, nan=0.0, posinf=self.cfg.clip_value, neginf=0.0)

    def update_predictor(self, obs_batch: dict[str, torch.Tensor]) -> float:
        """Train predictor on `(N, ...)` observations; target remains strictly frozen."""
        if not self.cfg.enabled:
            return 0.0
        x = extract_rnd_features(obs_batch)
        with torch.no_grad():
            tgt = self.target(x)
        pred = self.predictor(x)
        loss = F.mse_loss(pred, tgt)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def export_state(self) -> dict[str, Any]:
        return {
            "predictor": self.predictor.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rms": self.rms.state_dict(),
        }

    def load_exported_state(self, state: dict[str, Any]) -> None:
        self.predictor.load_state_dict(state["predictor"])
        self.target.load_state_dict(state["target"])
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.rms.load_state_dict(state["rms"])
