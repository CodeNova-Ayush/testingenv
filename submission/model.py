"""Lightweight inference-only model & observation preprocessor for `submission/agent.py`.

Zero training dependencies: imports only stdlib, `numpy`, `torch`, and `doom_env.spaces`.
Supports both:
  1. Developer 1's final model (if `models.actor_critic` + `submission/weights/model.pt` exist).
  2. Developer 2's compact recurrent baseline (`submission/weights/baseline_model.pt`),
     sharing the exact architecture and observation preprocessing used in `training/`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from doom_env import spaces as S

NUM_RAY_HIT_TYPES = len(S.RAY_HIT_TYPES)
NUM_ENTITY_TYPES = len(S.ENTITY_TYPES)
ENTITY_FEATURE_DIM = len(S.ENTITY_FEATURES)
VITALS_DIM = len(S.VITALS_FIELDS)


def preprocess_obs_for_inference(obs: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Identical deterministic preprocessing to `environments.observation_utils.preprocess_observation`."""
    ray_dist = np.nan_to_num(np.asarray(obs["rays"]["distance"], dtype=np.float32), nan=1.0, posinf=1.0, neginf=0.0)
    ray_dist = np.clip(ray_dist, 0.0, 1.0)
    ray_hit = np.clip(np.asarray(obs["rays"]["hit_type"], dtype=np.int64), 0, NUM_RAY_HIT_TYPES - 1)

    ent_mask = (np.asarray(obs["visible_entities"]["mask"], dtype=np.float32) > 0.5).astype(np.float32)
    ent_type = np.clip(np.asarray(obs["visible_entities"]["entity_type"], dtype=np.int64), 0, NUM_ENTITY_TYPES - 1)
    ent_type = np.where(ent_mask > 0.5, ent_type, 0)

    raw_ent_feat = np.nan_to_num(
        np.asarray(obs["visible_entities"]["features"], dtype=np.float32),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )
    ent_feat = raw_ent_feat.copy()
    ent_feat[:, 0] = np.clip(ent_feat[:, 0], 0.0, 4.0)
    ent_feat[:, 1:3] = np.clip(ent_feat[:, 1:3], -1.0, 1.0)
    ent_feat[:, 3:5] = np.clip(ent_feat[:, 3:5] / 20.0, -5.0, 5.0)
    ent_feat *= ent_mask[:, None]

    raw_vitals = np.nan_to_num(np.asarray(obs["vitals"], dtype=np.float32), nan=0.0, posinf=200.0, neginf=-200.0)
    vitals = np.empty(VITALS_DIM, dtype=np.float32)
    vitals[0] = np.clip(raw_vitals[0] / 100.0, 0.0, 2.0)
    vitals[1] = np.clip(raw_vitals[1] / 100.0, 0.0, 2.0)
    vitals[2] = np.clip(raw_vitals[2] / 7.0, 0.0, 1.5)
    vitals[3] = np.clip(raw_vitals[3] / 100.0, 0.0, 6.0)
    vitals[4:8] = np.clip(raw_vitals[4:8] / 100.0, 0.0, 6.0)
    vitals[8:14] = np.clip(raw_vitals[8:14], 0.0, 1.0)
    vitals[14:17] = np.clip(raw_vitals[14:17] / 20.0, -5.0, 5.0)

    out: dict[str, torch.Tensor] = {
        "ray_distance": torch.as_tensor(ray_dist, device=device).unsqueeze(0),
        "ray_hit_type": torch.as_tensor(ray_hit, device=device).unsqueeze(0),
        "entity_features": torch.as_tensor(ent_feat, device=device).unsqueeze(0),
        "entity_type": torch.as_tensor(ent_type, device=device).unsqueeze(0),
        "entity_mask": torch.as_tensor(ent_mask, device=device).unsqueeze(0),
        "vitals": torch.as_tensor(vitals, device=device).unsqueeze(0),
    }
    if "rgb" in obs and obs["rgb"] is not None:
        rgb = np.asarray(obs["rgb"], dtype=np.uint8)
        if rgb.ndim == 3:
            rgb_chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0)
            out["rgb"] = torch.as_tensor(rgb_chw, device=device).unsqueeze(0)
    if "depth" in obs and obs["depth"] is not None:
        depth = np.asarray(obs["depth"], dtype=np.uint8)
        if depth.ndim == 2:
            depth_chw = np.ascontiguousarray(depth[None, :, :].astype(np.float32) / 255.0)
            out["depth"] = torch.as_tensor(depth_chw, device=device).unsqueeze(0)
    return out


class InferenceRecurrentPolicy(nn.Module):
    """Compact recurrent spatial policy matching `training.baseline_policy.BaselineRecurrentPolicy`."""

    def __init__(self, hidden_dim: int = 128, num_actions: int = 9):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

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
            nn.Linear(64 + 32 + 32, hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def step_logits(
        self,
        obs_t: dict[str, torch.Tensor],
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_dist = obs_t["ray_distance"].unsqueeze(1)
        r_type = self.ray_type_emb(obs_t["ray_hit_type"]).permute(0, 2, 1)
        r_feat = self.ray_net(torch.cat([r_dist, r_type], dim=1))

        e_type = self.ent_type_emb(obs_t["entity_type"])
        e_emb = self.ent_mlp(torch.cat([obs_t["entity_features"], e_type], dim=-1))
        mask = obs_t["entity_mask"].unsqueeze(-1)
        e_feat = (e_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        v_feat = self.vitals_mlp(obs_t["vitals"])
        fused = self.fusion(torch.cat([r_feat, e_feat, v_feat], dim=-1)).unsqueeze(0)
        out, next_state = self.gru(fused, state)
        logits = torch.nan_to_num(self.actor(out.squeeze(0)), nan=0.0, posinf=10.0, neginf=-10.0)
        return logits, next_state


def load_inference_policy(
    weights_dir: Path,
    device: torch.device,
    num_actions: int = 9,
    explicit_weights: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load trained weights from `weights_dir` onto `device`.

    Resolution order:
      1. `explicit_weights` if provided.
      2. `weights_dir / "model.pt"` (Developer 1 primary weights).
      3. `weights_dir / "baseline_model.pt"` (Developer 2 smoke-trained weights).
    """
    candidates: list[Path] = []
    if explicit_weights is not None:
        candidates.append(Path(explicit_weights))
    else:
        candidates.extend([weights_dir / "model.pt", weights_dir / "baseline_model.pt"])

    weight_file = next((p for p in candidates if p.is_file()), None)
    if weight_file is None:
        raise FileNotFoundError(
            f"No model weights found in {weights_dir} (checked {[str(c) for c in candidates]})"
        )

    try:
        bundle = torch.load(weight_file, map_location=device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model weights from {weight_file}: {exc}") from exc
    if not isinstance(bundle, dict):
        raise RuntimeError(f"Invalid weight bundle format in {weight_file}: expected dict")
    meta = bundle.get("metadata", {})
    state_dict = bundle.get("model_state", bundle)
    if not isinstance(state_dict, dict) or not state_dict:
        raise RuntimeError(f"Empty or invalid state_dict in {weight_file}")
    arch = meta.get("architecture", "dev2_baseline_gru")

    if arch == "doom_mind_discrete_sac_v1":
        try:
            sac_mod = importlib.import_module("models.sac_networks")
            if hasattr(sac_mod, "build_inference_model"):
                model = sac_mod.build_inference_model(meta, state_dict, device)
                model.eval()
                return model, meta
        except ImportError:
            pass
    elif arch != "dev2_baseline_gru":
        try:
            ac_mod = importlib.import_module("models.actor_critic")
            if hasattr(ac_mod, "build_inference_model"):
                model = ac_mod.build_inference_model(meta, state_dict, device)
                model.eval()
                return model, meta
        except ImportError:
            pass

    hidden_dim = int(meta.get("hidden_dim", 128))
    model = InferenceRecurrentPolicy(hidden_dim=hidden_dim, num_actions=num_actions).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, meta
