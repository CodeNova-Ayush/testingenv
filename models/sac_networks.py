"""Discrete Multi-Binary SAC neural architectures (`models/sac_networks.py`).

Uses the exact same ego-centric sensory encoders (`CircularRayEncoder`,
`EntityAttentionEncoder`, `VitalsEncoder`, `VisualEncoder`, `MultimodalFusion`,
and `SpatialMemoryCore`) over the coherent 216-action subset of `MultiBinary(9)`
(eliminating physically self-canceling axis pairs like `FORWARD+BACKWARD` or
`TURN_LEFT+TURN_RIGHT` while preserving full joint correlations across movement,
strafing, turning, attacking, using doors, and weapon switching).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from doom_env import spaces as S

from environments.interfaces import PolicyOutput
from models.actor_critic import _ortho_init
from models.entity_encoder import EntityAttentionEncoder
from models.fusion import MultimodalFusion
from models.observation_preprocessor import ObservationPreprocessor
from models.ray_encoder import CircularRayEncoder
from models.spatial_memory import SpatialMemoryCore, SpatialMemoryState
from models.visual_encoder import VisualEncoder
from models.vitals_encoder import VitalsEncoder

SAC_ARCHITECTURE_NAME = "doom_mind_discrete_sac_v1"
SAC_ARCHITECTURE_VERSION = "1.0.0"

# 3 (idle/fwd/back) * 3 (idle/left/right) * 3 (idle/turnL/turnR) * 2 (atk) * 2 (use) * 2 (wpn) = 216
NUM_COHERENT_ACTIONS = 216


def build_coherent_action_table() -> torch.Tensor:
    """Return `(216, 9) int8` tensor mapping discrete action IDs to valid `MultiBinary(9)` arrays."""
    rows = []
    for fb in (0, 1, 2):  # 0=none, 1=MOVE_FORWARD, 2=MOVE_BACKWARD
        for lr in (0, 1, 2):  # 0=none, 1=MOVE_LEFT, 2=MOVE_RIGHT
            for turn in (0, 1, 2):  # 0=none, 1=TURN_LEFT, 2=TURN_RIGHT
                for atk in (0, 1):
                    for use in (0, 1):
                        for wpn in (0, 1):
                            vec = [
                                1 if fb == 1 else 0,
                                1 if fb == 2 else 0,
                                1 if lr == 1 else 0,
                                1 if lr == 2 else 0,
                                1 if turn == 1 else 0,
                                1 if turn == 2 else 0,
                                atk,
                                use,
                                wpn,
                            ]
                            rows.append(vec)
    return torch.tensor(rows, dtype=torch.int8)


def multi_binary_to_coherent_index(actions: torch.Tensor) -> torch.Tensor:
    """Map valid `(..., 9)` MultiBinary actions to coherent index `[0, 215]`."""
    b0, b1 = actions[..., 0] > 0, actions[..., 1] > 0
    fb = torch.where(b0 & ~b1, 1, torch.where(b1 & ~b0, 2, 0))
    b2, b3 = actions[..., 2] > 0, actions[..., 3] > 0
    lr = torch.where(b2 & ~b3, 1, torch.where(b3 & ~b2, 2, 0))
    b4, b5 = actions[..., 4] > 0, actions[..., 5] > 0
    turn = torch.where(b4 & ~b5, 1, torch.where(b5 & ~b4, 2, 0))
    atk = (actions[..., 6] > 0).long()
    use = (actions[..., 7] > 0).long()
    wpn = (actions[..., 8] > 0).long()
    return fb * 72 + lr * 24 + turn * 8 + atk * 4 + use * 2 + wpn


@dataclass
class SACModelConfig:
    ray_dim: int = 96
    entity_dim: int = 80
    vitals_dim: int = 48
    visual_dim: int = 64
    fusion_dim: int = 160
    hidden_dim: int = 160
    use_gru: bool = True
    use_episodic_memory: bool = False
    memory_slots: int = 16
    use_rgb: bool = False
    use_depth: bool = False
    num_actions: int = len(S.BUTTONS)  # 9
    num_discrete_actions: int = NUM_COHERENT_ACTIONS  # 216


class _SensoryRecurrentBackbone(nn.Module):
    """Shared encoder + fusion + recurrent spatial memory trunk for SAC actor or Q-head."""

    def __init__(self, cfg: SACModelConfig):
        super().__init__()
        self.cfg = cfg
        self.ray_encoder = CircularRayEncoder(output_dim=cfg.ray_dim)
        self.entity_encoder = EntityAttentionEncoder(output_dim=cfg.entity_dim)
        self.vitals_encoder = VitalsEncoder(output_dim=cfg.vitals_dim)
        self.visual_encoder = VisualEncoder(
            use_rgb=cfg.use_rgb,
            use_depth=cfg.use_depth,
            output_dim=cfg.visual_dim,
        )
        self.fusion = MultimodalFusion(
            ray_dim=cfg.ray_dim,
            entity_dim=cfg.entity_dim,
            vitals_dim=cfg.vitals_dim,
            visual_dim=self.visual_encoder.output_dim,
            fusion_dim=cfg.fusion_dim,
        )
        self.memory = SpatialMemoryCore(
            input_dim=cfg.fusion_dim,
            hidden_dim=cfg.hidden_dim,
            use_gru=cfg.use_gru,
            use_episodic_memory=cfg.use_episodic_memory,
            memory_slots=cfg.memory_slots,
        )

    def encode_obs(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        r_emb = self.ray_encoder(obs["ray_distance"], obs["ray_hit_type"])
        e_emb = self.entity_encoder(obs["entity_features"], obs["entity_type"], obs["entity_mask"])
        v_emb = self.vitals_encoder(obs["vitals"])
        vis_emb = self.visual_encoder(obs.get("rgb"), obs.get("depth"))
        return self.fusion(r_emb, e_emb, v_emb, vis_emb)

    def forward_step(
        self,
        obs_t: dict[str, torch.Tensor],
        state: SpatialMemoryState | None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, SpatialMemoryState]:
        fused = self.encode_obs(obs_t)
        return self.memory.forward_step(fused, state, done_mask=done_mask)

    def forward_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        init_state: SpatialMemoryState | None,
        done_seq: torch.Tensor | None,
    ) -> tuple[torch.Tensor, SpatialMemoryState]:
        t_len, bsz = obs_seq["vitals"].shape[:2]
        flat_obs = {k: v.reshape(t_len * bsz, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_fused = self.encode_obs(flat_obs)
        fused_seq = flat_fused.view(t_len, bsz, self.cfg.fusion_dim)
        return self.memory.forward_sequence(fused_seq, init_state, done_seq=done_seq)


class DiscreteSACActor(nn.Module):
    """Recurrent Joint-Discrete SAC actor outputting exact 216-way Categorical over MultiBinary(9)."""

    def __init__(self, config: SACModelConfig | None = None):
        super().__init__()
        self.cfg = config or SACModelConfig()
        self.preprocessor = ObservationPreprocessor(
            include_rgb=self.cfg.use_rgb,
            include_depth=self.cfg.use_depth,
        )
        self.backbone = _SensoryRecurrentBackbone(self.cfg)
        self.policy_head = nn.Linear(self.cfg.hidden_dim, self.cfg.num_discrete_actions)
        self.register_buffer("action_table", build_coherent_action_table(), persistent=False)

        _ortho_init(self, gain=float(np.sqrt(2.0)))
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def initial_state(self, batch_size: int, device: torch.device | str) -> torch.Tensor | SpatialMemoryState:
        state = self.backbone.memory.initial_state(batch_size, device)
        if not self.cfg.use_episodic_memory:
            return state.gru_hidden
        return state

    def _wrap_state(self, state: torch.Tensor | SpatialMemoryState | None) -> SpatialMemoryState | None:
        if state is None or isinstance(state, SpatialMemoryState):
            return state
        return SpatialMemoryState(gru_hidden=state)

    def _unwrap_state(self, state: SpatialMemoryState) -> torch.Tensor | SpatialMemoryState:
        if not self.cfg.use_episodic_memory:
            return state.gru_hidden
        return state

    def forward_logits_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        init_state: torch.Tensor | SpatialMemoryState | None,
        done_seq: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | SpatialMemoryState]:
        mem_seq, next_state = self.backbone.forward_sequence(obs_seq, self._wrap_state(init_state), done_seq)
        logits = torch.nan_to_num(self.policy_head(mem_seq), nan=0.0, posinf=15.0, neginf=-15.0)
        return logits, self._unwrap_state(next_state)

    def forward_step(
        self,
        obs: dict[str, Any],
        state: torch.Tensor | SpatialMemoryState | None,
        done_mask: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> PolicyOutput:
        obs_t = self.preprocessor.to_tensors(obs, self.device, batched=False)
        mem_out, next_state = self.backbone.forward_step(obs_t, self._wrap_state(state), done_mask=done_mask)
        logits = torch.nan_to_num(self.policy_head(mem_out), nan=0.0, posinf=15.0, neginf=-15.0)

        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            idx = logits.argmax(dim=-1) if deterministic else dist.sample()
            act = self.action_table[idx]
        else:
            act = action
            idx = multi_binary_to_coherent_index(act)

        log_prob = dist.log_prob(idx)
        entropy = dist.entropy()
        return PolicyOutput(
            action=act,
            log_prob=log_prob,
            entropy=entropy,
            value=torch.zeros_like(log_prob),
            next_state=self._unwrap_state(next_state),
            logits=logits,
        )

    def get_value(
        self,
        obs: dict[str, Any],
        state: torch.Tensor | SpatialMemoryState | None,
        done_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_step(obs, state, done_mask=done_mask, deterministic=True).value

    def step_action(
        self,
        obs_t: dict[str, torch.Tensor],
        state: torch.Tensor | SpatialMemoryState | None,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | SpatialMemoryState]:
        """Fast single-step inference entry point for `submission/agent.py`."""
        mem_out, next_state = self.backbone.forward_step(obs_t, self._wrap_state(state), done_mask=None)
        logits = torch.nan_to_num(self.policy_head(mem_out), nan=0.0, posinf=15.0, neginf=-15.0)
        if deterministic:
            idx = logits.argmax(dim=-1)
        else:
            idx = torch.distributions.Categorical(logits=logits).sample()
        return self.action_table[idx], self._unwrap_state(next_state)

    def export_metadata(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "architecture": SAC_ARCHITECTURE_NAME,
            "architecture_version": SAC_ARCHITECTURE_VERSION,
            "model_config": asdict(self.cfg),
            **(extra or {}),
        }


class DiscreteSACQNetwork(nn.Module):
    """Recurrent Q-network estimating Q(s_t, a) for all 216 coherent discrete joint actions."""

    def __init__(self, config: SACModelConfig | None = None):
        super().__init__()
        self.cfg = config or SACModelConfig()
        self.backbone = _SensoryRecurrentBackbone(self.cfg)
        self.q_head = nn.Sequential(
            nn.Linear(self.cfg.hidden_dim, self.cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden_dim, self.cfg.num_discrete_actions),
        )
        _ortho_init(self, gain=float(np.sqrt(2.0)))

    def initial_state(self, batch_size: int, device: torch.device | str) -> SpatialMemoryState:
        return self.backbone.memory.initial_state(batch_size, device)

    def forward_q_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        init_state: SpatialMemoryState | None,
        done_seq: torch.Tensor | None,
    ) -> tuple[torch.Tensor, SpatialMemoryState]:
        mem_seq, next_state = self.backbone.forward_sequence(obs_seq, init_state, done_seq)
        q_vals = self.q_head(mem_seq)
        return q_vals, next_state


def build_inference_model(
    metadata: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    device: torch.device | str,
) -> DiscreteSACActor:
    """Reconstruct and strictly load `DiscreteSACActor` for `submission/model.py`."""
    raw_cfg = metadata.get("model_config")
    if not isinstance(raw_cfg, dict):
        raise ValueError("Missing 'model_config' in weight bundle metadata for DiscreteSACActor")
    cfg = SACModelConfig(**raw_cfg)
    model = DiscreteSACActor(cfg).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model
