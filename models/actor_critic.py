"""Custom multimodal recurrent Actor-Critic (`models/actor_critic.py`).

Implements `environments.interfaces.RecurrentPolicyProtocol` and exports
`build_inference_model(metadata, state_dict, device)` for `submission/model.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from doom_env import spaces as S

from environments.interfaces import PolicyOutput
from models.entity_encoder import EntityAttentionEncoder
from models.fusion import MultimodalFusion
from models.observation_preprocessor import ObservationPreprocessor
from models.ray_encoder import CircularRayEncoder
from models.spatial_memory import SpatialMemoryCore, SpatialMemoryState
from models.visual_encoder import VisualEncoder
from models.vitals_encoder import VitalsEncoder

ARCHITECTURE_NAME = "doom_mind_recurrent_v1"
ARCHITECTURE_VERSION = "1.0.0"


@dataclass
class ActorCriticConfig:
    ray_dim: int = 128
    entity_dim: int = 96
    vitals_dim: int = 64
    visual_dim: int = 64
    fusion_dim: int = 256
    hidden_dim: int = 256
    use_gru: bool = True
    use_episodic_memory: bool = False
    memory_slots: int = 16
    use_rgb: bool = False
    use_depth: bool = False
    num_actions: int = len(S.BUTTONS)  # 9
    action_mode: str = "bernoulli"  # "bernoulli" (9 logits) or "structured" (12 factored logits)

    def __post_init__(self) -> None:
        if self.action_mode not in ("bernoulli", "structured"):
            raise ValueError(f"Unknown action_mode {self.action_mode!r}; expected 'bernoulli' or 'structured'")


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GRU):
            for name, param in m.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param, gain=1.0)
                elif "bias" in name:
                    nn.init.zeros_(param)


class DoomMindActorCritic(nn.Module):
    """Ego-centric multimodal recurrent Actor-Critic policy for DOOM-MIND."""

    def __init__(self, config: ActorCriticConfig | None = None):
        super().__init__()
        self.cfg = config or ActorCriticConfig()
        self.preprocessor = ObservationPreprocessor(
            include_rgb=self.cfg.use_rgb,
            include_depth=self.cfg.use_depth,
        )

        self.ray_encoder = CircularRayEncoder(output_dim=self.cfg.ray_dim)
        self.entity_encoder = EntityAttentionEncoder(output_dim=self.cfg.entity_dim)
        self.vitals_encoder = VitalsEncoder(output_dim=self.cfg.vitals_dim)
        self.visual_encoder = VisualEncoder(
            use_rgb=self.cfg.use_rgb,
            use_depth=self.cfg.use_depth,
            output_dim=self.cfg.visual_dim,
        )
        self.fusion = MultimodalFusion(
            ray_dim=self.cfg.ray_dim,
            entity_dim=self.cfg.entity_dim,
            vitals_dim=self.cfg.vitals_dim,
            visual_dim=self.visual_encoder.output_dim,
            fusion_dim=self.cfg.fusion_dim,
        )
        self.memory = SpatialMemoryCore(
            input_dim=self.cfg.fusion_dim,
            hidden_dim=self.cfg.hidden_dim,
            use_gru=self.cfg.use_gru,
            use_episodic_memory=self.cfg.use_episodic_memory,
            memory_slots=self.cfg.memory_slots,
        )

        actor_out_dim = 12 if self.cfg.action_mode == "structured" else self.cfg.num_actions
        self.actor_head = nn.Linear(self.cfg.hidden_dim, actor_out_dim)
        self.critic_head = nn.Linear(self.cfg.hidden_dim, 1)

        # Stable orthogonal initialization
        _ortho_init(self, gain=float(np.sqrt(2.0)))
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        if self.cfg.action_mode == "structured":
            # Mild movement/interaction prior: mutually exclusive axes + avoid erratic weapon cycling
            with torch.no_grad():
                self.actor_head.bias.copy_(
                    torch.tensor([0.0, 0.7, -0.5, 0.3, -0.1, -0.1, 0.0, 0.0, 0.0, -0.6, -0.5, -2.5])
                )
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def initial_state(self, batch_size: int, device: torch.device | str) -> torch.Tensor | SpatialMemoryState:
        state = self.memory.initial_state(batch_size, device)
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

    def encode_observations(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode a batch `(B, ...)` of preprocessed tensors into `(B, fusion_dim)`."""
        r_emb = self.ray_encoder(obs["ray_distance"], obs["ray_hit_type"])
        e_emb = self.entity_encoder(obs["entity_features"], obs["entity_type"], obs["entity_mask"])
        v_emb = self.vitals_encoder(obs["vitals"])
        vis_emb = self.visual_encoder(obs.get("rgb"), obs.get("depth"))
        return self.fusion(r_emb, e_emb, v_emb, vis_emb)

    def _to_tensor_dict(self, obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        return self.preprocessor.to_tensors(obs, self.device, batched=False)

    def _evaluate_action_dist(
        self,
        logits: torch.Tensor,
        action: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(action (..., 9) int8, log_prob (...), entropy (...))` for Bernoulli or structured heads."""
        if self.cfg.action_mode == "bernoulli":
            dist = torch.distributions.Bernoulli(logits=logits)
            if action is None:
                act = (logits > 0.0).to(torch.int8) if deterministic else dist.sample().to(torch.int8)
            else:
                act = action
            log_prob = dist.log_prob(act.float()).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return act, log_prob, entropy

        fb_logits = logits[..., 0:3]
        lr_logits = logits[..., 3:6]
        turn_logits = logits[..., 6:9]
        trig_logits = logits[..., 9:12]

        fb_dist = torch.distributions.Categorical(logits=fb_logits)
        lr_dist = torch.distributions.Categorical(logits=lr_logits)
        turn_dist = torch.distributions.Categorical(logits=turn_logits)
        trig_dist = torch.distributions.Bernoulli(logits=trig_logits)

        if action is None:
            if deterministic:
                fb_idx = fb_logits.argmax(dim=-1)
                lr_idx = lr_logits.argmax(dim=-1)
                turn_idx = turn_logits.argmax(dim=-1)
                trig_act = (trig_logits > 0.0).to(torch.int8)
            else:
                fb_idx = fb_dist.sample()
                lr_idx = lr_dist.sample()
                turn_idx = turn_dist.sample()
                trig_act = trig_dist.sample().to(torch.int8)

            b0 = (fb_idx == 1).to(torch.int8)
            b1 = (fb_idx == 2).to(torch.int8)
            b2 = (lr_idx == 1).to(torch.int8)
            b3 = (lr_idx == 2).to(torch.int8)
            b4 = (turn_idx == 1).to(torch.int8)
            b5 = (turn_idx == 2).to(torch.int8)
            act = torch.stack([b0, b1, b2, b3, b4, b5, trig_act[..., 0], trig_act[..., 1], trig_act[..., 2]], dim=-1)
        else:
            act = action
            b0, b1 = act[..., 0] > 0, act[..., 1] > 0
            fb_idx = torch.where(b0 & ~b1, 1, torch.where(b1 & ~b0, 2, 0))
            b2, b3 = act[..., 2] > 0, act[..., 3] > 0
            lr_idx = torch.where(b2 & ~b3, 1, torch.where(b3 & ~b2, 2, 0))
            b4, b5 = act[..., 4] > 0, act[..., 5] > 0
            turn_idx = torch.where(b4 & ~b5, 1, torch.where(b5 & ~b4, 2, 0))
            trig_act = act[..., 6:9]

        log_prob = (
            fb_dist.log_prob(fb_idx)
            + lr_dist.log_prob(lr_idx)
            + turn_dist.log_prob(turn_idx)
            + trig_dist.log_prob(trig_act.float()).sum(dim=-1)
        )
        entropy = fb_dist.entropy() + lr_dist.entropy() + turn_dist.entropy() + trig_dist.entropy().sum(dim=-1)
        return act, log_prob, entropy

    def forward_step(
        self,
        obs: dict[str, Any],
        state: torch.Tensor | SpatialMemoryState | None,
        done_mask: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> PolicyOutput:
        obs_t = self._to_tensor_dict(obs)
        fused = self.encode_observations(obs_t)
        mem_out, next_state = self.memory.forward_step(fused, self._wrap_state(state), done_mask=done_mask)

        logits = torch.nan_to_num(self.actor_head(mem_out), nan=0.0, posinf=15.0, neginf=-15.0)
        value = self.critic_head(mem_out).squeeze(-1)

        act, log_prob, entropy = self._evaluate_action_dist(logits, action=action, deterministic=deterministic)
        return PolicyOutput(
            action=act,
            log_prob=log_prob,
            entropy=entropy,
            value=value,
            next_state=self._unwrap_state(next_state),
            logits=logits,
        )

    def forward_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        init_state: torch.Tensor | SpatialMemoryState | None,
        done_seq: torch.Tensor | None,
        action_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | SpatialMemoryState]:
        """Evaluate a sequence `(T, B, ...)` for recurrent PPO updates.

        Returns `(log_probs (T,B), entropies (T,B), values (T,B), final_state)`.
        """
        t_len, bsz = obs_seq["vitals"].shape[:2]
        flat_obs: dict[str, torch.Tensor] = {
            k: v.reshape(t_len * bsz, *v.shape[2:]) for k, v in obs_seq.items()
        }
        flat_fused = self.encode_observations(flat_obs)
        fused_seq = flat_fused.view(t_len, bsz, self.cfg.fusion_dim)

        mem_seq, final_state = self.memory.forward_sequence(fused_seq, self._wrap_state(init_state), done_seq=done_seq)
        logits = torch.nan_to_num(self.actor_head(mem_seq), nan=0.0, posinf=15.0, neginf=-15.0)
        values = self.critic_head(mem_seq).squeeze(-1)

        _, log_probs, entropies = self._evaluate_action_dist(logits, action=action_seq, deterministic=False)
        return log_probs, entropies, values, self._unwrap_state(final_state)

    def get_value(
        self,
        obs: dict[str, Any],
        state: torch.Tensor | SpatialMemoryState | None,
        done_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_step(obs, state, done_mask=done_mask, deterministic=True).value

    def step_logits(
        self,
        obs_t: dict[str, torch.Tensor],
        state: torch.Tensor | SpatialMemoryState | None,
    ) -> tuple[torch.Tensor, torch.Tensor | SpatialMemoryState]:
        """Fast single-step inference entry point returning raw policy logits."""
        fused = self.encode_observations(obs_t)
        mem_out, next_state = self.memory.forward_step(fused, self._wrap_state(state), done_mask=None)
        logits = torch.nan_to_num(self.actor_head(mem_out), nan=0.0, posinf=15.0, neginf=-15.0)
        return logits, self._unwrap_state(next_state)

    def step_action(
        self,
        obs_t: dict[str, torch.Tensor],
        state: torch.Tensor | SpatialMemoryState | None,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | SpatialMemoryState]:
        """Fast single-step inference returning valid `(B, 9) int8` action for `submission/agent.py`."""
        logits, next_state = self.step_logits(obs_t, state)
        act, _, _ = self._evaluate_action_dist(logits, deterministic=deterministic)
        return act, next_state

    def export_metadata(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "architecture": ARCHITECTURE_NAME,
            "architecture_version": ARCHITECTURE_VERSION,
            "model_config": asdict(self.cfg),
            **(extra or {}),
        }


def build_inference_model(
    metadata: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    device: torch.device | str,
) -> DoomMindActorCritic:
    """Reconstruct and strictly load `DoomMindActorCritic` for `submission/model.py`."""
    raw_cfg = metadata.get("model_config")
    if not isinstance(raw_cfg, dict):
        raise ValueError("Missing 'model_config' in weight bundle metadata for DoomMindActorCritic")
    cfg = ActorCriticConfig(**raw_cfg)
    model = DoomMindActorCritic(cfg).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model
