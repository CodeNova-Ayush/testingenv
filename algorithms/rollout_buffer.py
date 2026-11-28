"""Recurrent trajectory rollout buffer with sequence-preserving chunk minibatches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from models.spatial_memory import SpatialMemoryState


@dataclass
class RecurrentBatch:
    obs_seq: dict[str, torch.Tensor]  # (L, B, ...)
    actions: torch.Tensor  # (L, B, 9)
    old_log_probs: torch.Tensor  # (L, B)
    old_values: torch.Tensor  # (L, B)
    advantages: torch.Tensor  # (L, B)
    returns: torch.Tensor  # (L, B)
    done_seq: torch.Tensor  # (L, B) bool: reset before step t
    init_state: SpatialMemoryState  # initial memory state for each trajectory chunk


def _slice_memory_state(state: torch.Tensor | SpatialMemoryState, env_indices: torch.Tensor) -> torch.Tensor | SpatialMemoryState:
    if torch.is_tensor(state):
        return state[:, env_indices, :].contiguous()
    return SpatialMemoryState(
        gru_hidden=state.gru_hidden[:, env_indices, :].contiguous(),
        mem_buffer=None if state.mem_buffer is None else state.mem_buffer[env_indices].contiguous(),
        mem_valid=None if state.mem_valid is None else state.mem_valid[env_indices].contiguous(),
        mem_ptr=None if state.mem_ptr is None else state.mem_ptr[env_indices].contiguous(),
    )


class RecurrentRolloutBuffer:
    """Stores `(T, N)` rollouts and yields temporally contiguous recurrent chunks."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        device: torch.device | str,
        *,
        include_rgb: bool = False,
        include_depth: bool = False,
    ):
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.include_rgb = include_rgb
        self.include_depth = include_depth

        self.obs: dict[str, torch.Tensor] = {
            "ray_distance": torch.zeros((rollout_steps, num_envs, 64), dtype=torch.float32, device=self.device),
            "ray_hit_type": torch.zeros((rollout_steps, num_envs, 64), dtype=torch.long, device=self.device),
            "entity_features": torch.zeros((rollout_steps, num_envs, 32, 5), dtype=torch.float32, device=self.device),
            "entity_type": torch.zeros((rollout_steps, num_envs, 32), dtype=torch.long, device=self.device),
            "entity_mask": torch.zeros((rollout_steps, num_envs, 32), dtype=torch.float32, device=self.device),
            "vitals": torch.zeros((rollout_steps, num_envs, 17), dtype=torch.float32, device=self.device),
        }
        if include_rgb:
            self.obs["rgb"] = torch.zeros((rollout_steps, num_envs, 3, 120, 160), dtype=torch.float32, device=self.device)
        if include_depth:
            self.obs["depth"] = torch.zeros((rollout_steps, num_envs, 1, 120, 160), dtype=torch.float32, device=self.device)

        self.actions = torch.zeros((rollout_steps, num_envs, 9), dtype=torch.int8, device=self.device)
        self.log_probs = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=self.device)
        self.terminated = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device=self.device)
        self.truncated = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device=self.device)
        self.trunc_bootstrap_values = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=self.device)
        self.done_before = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device=self.device)

        self.step_states: list[SpatialMemoryState] = []
        self.advantages = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=self.device)
        self._ptr = 0

    def reset(self) -> None:
        self._ptr = 0
        self.step_states.clear()

    def add(
        self,
        *,
        obs_t: dict[str, torch.Tensor],
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        trunc_bootstrap_value: torch.Tensor,
        done_before: torch.Tensor,
        state_before: SpatialMemoryState,
    ) -> None:
        t = self._ptr
        if t >= self.rollout_steps:
            raise IndexError("RecurrentRolloutBuffer is full")
        for k, buf in self.obs.items():
            buf[t] = obs_t[k]
        self.actions[t] = action
        self.log_probs[t] = log_prob
        self.values[t] = value
        self.rewards[t] = reward
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.trunc_bootstrap_values[t] = trunc_bootstrap_value
        self.done_before[t] = done_before
        self.step_states.append(state_before.detach())
        self._ptr += 1

    def iter_sequence_chunks(
        self,
        *,
        seq_len: int,
        num_minibatches: int,
        rng: torch.Generator | None = None,
    ) -> Iterator[RecurrentBatch]:
        """Split `(T, N)` into `(seq_len, env_slice)` chunks preserving exact temporal order."""
        if self._ptr != self.rollout_steps:
            raise RuntimeError(f"Buffer incomplete: {self._ptr}/{self.rollout_steps}")
        if self.rollout_steps % seq_len != 0:
            raise ValueError(f"rollout_steps ({self.rollout_steps}) must be divisible by seq_len ({seq_len})")

        n_chunks_per_env = self.rollout_steps // seq_len
        chunk_order = torch.randperm(n_chunks_per_env, generator=rng).tolist()
        env_batch = max(1, self.num_envs // max(1, num_minibatches))
        for c_idx in chunk_order:
            t0 = c_idx * seq_len
            t1 = t0 + seq_len
            env_perm = torch.randperm(self.num_envs, generator=rng)
            for start_e in range(0, self.num_envs, env_batch):
                e_idx = env_perm[start_e : start_e + env_batch].to(self.device)
                obs_slice = {k: v[t0:t1, e_idx] for k, v in self.obs.items()}
                init_state = _slice_memory_state(self.step_states[t0], e_idx)
                yield RecurrentBatch(
                    obs_seq=obs_slice,
                    actions=self.actions[t0:t1, e_idx],
                    old_log_probs=self.log_probs[t0:t1, e_idx],
                    old_values=self.values[t0:t1, e_idx],
                    advantages=self.advantages[t0:t1, e_idx],
                    returns=self.returns[t0:t1, e_idx],
                    done_seq=self.done_before[t0:t1, e_idx],
                    init_state=init_state,
                )
