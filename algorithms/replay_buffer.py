"""Sequence-preserving off-policy replay buffer for Recurrent Discrete SAC (`algorithms/replay_buffer.py`).

Stores contiguous `(capacity_steps, num_envs)` trajectories without duplicating
`next_obs` for non-terminal transitions. Keeps exact uncorrupted episode reset
boundaries (`done_before`) and stores `final_obs` strictly for truncated
transitions (`truncated and not terminated`) so GRU hidden states never leak
across episode boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ReplaySequenceBatch:
    obs_seq: dict[str, torch.Tensor]  # (L + 1, B, ...)
    action_idx: torch.Tensor  # (L, B) int64
    reward: torch.Tensor  # (L, B) float32
    terminated: torch.Tensor  # (L, B) bool
    truncated: torch.Tensor  # (L, B) bool
    done_seq: torch.Tensor  # (L + 1, B) bool: reset BEFORE step k
    trunc_final_indices: list[tuple[int, int]]  # (k, b) coordinates inside [0:L] that truncated
    trunc_final_obs: dict[str, torch.Tensor] | None  # (N_trunc, ...) exact final_obs


class RecurrentSequenceReplayBuffer:
    """Ring buffer storing contiguous parallel trajectories for off-policy recurrent SAC."""

    def __init__(
        self,
        capacity_steps_per_env: int,
        num_envs: int,
        *,
        include_rgb: bool = False,
        include_depth: bool = False,
    ):
        self.capacity = int(capacity_steps_per_env)
        self.num_envs = int(num_envs)
        self.include_rgb = bool(include_rgb)
        self.include_depth = bool(include_depth)
        if self.capacity < 8:
            raise ValueError(f"capacity_steps_per_env must be >= 8, got {self.capacity}")

        self.obs: dict[str, np.ndarray] = {
            "ray_distance": np.zeros((self.capacity, self.num_envs, 64), dtype=np.float32),
            "ray_hit_type": np.zeros((self.capacity, self.num_envs, 64), dtype=np.uint8),
            "entity_features": np.zeros((self.capacity, self.num_envs, 32, 5), dtype=np.float32),
            "entity_type": np.zeros((self.capacity, self.num_envs, 32), dtype=np.uint8),
            "entity_mask": np.zeros((self.capacity, self.num_envs, 32), dtype=np.float32),
            "vitals": np.zeros((self.capacity, self.num_envs, 17), dtype=np.float32),
        }
        if self.include_rgb:
            self.obs["rgb"] = np.zeros((self.capacity, self.num_envs, 3, 120, 160), dtype=np.float32)
        if self.include_depth:
            self.obs["depth"] = np.zeros((self.capacity, self.num_envs, 1, 120, 160), dtype=np.float32)

        self.action_idx = np.zeros((self.capacity, self.num_envs), dtype=np.int64)
        self.reward = np.zeros((self.capacity, self.num_envs), dtype=np.float32)
        self.terminated = np.zeros((self.capacity, self.num_envs), dtype=bool)
        self.truncated = np.zeros((self.capacity, self.num_envs), dtype=bool)
        self.done_before = np.zeros((self.capacity, self.num_envs), dtype=bool)

        self.final_obs: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size * self.num_envs

    def add_step(
        self,
        *,
        obs_np: dict[str, np.ndarray],
        action_idx: np.ndarray,
        reward: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        done_before: np.ndarray,
        final_obs_by_env: dict[int, dict[str, np.ndarray]] | None = None,
    ) -> None:
        t = self.ptr
        for e in range(self.num_envs):
            self.final_obs.pop((t, e), None)

        for k, buf in self.obs.items():
            buf[t] = obs_np[k]
        self.action_idx[t] = action_idx
        self.reward[t] = reward
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.done_before[t] = done_before

        if final_obs_by_env:
            for e, f_obs in final_obs_by_env.items():
                self.final_obs[(t, e)] = f_obs

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample_sequences(
        self,
        *,
        batch_size: int,
        total_seq_len: int,
        device: torch.device | str,
        rng: np.random.Generator,
    ) -> ReplaySequenceBatch:
        """Sample `(total_seq_len, batch_size)` boundary-safe sequences without crossing ring seam."""
        need = total_seq_len + 1
        if self.size < need:
            raise RuntimeError(f"Replay buffer has {self.size} steps/env, need >= {need}")

        if self.size < self.capacity:
            valid_starts = list(range(0, self.size - need + 1))
        else:
            valid_starts = [
                s for s in range(self.capacity) if ((self.ptr - 1 - s) % self.capacity) >= need - 1
            ]
        if not valid_starts:
            raise RuntimeError("No valid contiguous replay windows available")

        L = total_seq_len
        chosen_s = rng.choice(valid_starts, size=batch_size, replace=True)
        chosen_e = rng.integers(0, self.num_envs, size=batch_size)

        obs_seq_np: dict[str, np.ndarray] = {
            k: np.empty((L + 1, batch_size, *buf.shape[2:]), dtype=buf.dtype) for k, buf in self.obs.items()
        }
        act_np = np.empty((L, batch_size), dtype=np.int64)
        rew_np = np.empty((L, batch_size), dtype=np.float32)
        term_np = np.empty((L, batch_size), dtype=bool)
        trunc_np = np.empty((L, batch_size), dtype=bool)
        done_seq_np = np.empty((L + 1, batch_size), dtype=bool)

        trunc_coords: list[tuple[int, int]] = []
        trunc_obs_list: list[dict[str, np.ndarray]] = []

        for b in range(batch_size):
            s0 = int(chosen_s[b])
            e = int(chosen_e[b])
            idxs_obs = [(s0 + k) % self.capacity for k in range(L + 1)]
            idxs_tr = idxs_obs[:-1]

            for k, buf in self.obs.items():
                obs_seq_np[k][:, b] = buf[idxs_obs, e]

            act_np[:, b] = self.action_idx[idxs_tr, e]
            rew_np[:, b] = self.reward[idxs_tr, e]
            term_np[:, b] = self.terminated[idxs_tr, e]
            trunc_np[:, b] = self.truncated[idxs_tr, e]
            done_seq_np[:, b] = self.done_before[idxs_obs, e]

            for k, t_idx in enumerate(idxs_tr):
                if trunc_np[k, b] and not term_np[k, b]:
                    f_obs = self.final_obs.get((t_idx, e))
                    if f_obs is not None:
                        trunc_coords.append((k, b))
                        trunc_obs_list.append(f_obs)

        def _to_torch(arr_dict: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
            out: dict[str, torch.Tensor] = {}
            for ok, arr in arr_dict.items():
                t = torch.as_tensor(arr, device=device)
                out[ok] = t.long() if ok in ("ray_hit_type", "entity_type") else t.float()
            return out

        trunc_obs_t = None
        if trunc_obs_list:
            stacked = {ok: np.stack([fo[ok] for fo in trunc_obs_list], axis=0) for ok in self.obs}
            trunc_obs_t = _to_torch(stacked)

        return ReplaySequenceBatch(
            obs_seq=_to_torch(obs_seq_np),
            action_idx=torch.as_tensor(act_np, dtype=torch.long, device=device),
            reward=torch.as_tensor(rew_np, dtype=torch.float32, device=device),
            terminated=torch.as_tensor(term_np, dtype=torch.bool, device=device),
            truncated=torch.as_tensor(trunc_np, dtype=torch.bool, device=device),
            done_seq=torch.as_tensor(done_seq_np, dtype=torch.bool, device=device),
            trunc_final_indices=trunc_coords,
            trunc_final_obs=trunc_obs_t,
        )
