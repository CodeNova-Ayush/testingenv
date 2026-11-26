"""Clean integration contracts between Developer 2 (infra) and Developer 1 (AI/RL).

Developer 1 owns `models/` and `algorithms/`. These lightweight protocols and
dataclasses define the exact interface expected by the training loop,
evaluation harness, and `submission/agent.py` without constraining Developer 1's
internal neural architecture or RL algorithm design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class PolicyOutput:
    """Standardized output container for recurrent Actor-Critic policies."""

    action: Any  # Tensor or ndarray of shape (B, 9) in {0, 1}
    log_prob: Any = None  # Tensor (B,)
    entropy: Any = None  # Tensor (B,)
    value: Any = None  # Tensor (B,)
    next_state: Any = None  # Recurrent / episodic memory state
    logits: Any = None  # Raw action logits (B, 9)


@dataclass
class RewardBreakdown:
    """Detailed per-step reward components for logging and diagnostics."""

    total: float
    external: float
    kill: float = 0.0
    damage_taken: float = 0.0
    health_gain: float = 0.0
    armor_gain: float = 0.0
    ammo_gain: float = 0.0
    key_pickup: float = 0.0
    item_pickup: float = 0.0
    door_progress: float = 0.0
    exploration: float = 0.0
    exit_bonus: float = 0.0
    death_penalty: float = 0.0
    stagnation_penalty: float = 0.0
    time_penalty: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class RewardShaperProtocol(Protocol):
    """Protocol for training-only reward shapers."""

    def reset(self, privileged_state: dict[str, Any], obs: dict[str, Any]) -> None: ...

    def compute(
        self,
        prev_privileged: dict[str, Any],
        curr_privileged: dict[str, Any],
        obs: dict[str, Any],
        external_reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> RewardBreakdown: ...


@runtime_checkable
class RecurrentPolicyProtocol(Protocol):
    """Protocol that Developer 1's Actor-Critic policy can implement for seamless integration.

    All tensor inputs use the preprocessed observation dictionary keys produced by
    `environments.observation_utils.preprocess_observation`:
      - `ray_distance`: float32 (B, 64)
      - `ray_hit_type`: int64 (B, 64)
      - `entity_features`: float32 (B, 32, 5)
      - `entity_type`: int64 (B, 32)
      - `entity_mask`: float32 (B, 32)
      - `vitals`: float32 (B, 17)
      - optional `rgb`: float32 (B, 3, 120, 160)
      - optional `depth`: float32 (B, 1, 120, 160)
    """

    def initial_state(self, batch_size: int, device: Any) -> Any: ...

    def forward_step(
        self,
        obs: dict[str, Any],
        state: Any,
        done_mask: Any = None,
        action: Any = None,
        deterministic: bool = False,
    ) -> PolicyOutput: ...

    def get_value(self, obs: dict[str, Any], state: Any, done_mask: Any = None) -> Any: ...


def validate_action_array(action: Any, expected_shape: tuple[int, ...] = (9,)) -> np.ndarray:
    """Validate and coerce an action into an int8 MultiBinary array."""
    arr = np.asarray(action)
    if arr.shape != expected_shape:
        raise ValueError(f"Expected action shape {expected_shape}, got {arr.shape}")
    if arr.dtype.kind not in "biuf":
        raise TypeError(f"Expected numeric/bool action dtype, got {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Action contains NaN or Inf values")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"Action values must be in {{0, 1}}, got {arr}")
    return arr.astype(np.int8)
