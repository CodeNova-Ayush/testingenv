"""Evaluation entry point for DOOM-MIND.

The official scorer and `validate.py` instantiate `DoomAgent` from this file
according to `docs/CONTRACT.md` §6.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from submission.model import load_inference_policy, preprocess_obs_for_inference

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = SUBMISSION_DIR / "weights"


class DoomAgent:
    """Autonomous DOOM-MIND inference agent."""

    def __init__(
        self,
        observation_space,
        action_space,
        device: str,
        *,
        weights_path: str | Path | None = None,
        deterministic: bool = True,
    ):
        """Called once per evaluation run. Loads trained weights onto `device`."""
        self.observation_space = observation_space
        self.action_space = action_space
        self.action_shape = tuple(action_space.shape)
        self.num_actions = int(self.action_shape[0])
        self.deterministic = deterministic

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.torch_device = torch.device(device)
        self.device = str(self.torch_device)

        self.model, self.metadata = load_inference_policy(
            WEIGHTS_DIR,
            self.torch_device,
            num_actions=self.num_actions,
            explicit_weights=weights_path,
        )
        self.param_count = sum(p.numel() for p in self.model.parameters())

        # Episode-scoped recurrent / decision state (cleared in reset())
        self._hidden_state: Any = None
        self._step_count: int = 0
        self.reset()

    def reset(self) -> None:
        """Called before every map. Clears all recurrent and episodic state."""
        self._hidden_state = self.model.initial_state(1, self.torch_device)
        self._step_count = 0
        if hasattr(self.model, "reset_episodic_memory"):
            self.model.reset_episodic_memory()

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        """Return a valid int8 MultiBinary(9) action array for one official observation."""
        if self._hidden_state is None:
            self.reset()

        obs_t = preprocess_obs_for_inference(observation, self.torch_device)

        if hasattr(self.model, "step_action"):
            act_t, next_state = self.model.step_action(obs_t, self._hidden_state, deterministic=self.deterministic)
            act_tensor = act_t.squeeze(0)
            logits = None
        elif hasattr(self.model, "step_logits"):
            logits, next_state = self.model.step_logits(obs_t, self._hidden_state)
        else:
            out = self.model.forward_step(obs_t, self._hidden_state, deterministic=self.deterministic)
            logits = out.logits
            next_state = out.next_state

        if torch.is_tensor(next_state):
            next_state = torch.nan_to_num(next_state, nan=0.0, posinf=10.0, neginf=-10.0)
        self._hidden_state = next_state
        self._step_count += 1

        if logits is not None:
            logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
            if self.deterministic:
                act_tensor = (logits.squeeze(0) > 0.0).to(torch.int8)
            else:
                probs = torch.sigmoid(logits.squeeze(0))
                act_tensor = torch.bernoulli(probs).to(torch.int8)

        action = act_tensor.detach().cpu().numpy().reshape(self.action_shape)
        action = np.where(action != 0, 1, 0).astype(np.int8)
        return action
