"""Tests verifying that `DoomAgent.reset()` cleanly clears recurrent state between episodes."""

import numpy as np
import torch
from doom_env import action_space, observation_space

from environments.env_factory import make_doom_env
from submission.agent import DoomAgent


def test_reset_clears_hidden_state_and_is_reproducible():
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=80, render_buffers=False)

    obs0, _ = env.reset(seed=5)
    agent.reset()
    assert torch.all(agent._hidden_state == 0.0)
    a1 = agent.act(obs0)
    assert agent._step_count == 1

    # Advance a few steps so hidden state becomes non-zero / diverges
    obs = obs0
    for _ in range(8):
        obs, _, term, trunc, _ = env.step(agent.act(obs))
        if term or trunc:
            break

    # Resetting before a fresh episode must reproduce exact same initial state & action on obs0
    agent.reset()
    assert agent._step_count == 0
    assert torch.all(agent._hidden_state == 0.0)
    a2 = agent.act(obs0)
    np.testing.assert_array_equal(a1, a2)
    env.close()
