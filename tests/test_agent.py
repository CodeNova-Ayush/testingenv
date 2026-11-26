"""Tests for `submission/agent.py` interface, action validity, offline loading, and latency."""

import time

import numpy as np
from doom_env import action_space, observation_space

from environments.env_factory import make_doom_env
from environments.interfaces import validate_action_array
from submission.agent import DoomAgent


def test_agent_init_and_full_episode_act():
    obs_space = observation_space()
    act_space = action_space()
    agent = DoomAgent(obs_space, act_space, "cpu")
    assert agent.param_count > 0

    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=120, render_buffers=True)
    obs, _ = env.reset(seed=0)
    agent.reset()

    latencies_ms = []
    while True:
        t0 = time.perf_counter()
        action = agent.act(obs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        validated = validate_action_array(action, act_space.shape)
        assert validated.dtype == np.int8
        assert validated.shape == (9,)
        assert np.all((validated == 0) | (validated == 1))

        obs, _, term, trunc, _ = env.step(validated)
        if term or trunc:
            break
    env.close()

    assert len(latencies_ms) > 0
    assert float(np.mean(latencies_ms)) < 40.0


def test_agent_handles_nan_observations_safely():
    obs_space = observation_space()
    act_space = action_space()
    agent = DoomAgent(obs_space, act_space, "cpu")
    agent.reset()

    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=40, render_buffers=False)
    obs, _ = env.reset(seed=1)
    env.close()

    corrupted = {
        "rgb": obs["rgb"],
        "depth": obs["depth"],
        "vitals": np.full_like(obs["vitals"], np.nan),
        "rays": {
            "distance": np.full_like(obs["rays"]["distance"], np.inf),
            "hit_type": obs["rays"]["hit_type"],
        },
        "visible_entities": {
            "features": np.full_like(obs["visible_entities"]["features"], np.nan),
            "entity_type": obs["visible_entities"]["entity_type"],
            "mask": obs["visible_entities"]["mask"],
        },
    }
    action = agent.act(corrupted)
    validate_action_array(action, act_space.shape)
