"""Tests for Module 1: official environment factory and vectorized runners."""

import numpy as np
import pytest

from environments.env_factory import make_doom_env, resolve_wad_path, safe_close
from environments.observation_utils import validate_observation
from environments.vector_env import EnvSlotSpec, benchmark_vector_env, make_vector_env


def test_resolve_wad_paths():
    assert resolve_wad_path("maps/two_rooms.wad").is_file()
    assert resolve_wad_path("builtin://freedoom2.wad").is_file()
    assert resolve_wad_path("vizdoom://scenarios/deadly_corridor.wad").is_file()
    with pytest.raises(FileNotFoundError):
        resolve_wad_path("maps/does_not_exist_12345.wad")


def test_make_doom_env_full_episode():
    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=80, render_buffers=True)
    obs, info = env.reset(seed=42)
    assert validate_observation(obs, env.observation_space) == []
    assert "tic" in info
    steps = 0
    while True:
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        assert validate_observation(obs, env.observation_space) == []
        assert np.isfinite(reward)
        steps += 1
        if term or trunc:
            break
    assert steps > 0
    safe_close(env)
    safe_close(env)  # idempotent


def test_sync_and_subproc_vector_env():
    specs = [
        EnvSlotSpec("maps/two_rooms.wad", "MAP01", episode_ticks=40, seed=0),
        EnvSlotSpec("vizdoom://scenarios/basic.wad", "MAP01", episode_ticks=40, seed=1),
    ]
    for async_workers in (False, True):
        vec = make_vector_env(specs, async_workers=async_workers, render_buffers=False)
        obs, infos = vec.reset()
        assert obs["vitals"].shape == (2, 17)
        assert obs["rays"]["distance"].shape == (2, 64)
        assert len(infos) == 2
        saw_reset = False
        for _ in range(15):
            actions = np.zeros((2, 9), dtype=np.int8)
            actions[:, 0] = 1
            obs, rew, term, trunc, infos = vec.step(actions)
            assert obs["visible_entities"]["features"].shape == (2, 32, 5)
            assert rew.shape == (2,)
            if np.any(term | trunc):
                saw_reset = True
        assert saw_reset
        privs = vec.privileged_states()
        assert len(privs) == 2 and "x" in privs[0]
        vec.close()


def test_benchmark_vector_env():
    stats = benchmark_vector_env("maps/two_rooms.wad", num_envs=2, steps=20, async_workers=False)
    assert stats["total_env_steps"] == 40.0
    assert stats["steps_per_second"] > 0.0
