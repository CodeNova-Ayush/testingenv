"""Tests for observation schema validation, inspection, and preprocessing."""

import numpy as np

from environments.env_factory import make_doom_env
from environments.observation_utils import (
    format_observation_report,
    inspect_observation,
    preprocess_observation,
    validate_observation,
)


def test_observation_valid_throughout_entire_episode():
    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=200, render_buffers=True)
    obs, _ = env.reset(seed=7)
    assert validate_observation(obs, env.observation_space) == []

    report = format_observation_report(obs, env.action_space)
    assert "Schema status: VALID" in report
    assert "Action space: MultiBinary" in report

    summary = inspect_observation(obs, env.action_space)
    assert summary["validation_errors"] == []
    assert summary["fields"]["vitals"]["shape"] == (17,)

    rng = np.random.default_rng(7)
    steps = 0
    while True:
        action = rng.integers(0, 2, size=env.action_space.shape, dtype=np.int8)
        obs, _, term, trunc, _ = env.step(action)
        errs = validate_observation(obs, env.observation_space)
        assert errs == [], f"Invalid observation at step {steps}: {errs}"

        proc = preprocess_observation(obs, include_pixels=True)
        assert proc["ray_distance"].shape == (64,)
        assert proc["ray_hit_type"].shape == (64,)
        assert proc["entity_features"].shape == (32, 5)
        assert proc["entity_type"].shape == (32,)
        assert proc["entity_mask"].shape == (32,)
        assert proc["vitals"].shape == (17,)
        assert proc["rgb"].shape == (3, 120, 160)
        assert proc["depth"].shape == (1, 120, 160)
        for k, arr in proc.items():
            assert np.all(np.isfinite(arr)), f"Non-finite in {k}"
        steps += 1
        if term or trunc:
            break
    assert steps > 0
    env.close()


def test_validate_observation_catches_bad_shapes_and_nans():
    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=40, render_buffers=False)
    obs, _ = env.reset(seed=0)
    env.close()

    bad = dict(obs)
    bad["vitals"] = obs["vitals"].copy()
    bad["vitals"][0] = np.nan
    errs = validate_observation(bad, strict_space=False)
    assert any("NaN" in e for e in errs)
