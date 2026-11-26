"""Comprehensive QA verification tests for Developer 2 infrastructure (Parts 3-13)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from doom_env import action_space, observation_space

from environments.env_factory import make_doom_env, resolve_wad_path, safe_close
from environments.map_registry import MapEntry, MapRegistry
from environments.observation_utils import (
    format_observation_report,
    preprocess_observation,
    validate_observation,
)
from environments.procedural_maps import (
    compile_grid_to_udmf,
    generate_map_spec,
    verify_grid_solvable,
    write_grid_wad,
)
from environments.vector_env import EnvSlotSpec, SubprocVectorDoomEnv, SyncVectorDoomEnv
from submission.agent import DoomAgent
from training.checkpoints import CheckpointManager, CheckpointMetadata
from training.curriculum import CurriculumConfig, CurriculumScheduler, StageSpec
from training.rewards import DoomRewardShaper, RewardConfig


# --------------------------------------------------------------------------- Part 3: Env Factory
def test_env_factory_resets_and_closures(tmp_path: Path):
    rel = resolve_wad_path("maps/two_rooms.wad")
    abs_p = resolve_wad_path(rel)
    assert rel == abs_p

    # Reproducible same-seed reset
    e1 = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=80, render_buffers=False)
    o1, _ = e1.reset(seed=123)
    e1.step(np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8))
    o2, _ = e1.reset(seed=123)
    np.testing.assert_allclose(o1["vitals"], o2["vitals"])
    np.testing.assert_allclose(o1["rays"]["distance"], o2["rays"]["distance"])

    # Closure after termination & repeated safe_close
    while True:
        _, _, t, tr, _ = e1.step(np.zeros(9, np.int8))
        if t or tr:
            break
    safe_close(e1)
    safe_close(e1)
    with pytest.raises(RuntimeError):
        e1.reset()


# --------------------------------------------------------------------------- Part 4: Observation Pipeline
def test_observation_edge_cases_and_immutability():
    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=40, render_buffers=True)
    base_obs, _ = env.reset(seed=0)
    env.close()

    # Non-mutation check
    snapshot = copy.deepcopy(base_obs)
    proc = preprocess_observation(base_obs, include_pixels=True)
    np.testing.assert_array_equal(base_obs["rgb"], snapshot["rgb"])
    np.testing.assert_array_equal(base_obs["vitals"], snapshot["vitals"])
    assert proc["ray_hit_type"].dtype == np.int64
    assert proc["entity_type"].dtype == np.int64
    assert proc["ray_distance"].dtype == np.float32

    # Missing keys
    bad = dict(base_obs)
    del bad["rays"]
    assert validate_observation(bad, strict_space=False)

    # Bad shape
    bad_shape = copy.deepcopy(base_obs)
    bad_shape["vitals"] = np.zeros(10, np.float32)
    assert validate_observation(bad_shape, strict_space=False)

    # Invalid categorical
    bad_cat = copy.deepcopy(base_obs)
    bad_cat["rays"]["hit_type"][0] = 99
    assert validate_observation(bad_cat, strict_space=False)

    # NaN and Inf sanitization
    nan_obs = copy.deepcopy(base_obs)
    nan_obs["vitals"][0] = np.nan
    nan_obs["rays"]["distance"][0] = np.inf
    nan_obs["visible_entities"]["features"][0, 3] = -np.inf
    nan_obs["visible_entities"]["mask"][0] = 1
    nan_obs["visible_entities"]["entity_type"][0] = 2
    p_nan = preprocess_observation(nan_obs, include_pixels=False)
    for arr in p_nan.values():
        assert np.all(np.isfinite(arr))

    # Full 32 entity slots populated vs empty entities
    full_obs = copy.deepcopy(base_obs)
    full_obs["visible_entities"]["mask"][:] = 1
    full_obs["visible_entities"]["entity_type"][:] = 3
    full_obs["visible_entities"]["features"][:, 0] = 1.5
    assert validate_observation(full_obs, env.observation_space) == []
    p_full = preprocess_observation(full_obs)
    assert p_full["entity_mask"].sum() == 32.0

    # render_buffers=False produces zeroed RGB/depth matching contract space
    env_nb = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=40, render_buffers=False)
    obs_nb, _ = env_nb.reset(seed=0)
    assert validate_observation(obs_nb, env_nb.observation_space) == []
    assert int(obs_nb["rgb"].max()) == 0 and int(obs_nb["depth"].max()) == 0
    assert "Schema status: VALID" in format_observation_report(obs_nb, env_nb.action_space)
    env_nb.close()


# --------------------------------------------------------------------------- Part 5: Vector Env (N=1,2,4)
@pytest.mark.parametrize("async_workers", [False, True])
@pytest.mark.parametrize("n_envs", [1, 2, 4])
def test_vector_env_sizes_and_independent_resets(async_workers: bool, n_envs: int):
    specs = [
        EnvSlotSpec("maps/two_rooms.wad", "MAP01", episode_ticks=20 + 12 * i, seed=i)
        for i in range(n_envs)
    ]
    cls = SubprocVectorDoomEnv if async_workers else SyncVectorDoomEnv
    vec = cls(specs, render_buffers=False)
    try:
        obs, infos = vec.reset()
        assert obs["vitals"].shape == (n_envs, 17)
        assert len(infos) == n_envs
        done_counts = [0] * n_envs
        for _ in range(18):
            acts = np.zeros((n_envs, 9), dtype=np.int8)
            acts[:, 0] = 1
            obs, rew, term, trunc, infos = vec.step(acts)
            assert rew.shape == (n_envs,)
            for i in range(n_envs):
                if term[i] or trunc[i]:
                    done_counts[i] += 1
                    assert "final_privileged_state" in infos[i]
        assert all(c >= 1 for c in done_counts)
    finally:
        vec.close()


# --------------------------------------------------------------------------- Part 6: Real ViZDoom Progression Test
def test_procedural_progression_real_vizdoom_key_door_exit(tmp_path: Path):
    """Test real ViZDoom mechanics (key pickup, locked door, exit) on compiled UDMF progression layout."""
    # Straight deterministic progression corridor matching the exact procedural compiler
    grid = [
        "#############",
        "#P.r..R....E#",
        "#############",
    ]
    wad_path = write_grid_wad(tmp_path / "prog_test.wad", grid, cell_size=96, player_angle=0)
    env = make_doom_env(wad_path, "MAP01", episode_ticks=1000, render_buffers=False)
    obs, _ = env.reset(seed=0)
    assert obs["vitals"][8 + 2] == 0.0  # red card initially 0

    FWD = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
    USE = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0], np.int8)
    picked = False
    locked_opened = False
    last_x = None
    for i in range(250):
        st = env.privileged_state()
        stuck = last_x is not None and abs(st["x"] - last_x) < 0.5
        last_x = st["x"]
        act = USE if (stuck and i % 8 == 0) else FWD
        obs, _, term, trunc, info = env.step(act)
        picked = picked or (obs["vitals"][10] == 1.0)
        st2 = env.privileged_state()
        locked_sids = np.flatnonzero(st2["door_lock"] > 0)
        if len(locked_sids) and st2["sector_ceiling"][locked_sids[0]] > 32.0:
            locked_opened = True
        if term or trunc:
            break
    env.close()
    assert picked, "Red keycard was not picked up in real ViZDoom"
    assert locked_opened, "Locked red door did not open in real ViZDoom"
    assert term and info["exit_reached"], "Exit_Normal was not triggered after unlocking door"


def test_procedural_reproducibility_and_diversity(tmp_path: Path):
    for cat in ("combat", "navigation", "exploration", "progression", "gauntlet"):
        s1 = generate_map_spec(cat, seed=1010, difficulty=2, split="train")
        s1_dup = generate_map_spec(cat, seed=1010, difficulty=2, split="train")
        s2 = generate_map_spec(cat, seed=1011, difficulty=2, split="train")
        assert s1.grid == s1_dup.grid
        assert compile_grid_to_udmf(s1.grid) == compile_grid_to_udmf(s1_dup.grid)
        assert s1.grid != s2.grid or s1.cell_size != s2.cell_size or s1.theme_idx != s2.theme_idx
        assert verify_grid_solvable(s1.grid)


# --------------------------------------------------------------------------- Part 7: Map Registry Integrity
def test_map_registry_integrity_and_sync():
    reg = MapRegistry.load()
    assert reg.verify_integrity() == []
    assert len(reg.entries) == 66


# --------------------------------------------------------------------------- Part 8: Curriculum Boundary Conditions
def test_curriculum_boundary_validation_and_replay_mix():
    with pytest.raises(ValueError):
        StageSpec(1, "bad", ("combat",), (), 1.2, 1, 2, 10, 0.5, 0.5)
    with pytest.raises(ValueError):
        CurriculumConfig(window_size=0)
    with pytest.raises(ValueError):
        CurriculumConfig(initial_stage=99)

    reg = MapRegistry.load()
    sched = CurriculumScheduler(reg, CurriculumConfig(seed=7, initial_stage=5))
    # Stage 5 has replay_prob=0.25 across combat/navigation/exploration
    cats = []
    for _ in range(200):
        spec = sched.sample_slot_spec(0)
        matches = [e for e in reg.entries if e.wad_path == spec.wad and e.map_name == spec.map_name]
        assert all(m.split == "train" for m in matches)
        cats.append(matches[0].category)
    replay_frac = sum(1 for c in cats if c != "progression") / len(cats)
    assert 0.12 <= replay_frac <= 0.40


# --------------------------------------------------------------------------- Part 9: Exact Reward Math
def test_reward_shaper_exact_math():
    cfg = RewardConfig(use_external_reward=False)
    shaper = DoomRewardShaper(cfg)
    base_obs = {
        "vitals": np.zeros(17, dtype=np.float32),
        "visible_entities": {"mask": np.zeros(32, dtype=np.int8), "entity_type": np.zeros(32, dtype=np.int64)},
    }
    base_obs["vitals"][0] = 50.0
    base_obs["vitals"][1] = 10.0
    base_obs["vitals"][4] = 20.0

    p0 = {
        "x": 0.0, "y": 0.0, "tic": 0, "episode_ticks": 1000,
        "kills": 0, "damage_taken": 0.0, "items": 0, "keys": np.zeros(6),
        "sector_ceiling": np.array([128.0, 0.0, 0.0]),
        "sector_floor": np.array([0.0, 0.0, 0.0]),
        "door_lock": np.array([-1, 0, 1]),
        "exit_reached": False, "dead": False,
    }
    shaper.reset(p0, base_obs)

    # Step 1: 1 kill, 10 dmg, +20 HP, +1 key, unlocked + locked doors opened, moved to new cell, reached exit
    obs1 = copy.deepcopy(base_obs)
    obs1["vitals"][0] = 70.0   # +20 HP
    obs1["vitals"][1] = 30.0   # +20 armor
    obs1["vitals"][4] = 30.0   # +10 ammo
    p1 = copy.deepcopy(p0)
    p1.update({
        "x": 150.0, "y": 0.0, "tic": 500, "kills": 1, "damage_taken": 10.0,
        "items": 2, "keys": np.array([1.0, 0, 0, 0, 0, 0]),
        "sector_ceiling": np.array([128.0, 64.0, 64.0]),
        "exit_reached": True,
    })
    bd = shaper.compute(p0, p1, obs1, 1.1, True, False, {})
    assert math.isclose(bd.kill, cfg.kill_bonus, rel_tol=1e-6)
    assert math.isclose(bd.damage_taken, -10.0 * cfg.damage_taken_penalty, rel_tol=1e-6)
    assert math.isclose(bd.health_gain, 20.0 * cfg.health_gain_bonus, rel_tol=1e-6)
    assert math.isclose(bd.armor_gain, 20.0 * cfg.armor_gain_bonus, rel_tol=1e-6)
    assert math.isclose(bd.ammo_gain, 10.0 * cfg.ammo_gain_bonus, rel_tol=1e-6)
    assert math.isclose(bd.key_pickup, cfg.key_pickup_bonus, rel_tol=1e-6)
    assert math.isclose(bd.item_pickup, 2.0 * cfg.item_pickup_bonus, rel_tol=1e-6)
    assert math.isclose(bd.door_progress, cfg.door_open_bonus + cfg.locked_door_open_bonus, rel_tol=1e-6)
    assert math.isclose(bd.exploration, cfg.exploration_bonus, rel_tol=1e-6)
    assert math.isclose(bd.exit_bonus, cfg.exit_bonus + 0.5 * cfg.exit_time_efficiency_bonus, rel_tol=1e-6)

    # Step 2: Same cell and already-opened doors must yield 0 duplicate exploration/door bonus
    bd2 = shaper.compute(p1, {**p1, "exit_reached": False}, obs1, 0.0, False, False, {})
    assert bd2.door_progress == 0.0
    assert bd2.exploration == 0.0


# --------------------------------------------------------------------------- Part 10 & 13: Corrupted Weights & Checkpoints
def test_corrupted_and_missing_weights_and_checkpoints(tmp_path: Path):
    obs_sp, act_sp = observation_space(), action_space()

    with pytest.raises(FileNotFoundError):
        DoomAgent(obs_sp, act_sp, "cpu", weights_path=tmp_path / "missing.pt")

    bad_wt = tmp_path / "corrupt.pt"
    bad_wt.write_bytes(b"not a valid torch file")
    with pytest.raises(RuntimeError):
        DoomAgent(obs_sp, act_sp, "cpu", weights_path=bad_wt)

    mgr = CheckpointManager(tmp_path / "ckpts", keep_last_k=2)
    for step in (100, 200, 300):
        mgr.save(
            model_state={"w": torch.zeros(2)},
            optimizer_state={},
            curriculum_state=None,
            metadata=CheckpointMetadata(step=step, update=step // 100, episodes=1, stage_id=1, val_score=0.0),
        )
    assert len(list((tmp_path / "ckpts").glob("ckpt_step_*.pt"))) == 2

    bad_ckpt = tmp_path / "ckpts" / "bad.pt"
    bad_ckpt.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError):
        mgr.load(bad_ckpt)
