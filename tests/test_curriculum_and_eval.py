"""Tests for map registry, curriculum promotion, reward shaping, checkpointing, and evaluation."""

from pathlib import Path

import numpy as np

from environments.env_factory import make_doom_env
from environments.map_registry import MapRegistry
from environments.procedural_maps import generate_map_spec, verify_grid_solvable
from evaluation.evaluate import evaluate_checkpoint
from training.checkpoints import CheckpointManager, CheckpointMetadata
from training.curriculum import CurriculumConfig, CurriculumScheduler
from training.rewards import DoomRewardShaper, RewardConfig


def test_map_registry_train_val_test_separation():
    reg = MapRegistry.load()
    train_seeds = {e.seed for e in reg.filter(splits=["train"]) if e.seed is not None}
    val_seeds = {e.seed for e in reg.filter(splits=["val"]) if e.seed is not None}
    test_seeds = {e.seed for e in reg.filter(splits=["test"]) if e.seed is not None}
    assert train_seeds.isdisjoint(val_seeds)
    assert train_seeds.isdisjoint(test_seeds)
    assert val_seeds.isdisjoint(test_seeds)
    for cat in ("combat", "navigation", "exploration", "progression", "gauntlet"):
        assert len(reg.filter(categories=[cat], splits=["train"])) >= 1
        assert len(reg.filter(categories=[cat], splits=["val"])) >= 1


def test_procedural_maps_solvable():
    for cat in ("combat", "navigation", "exploration", "progression", "gauntlet"):
        spec = generate_map_spec(cat, seed=1234, difficulty=3, split="train")
        assert verify_grid_solvable(spec.grid), f"{cat} map not solvable"


def test_reward_shaper_tracks_exploration_and_items():
    shaper = DoomRewardShaper(RewardConfig())
    env = make_doom_env("maps/two_rooms.wad", "MAP01", episode_ticks=160, render_buffers=False, reward_shaper=shaper)
    obs, info = env.reset(seed=0)
    assert "privileged_state" in info
    total_explore = 0.0
    for _ in range(25):
        action = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
        obs, rew, term, trunc, info = env.step(action)
        bd = info["reward_breakdown"]
        total_explore += bd.exploration
        assert np.isfinite(rew)
        if term or trunc:
            break
    assert total_explore >= 0.0
    env.close()


def test_curriculum_metric_promotion_and_state_roundtrip():
    reg = MapRegistry.load()
    sched = CurriculumScheduler(reg, CurriculumConfig(window_size=10, initial_stage=1))
    assert sched.current_stage.stage_id == 1

    # Fail to advance when exit_rate is 0 even after many episodes
    for _ in range(35):
        res = sched.record_episode(exit_reached=False, dead=True, kills=0)
    assert res["stage_id"] == 1

    # Meet promotion criteria (exit_rate >= 0.45, survival >= 0.60, kills >= 0.5)
    promoted = False
    for _ in range(15):
        res = sched.record_episode(exit_reached=True, dead=False, kills=2)
        if res["promoted"]:
            promoted = True
            break
    assert promoted and sched.current_stage.stage_id == 2

    state = sched.state_dict()
    sched2 = CurriculumScheduler(reg, CurriculumConfig(window_size=10, initial_stage=1))
    sched2.load_state_dict(state)
    assert sched2.current_stage.stage_id == 2
    assert sched2.total_episodes == sched.total_episodes


def test_checkpoint_save_and_resume(tmp_path: Path):
    mgr = CheckpointManager(tmp_path / "ckpts")
    dummy = {"w": np.zeros((4, 4), dtype=np.float32)}
    mgr.save(
        model_state=dummy,
        optimizer_state={"lr": 3e-4},
        curriculum_state={"stage_idx": 1, "episodes_in_stage": 5, "total_episodes": 35},
        metadata=CheckpointMetadata(step=256, update=2, episodes=35, stage_id=2, val_score=1.5),
    )
    loaded = mgr.load()
    assert loaded["metadata"]["step"] == 256
    assert (tmp_path / "ckpts" / "best.pt").is_file() or (tmp_path / "ckpts" / "best.pkl").is_file()


def test_evaluation_pipeline_on_val_split():
    report = evaluate_checkpoint(splits=("val",), seeds=(0,), max_maps=2, device="cpu")
    assert report["overall"]["episodes"]["count"] == 2.0
    assert report["overall"]["mean_latency_ms"]["mean"] < 40.0
