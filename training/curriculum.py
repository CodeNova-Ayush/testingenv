"""Metric-driven 6-stage curriculum scheduler for DOOM-MIND.

Prevents catastrophic forgetting by mixing earlier task categories into later
stages and advances stages based on measured rolling metrics rather than fixed
episode counts alone.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from environments.map_registry import MapEntry, MapRegistry
from environments.procedural_maps import GENERATORS, generate_map_spec, write_grid_wad
from environments.vector_env import EnvSlotSpec


@dataclass(frozen=True)
class StageSpec:
    stage_id: int
    name: str
    primary_categories: tuple[str, ...]
    replay_categories: tuple[str, ...]
    replay_prob: float
    min_difficulty: int
    max_difficulty: int
    min_episodes: int
    target_exit_rate: float
    target_survival_rate: float
    target_mean_kills: float = 0.0
    target_key_rate: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.replay_prob <= 1.0):
            raise ValueError(f"replay_prob must be in [0, 1], got {self.replay_prob}")
        if self.min_difficulty > self.max_difficulty:
            raise ValueError(f"min_difficulty ({self.min_difficulty}) > max_difficulty ({self.max_difficulty})")
        if self.min_episodes < 1:
            raise ValueError(f"min_episodes must be >= 1, got {self.min_episodes}")
        if not (0.0 <= self.target_exit_rate <= 1.0):
            raise ValueError(f"target_exit_rate must be in [0, 1], got {self.target_exit_rate}")
        if not (0.0 <= self.target_survival_rate <= 1.0):
            raise ValueError(f"target_survival_rate must be in [0, 1], got {self.target_survival_rate}")
        if not self.primary_categories:
            raise ValueError("primary_categories cannot be empty")


DEFAULT_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id=1,
        name="Basic Movement & Combat",
        primary_categories=("combat", "navigation"),
        replay_categories=(),
        replay_prob=0.0,
        min_difficulty=1,
        max_difficulty=2,
        min_episodes=30,
        target_exit_rate=0.45,
        target_survival_rate=0.60,
        target_mean_kills=0.5,
    ),
    StageSpec(
        stage_id=2,
        name="Enemy Survival & Item Collection",
        primary_categories=("combat",),
        replay_categories=("navigation",),
        replay_prob=0.20,
        min_difficulty=1,
        max_difficulty=3,
        min_episodes=40,
        target_exit_rate=0.50,
        target_survival_rate=0.65,
        target_mean_kills=1.0,
    ),
    StageSpec(
        stage_id=3,
        name="Corridor & Multi-Room Navigation",
        primary_categories=("navigation", "exploration"),
        replay_categories=("combat",),
        replay_prob=0.20,
        min_difficulty=1,
        max_difficulty=4,
        min_episodes=50,
        target_exit_rate=0.50,
        target_survival_rate=0.65,
    ),
    StageSpec(
        stage_id=4,
        name="Multi-Room Exploration & Backtracking",
        primary_categories=("exploration",),
        replay_categories=("combat", "navigation"),
        replay_prob=0.25,
        min_difficulty=2,
        max_difficulty=4,
        min_episodes=60,
        target_exit_rate=0.45,
        target_survival_rate=0.65,
    ),
    StageSpec(
        stage_id=5,
        name="Keycard & Locked-Door Progression",
        primary_categories=("progression",),
        replay_categories=("combat", "navigation", "exploration"),
        replay_prob=0.25,
        min_difficulty=1,
        max_difficulty=4,
        min_episodes=80,
        target_exit_rate=0.40,
        target_survival_rate=0.60,
        target_key_rate=0.55,
    ),
    StageSpec(
        stage_id=6,
        name="Full Gauntlet",
        primary_categories=("gauntlet",),
        replay_categories=("combat", "navigation", "exploration", "progression"),
        replay_prob=0.30,
        min_difficulty=2,
        max_difficulty=5,
        min_episodes=100,
        target_exit_rate=0.50,
        target_survival_rate=0.60,
    ),
)


@dataclass
class CurriculumConfig:
    window_size: int = 40
    seed: int = 42
    initial_stage: int = 1
    randomize_episode_seeds: bool = True
    splits: tuple[str, ...] = ("train",)
    stages: tuple[StageSpec, ...] = field(default_factory=lambda: DEFAULT_STAGES)
    procedural_domain_rand_prob: float = 0.0
    procedural_wad_dir: str = "/tmp/doom_mind_domain_rand"
    procedural_seed_min: int = 100000

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if not self.stages:
            raise ValueError("stages cannot be empty")
        if not (1 <= self.initial_stage <= len(self.stages)):
            raise ValueError(f"initial_stage must be in [1, {len(self.stages)}], got {self.initial_stage}")
        if not (0.0 <= self.procedural_domain_rand_prob <= 1.0):
            raise ValueError(
                f"procedural_domain_rand_prob must be in [0, 1], got {self.procedural_domain_rand_prob}"
            )


class CurriculumScheduler:
    """Metric-driven curriculum sampler over a validated `MapRegistry`."""

    def __init__(self, registry: MapRegistry, config: CurriculumConfig | None = None):
        self.registry = registry
        self.cfg = config or CurriculumConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.stage_idx = max(0, min(len(self.cfg.stages) - 1, self.cfg.initial_stage - 1))
        self.episodes_in_stage = 0
        self.total_episodes = 0
        self.history: list[dict[str, Any]] = []

        w = self.cfg.window_size
        self._exits: deque[float] = deque(maxlen=w)
        self._survivals: deque[float] = deque(maxlen=w)
        self._kills: deque[float] = deque(maxlen=w)
        self._keys: deque[float] = deque(maxlen=w)
        self._rewards: deque[float] = deque(maxlen=w)
        self._proc_slot_seq: dict[int, int] = {}

    @property
    def current_stage(self) -> StageSpec:
        return self.cfg.stages[self.stage_idx]

    def sample_slot_spec(self, slot_idx: int = 0) -> EnvSlotSpec:
        stage = self.current_stage
        use_replay = bool(stage.replay_categories) and (self.rng.random() < stage.replay_prob)
        cats = stage.replay_categories if use_replay else stage.primary_categories
        ep_seed = int(self.rng.integers(0, 2**31 - 1)) if self.cfg.randomize_episode_seeds else slot_idx

        proc_cats = [c for c in cats if c in GENERATORS]
        if (
            self.cfg.procedural_domain_rand_prob > 0.0
            and proc_cats
            and self.rng.random() < self.cfg.procedural_domain_rand_prob
        ):
            cat = str(proc_cats[int(self.rng.integers(0, len(proc_cats)))])
            diff = int(self.rng.integers(stage.min_difficulty, stage.max_difficulty + 1))
            proc_seed = int(self.rng.integers(self.cfg.procedural_seed_min, 10_000_000))
            spec = generate_map_spec(cat, seed=proc_seed, difficulty=diff, split="train")
            grid = spec.grid
            angle = spec.player_angle
            # Domain-randomize spawn orientation & spatial symmetry without altering underlying map seed pool
            if bool(self.rng.integers(0, 2)):
                grid = [row[::-1] for row in grid]
                if angle in (0, 180):
                    angle = (180 - angle) % 360
            rot_k = int(self.rng.integers(0, 4))
            if rot_k > 0:
                arr = np.array([list(r) for r in grid])
                arr = np.rot90(arr, k=rot_k)
                grid = ["".join(row) for row in arr.tolist()]
                angle = (angle + 90 * rot_k) % 360
            seq = self._proc_slot_seq.get(slot_idx, 0)
            self._proc_slot_seq[slot_idx] = seq + 1
            wad_path = Path(self.cfg.procedural_wad_dir) / f"slot_{slot_idx}_{seq % 4}.wad"
            write_grid_wad(
                wad_path,
                grid,
                cell_size=spec.cell_size,
                player_angle=angle,
                theme_idx=spec.theme_idx,
            )
            ticks_by_cat = {
                "combat": 1800,
                "navigation": 2100,
                "exploration": 2800,
                "progression": 3500,
                "gauntlet": 4200,
            }
            return EnvSlotSpec(
                wad=str(wad_path),
                map_name="MAP01",
                episode_ticks=ticks_by_cat.get(cat, 2100),
                seed=ep_seed,
            )

        pool = self.registry.filter(
            categories=list(cats),
            splits=list(self.cfg.splits),
            min_difficulty=stage.min_difficulty,
            max_difficulty=stage.max_difficulty,
            validated_only=True,
        )
        if not pool:
            # Graceful fallback within splits if difficulty filter is narrow
            pool = self.registry.filter(
                categories=list(cats),
                splits=list(self.cfg.splits),
                validated_only=True,
            )
        if not pool:
            pool = self.registry.filter(splits=list(self.cfg.splits), validated_only=True)
        if not pool:
            raise RuntimeError("No validated training maps found in MapRegistry")

        entry: MapEntry = pool[int(self.rng.integers(0, len(pool)))]
        return EnvSlotSpec(
            wad=entry.wad_path,
            map_name=entry.map_name,
            episode_ticks=entry.episode_ticks,
            seed=ep_seed,
        )

    def record_episode(
        self,
        *,
        exit_reached: bool,
        dead: bool,
        kills: int = 0,
        keys_collected: int = 0,
        episode_reward: float = 0.0,
    ) -> dict[str, Any]:
        """Update rolling metrics and promote stage if promotion criteria are satisfied."""
        self.episodes_in_stage += 1
        self.total_episodes += 1
        self._exits.append(1.0 if exit_reached else 0.0)
        self._survivals.append(0.0 if dead else 1.0)
        self._kills.append(float(max(0, int(kills))))
        self._keys.append(1.0 if keys_collected > 0 else 0.0)
        rew = float(episode_reward) if np.isfinite(episode_reward) else 0.0
        self._rewards.append(rew)

        metrics = self.metrics()
        promoted = False
        stage = self.current_stage
        if (
            self.stage_idx < len(self.cfg.stages) - 1
            and self.episodes_in_stage >= stage.min_episodes
            and len(self._exits) >= min(self.cfg.window_size, stage.min_episodes)
        ):
            ok = (
                metrics["exit_rate"] >= stage.target_exit_rate
                and metrics["survival_rate"] >= stage.target_survival_rate
                and metrics["mean_kills"] >= stage.target_mean_kills
                and metrics["key_rate"] >= stage.target_key_rate
            )
            if ok:
                self.history.append(
                    {
                        "from_stage": stage.stage_id,
                        "to_stage": self.cfg.stages[self.stage_idx + 1].stage_id,
                        "total_episodes": self.total_episodes,
                        **metrics,
                    }
                )
                self.stage_idx += 1
                self.episodes_in_stage = 0
                self._exits.clear()
                self._survivals.clear()
                self._kills.clear()
                self._keys.clear()
                self._rewards.clear()
                promoted = True

        return {"promoted": promoted, "stage_id": self.current_stage.stage_id, **metrics}

    def metrics(self) -> dict[str, float]:
        def _mean(d: deque[float]) -> float:
            return float(sum(d) / len(d)) if d else 0.0

        return {
            "stage_id": float(self.current_stage.stage_id),
            "episodes_in_stage": float(self.episodes_in_stage),
            "total_episodes": float(self.total_episodes),
            "exit_rate": _mean(self._exits),
            "survival_rate": _mean(self._survivals),
            "mean_kills": _mean(self._kills),
            "key_rate": _mean(self._keys),
            "mean_reward": _mean(self._rewards),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_idx": self.stage_idx,
            "episodes_in_stage": self.episodes_in_stage,
            "total_episodes": self.total_episodes,
            "exits": list(self._exits),
            "survivals": list(self._survivals),
            "kills": list(self._kills),
            "keys": list(self._keys),
            "rewards": list(self._rewards),
            "history": list(self.history),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.stage_idx = int(state["stage_idx"])
        self.episodes_in_stage = int(state["episodes_in_stage"])
        self.total_episodes = int(state["total_episodes"])
        self._exits = deque(state.get("exits", []), maxlen=self.cfg.window_size)
        self._survivals = deque(state.get("survivals", []), maxlen=self.cfg.window_size)
        self._kills = deque(state.get("kills", []), maxlen=self.cfg.window_size)
        self._keys = deque(state.get("keys", []), maxlen=self.cfg.window_size)
        self._rewards = deque(state.get("rewards", []), maxlen=self.cfg.window_size)
        self.history = list(state.get("history", []))
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]
