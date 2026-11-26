"""Combat, navigation, progression, and latency metrics for DOOM-MIND evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from doom_env import spaces as S


@dataclass
class EpisodeMetrics:
    map_id: str
    category: str
    split: str
    difficulty: int
    seed: int

    # Combat
    kills: int
    damage_taken: float
    dead: bool
    health_remaining: float
    ammo_spent: float
    ammo_efficiency: float

    # Navigation
    steps: int
    unique_cells: int
    revisit_ratio: float
    path_distance: float
    stuck_steps: int
    stuck_rate: float

    # Progression
    keys_collected: int
    doors_opened: int
    locked_doors_opened: int
    exit_reached: bool
    ticks_used: int

    # Efficiency
    reset_ms: float
    first_action_ms: float
    mean_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    param_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EpisodeTracker:
    """Tracks per-step privileged ground truth & agent latencies inside the evaluator."""

    def __init__(
        self,
        *,
        map_id: str,
        category: str,
        split: str,
        difficulty: int,
        seed: int,
        cell_size: float = 96.0,
        stuck_thresh: float = 1.5,
    ):
        self.map_id = map_id
        self.category = category
        self.split = split
        self.difficulty = difficulty
        self.seed = seed
        self.cell_size = cell_size
        self.stuck_thresh = stuck_thresh

        self.visited_cells: set[tuple[int, int]] = set()
        self.opened_doors: set[int] = set()
        self.opened_locked_doors: set[int] = set()
        self.latencies_s: list[float] = []
        self.reset_ms: float = 0.0
        self.steps = 0
        self.stuck_steps = 0
        self.path_distance = 0.0
        self.ammo_spent = 0.0

        self._prev_x: float | None = None
        self._prev_y: float | None = None
        self._prev_ammo: float | None = None

    def start(self, priv: dict[str, Any], obs: dict[str, Any], reset_ms: float) -> None:
        self.reset_ms = reset_ms
        x, y = float(priv["x"]), float(priv["y"])
        self._prev_x, self._prev_y = x, y
        self.visited_cells.add((int(np.floor(x / self.cell_size)), int(np.floor(y / self.cell_size))))
        self._prev_ammo = float(np.sum(obs["vitals"][4:8]))

    def record_step(
        self,
        priv: dict[str, Any],
        obs: dict[str, Any],
        action: np.ndarray,
        latency_s: float,
    ) -> None:
        self.steps += 1
        self.latencies_s.append(float(latency_s))

        x, y = float(priv["x"]), float(priv["y"])
        if self._prev_x is not None and self._prev_y is not None:
            step_dist = float(np.hypot(x - self._prev_x, y - self._prev_y))
            self.path_distance += step_dist
            # Stuck if agent tried to move but barely translated
            tried_move = bool(np.any(action[:4] == 1))
            if tried_move and step_dist < self.stuck_thresh:
                self.stuck_steps += 1
        self._prev_x, self._prev_y = x, y
        self.visited_cells.add((int(np.floor(x / self.cell_size)), int(np.floor(y / self.cell_size))))

        # Ammo spent (negative delta of total ammo reserves, ignoring pickups)
        curr_ammo = float(np.sum(obs["vitals"][4:8]))
        if self._prev_ammo is not None and curr_ammo < self._prev_ammo:
            self.ammo_spent += self._prev_ammo - curr_ammo
        self._prev_ammo = curr_ammo

        # Door progress
        ceil = priv.get("sector_ceiling")
        floor = priv.get("sector_floor")
        locks = priv.get("door_lock")
        if ceil is not None and floor is not None and locks is not None:
            for sid in np.flatnonzero(locks >= 0):
                sid_i = int(sid)
                if float(ceil[sid_i]) - float(floor[sid_i]) >= 32.0:
                    if int(locks[sid_i]) > 0:
                        self.opened_locked_doors.add(sid_i)
                    else:
                        self.opened_doors.add(sid_i)

    def finalize(self, final_priv: dict[str, Any], param_count: int = 0) -> EpisodeMetrics:
        lat_ms = np.array(self.latencies_s, dtype=np.float64) * 1000.0
        first_ms = float(lat_ms[0]) if len(lat_ms) else 0.0
        mean_ms = float(lat_ms.mean()) if len(lat_ms) else 0.0
        p95_ms = float(np.percentile(lat_ms, 95)) if len(lat_ms) else 0.0
        max_ms = float(lat_ms.max()) if len(lat_ms) else 0.0

        kills = int(final_priv.get("kills", 0))
        unique = len(self.visited_cells)
        revisit_ratio = float(self.steps - unique) / max(1, self.steps)
        return EpisodeMetrics(
            map_id=self.map_id,
            category=self.category,
            split=self.split,
            difficulty=self.difficulty,
            seed=self.seed,
            kills=kills,
            damage_taken=float(final_priv.get("damage_taken", 0.0)),
            dead=bool(final_priv.get("dead", False)),
            health_remaining=max(0.0, float(final_priv.get("health", 0.0))),
            ammo_spent=float(self.ammo_spent),
            ammo_efficiency=float(kills) / max(1.0, self.ammo_spent),
            steps=self.steps,
            unique_cells=unique,
            revisit_ratio=max(0.0, revisit_ratio),
            path_distance=float(self.path_distance),
            stuck_steps=self.stuck_steps,
            stuck_rate=float(self.stuck_steps) / max(1, self.steps),
            keys_collected=int(np.sum(final_priv.get("keys", 0))),
            doors_opened=len(self.opened_doors),
            locked_doors_opened=len(self.opened_locked_doors),
            exit_reached=bool(final_priv.get("exit_reached", False)),
            ticks_used=int(final_priv.get("tic", 0)),
            reset_ms=self.reset_ms,
            first_action_ms=first_ms,
            mean_latency_ms=mean_ms,
            p95_latency_ms=p95_ms,
            max_latency_ms=max_ms,
            param_count=param_count,
        )


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> dict[str, dict[str, float]]:
    """Compute mean/std/min/max over numeric fields across a list of episodes."""
    if not episodes:
        return {}
    numeric_fields = [
        "kills",
        "damage_taken",
        "dead",
        "health_remaining",
        "ammo_spent",
        "ammo_efficiency",
        "steps",
        "unique_cells",
        "revisit_ratio",
        "path_distance",
        "stuck_rate",
        "keys_collected",
        "doors_opened",
        "locked_doors_opened",
        "exit_reached",
        "mean_latency_ms",
        "p95_latency_ms",
        "max_latency_ms",
    ]
    out: dict[str, dict[str, float]] = {"episodes": {"count": float(len(episodes))}}
    for field_name in numeric_fields:
        vals = np.array([float(getattr(ep, field_name)) for ep in episodes], dtype=np.float64)
        out[field_name] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out
