"""Permitted training-only reward shaping for DOOM-MIND.

Uses `doom_env`'s external reward and `env.privileged_state()` (explicitly
permitted for training-only reward shaping per `docs/CONTRACT.md` §7).
Never exposes privileged state in agent observations and is never imported
during evaluation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from doom_env import spaces as S

from environments.interfaces import RewardBreakdown


@dataclass
class RewardConfig:
    """Configurable coefficients for training reward shaping."""

    # External reward toggle (doom_env returns +1 exit, -1 death, +0.1/kill)
    use_external_reward: bool = False
    external_scale: float = 1.0

    # Combat & survival
    kill_bonus: float = 1.5
    damage_taken_penalty: float = 0.025
    health_gain_bonus: float = 0.015
    armor_gain_bonus: float = 0.01
    ammo_gain_bonus: float = 0.005

    # Progression & items
    key_pickup_bonus: float = 3.5
    item_pickup_bonus: float = 0.15
    door_open_bonus: float = 0.6
    locked_door_open_bonus: float = 3.0

    # Exploration & movement
    exploration_bonus: float = 0.06
    exploration_cell_size: float = 96.0
    max_exploration_cells: int = 250
    stagnation_window: int = 12
    stagnation_min_dist: float = 12.0
    stagnation_penalty: float = 0.02
    time_penalty: float = 0.002
    move_progress_bonus: float = 0.0
    wall_bump_penalty: float = 0.0
    enemy_aim_bonus: float = 0.0
    revisit_cell_penalty: float = 0.0
    wasted_ammo_penalty: float = 0.0
    door_reverse_penalty: float = 0.0
    use_spam_penalty: float = 0.0
    locked_door_nokey_penalty: float = 0.0

    # Terminal outcomes
    exit_bonus: float = 10.0
    exit_time_efficiency_bonus: float = 2.0
    death_penalty: float = 3.0


class DoomRewardShaper:
    """Stateful per-environment reward shaper."""

    def __init__(self, config: RewardConfig | None = None):
        self.cfg = config or RewardConfig()
        self._visited_cells: set[tuple[int, int]] = set()
        self._opened_doors: set[int] = set()
        self._pos_history: deque[tuple[float, float]] = deque(maxlen=self.cfg.stagnation_window)
        self._prev_vitals: np.ndarray | None = None
        self._prev_xy: tuple[float, float] | None = None

    def reset(self, privileged_state: dict[str, Any], obs: dict[str, Any]) -> None:
        self._visited_cells.clear()
        self._opened_doors.clear()
        self._pos_history.clear()
        cell = self._to_cell(privileged_state["x"], privileged_state["y"])
        self._visited_cells.add(cell)
        x0, y0 = float(privileged_state["x"]), float(privileged_state["y"])
        self._pos_history.append((x0, y0))
        self._prev_xy = (x0, y0)
        self._prev_vitals = np.asarray(obs["vitals"], dtype=np.float32).copy()

    def _to_cell(self, x: float, y: float) -> tuple[int, int]:
        s = self.cfg.exploration_cell_size
        return (int(np.floor(x / s)), int(np.floor(y / s)))

    def compute(
        self,
        prev_privileged: dict[str, Any],
        curr_privileged: dict[str, Any],
        obs: dict[str, Any],
        external_reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> RewardBreakdown:
        cfg = self.cfg
        ext = float(external_reward) * cfg.external_scale if cfg.use_external_reward else 0.0

        # 1. Kills
        dkills = max(0, int(curr_privileged["kills"]) - int(prev_privileged["kills"]))
        r_kill = dkills * cfg.kill_bonus

        # 2. Damage taken & health/armor/ammo deltas
        ddmg = max(0.0, float(curr_privileged["damage_taken"]) - float(prev_privileged["damage_taken"]))
        r_dmg = -min(ddmg, 100.0) * cfg.damage_taken_penalty

        curr_vitals = np.asarray(obs["vitals"], dtype=np.float32)
        prev_vitals = self._prev_vitals if self._prev_vitals is not None else curr_vitals

        dhp = max(0.0, float(curr_vitals[S.VITALS_INDEX["health"]]) - float(prev_vitals[S.VITALS_INDEX["health"]]))
        darmor = max(0.0, float(curr_vitals[S.VITALS_INDEX["armor"]]) - float(prev_vitals[S.VITALS_INDEX["armor"]]))
        dammo = max(0.0, float(curr_vitals[4:8].sum()) - float(prev_vitals[4:8].sum()))

        r_hp = min(dhp, 100.0) * cfg.health_gain_bonus
        r_armor = min(darmor, 100.0) * cfg.armor_gain_bonus
        r_ammo = min(dammo, 100.0) * cfg.ammo_gain_bonus

        # 3. Keys & items
        dkeys = max(0.0, float(curr_privileged["keys"].sum()) - float(prev_privileged["keys"].sum()))
        r_key = dkeys * cfg.key_pickup_bonus

        ditems = max(0, int(curr_privileged["items"]) - int(prev_privileged["items"]))
        r_item = ditems * cfg.item_pickup_bonus

        # 4. Door progression (detect newly raised door sectors via privileged sector heights)
        r_door = 0.0
        ceil = curr_privileged.get("sector_ceiling")
        prev_ceil = prev_privileged.get("sector_ceiling")
        floor = curr_privileged.get("sector_floor")
        locks = curr_privileged.get("door_lock")
        if ceil is not None and floor is not None and locks is not None:
            door_indices = np.flatnonzero(locks >= 0)
            for sid in door_indices:
                sid_int = int(sid)
                if (
                    cfg.door_reverse_penalty > 0.0
                    and prev_ceil is not None
                    and float(ceil[sid_int]) < float(prev_ceil[sid_int]) - 2.0
                    and float(prev_ceil[sid_int]) - float(floor[sid_int]) < 72.0
                ):
                    r_door -= cfg.door_reverse_penalty
                if sid_int in self._opened_doors:
                    continue
                if float(ceil[sid_int]) - float(floor[sid_int]) >= 32.0:
                    self._opened_doors.add(sid_int)
                    if int(locks[sid_int]) > 0:
                        r_door += cfg.locked_door_open_bonus
                    else:
                        r_door += cfg.door_open_bonus

        # 5. Spatial exploration & stagnation check
        x, y = float(curr_privileged["x"]), float(curr_privileged["y"])
        cell = self._to_cell(x, y)
        r_explore = 0.0
        is_new_cell = False
        if cell not in self._visited_cells and len(self._visited_cells) < cfg.max_exploration_cells:
            self._visited_cells.add(cell)
            r_explore = cfg.exploration_bonus
            is_new_cell = True

        # 5b. Dense ego-centric movement, wall-avoidance, and enemy-aim shaping (optional, 0 by default)
        r_dense = 0.0
        step_disp = (
            float(np.hypot(x - self._prev_xy[0], y - self._prev_xy[1]))
            if self._prev_xy is not None
            else 0.0
        )
        self._prev_xy = (x, y)

        if cfg.move_progress_bonus > 0.0 and step_disp >= 3.0:
            r_dense += cfg.move_progress_bonus * min(1.0, step_disp / 16.0)

        mask = obs["visible_entities"]["mask"].astype(bool)
        etypes = obs["visible_entities"]["entity_type"][mask]
        enemy_ids = {S.ENTITY_TYPES.index(n) for n in ("enemy_melee", "enemy_hitscan", "enemy_projectile")}
        fighting = any(int(t) in enemy_ids for t in etypes)

        if cfg.revisit_cell_penalty > 0.0 and not is_new_cell and not fighting and not (terminated or truncated):
            r_dense -= cfg.revisit_cell_penalty

        if cfg.wasted_ammo_penalty > 0.0 and not fighting and dkills == 0:
            ammo_dropped = max(0.0, float(prev_vitals[4:8].sum()) - float(curr_vitals[4:8].sum()))
            if ammo_dropped > 0.0:
                r_dense -= cfg.wasted_ammo_penalty * min(ammo_dropped, 4.0)

        if cfg.use_spam_penalty > 0.0 and not (terminated or truncated):
            act = info.get("action")
            use_idx = S.BUTTONS.index("USE")
            if act is not None and len(act) > use_idx and int(act[use_idx]) != 0:
                prev_act = info.get("prev_action")
                held_use = prev_act is not None and len(prev_act) > use_idx and int(prev_act[use_idx]) != 0
                door_ahead = False
                rays = obs.get("rays")
                if rays is not None:
                    rdist = np.asarray(rays["distance"], dtype=np.float32)
                    rhit = np.asarray(rays["hit_type"], dtype=np.int64)
                    front_idx = (0, 1, 2, 3, 61, 62, 63)
                    door_ahead = any(int(rhit[j]) in (2, 3) and float(rdist[j]) < 0.16 for j in front_idx)
                # Penalize blind mid-room USE or holding USE=1 continuously (ViZDoom triggers USE only on 0->1)
                if held_use or not door_ahead:
                    r_dense -= cfg.use_spam_penalty

        if cfg.locked_door_nokey_penalty > 0.0 and not (terminated or truncated) and float(curr_vitals[8:14].sum()) < 0.5:
            rays = obs.get("rays")
            if rays is not None:
                rdist = np.asarray(rays["distance"], dtype=np.float32)
                rhit = np.asarray(rays["hit_type"], dtype=np.int64)
                locked_close = any(int(rhit[j]) == 3 and float(rdist[j]) < 0.14 for j in (0, 1, 2, 62, 63))
                if locked_close:
                    act = info.get("action")
                    use_idx = S.BUTTONS.index("USE")
                    pressing_use = act is not None and len(act) > use_idx and int(act[use_idx]) != 0
                    if pressing_use or step_disp < 3.0:
                        r_dense -= cfg.locked_door_nokey_penalty

        if cfg.wall_bump_penalty > 0.0 and not (terminated or truncated) and step_disp < 1.5 and not fighting:
            rays = obs.get("rays")
            if rays is not None:
                rdist = np.asarray(rays["distance"], dtype=np.float32)
                front_min = float(min(rdist[0], rdist[1], rdist[-1]))
                if front_min < 0.07:
                    r_dense -= cfg.wall_bump_penalty

        if cfg.enemy_aim_bonus > 0.0 and fighting:
            feats = obs["visible_entities"].get("features")
            if feats is not None:
                e_feats = np.asarray(feats, dtype=np.float32)[mask]
                enemy_cos = [float(f[2]) for f, t in zip(e_feats, etypes) if int(t) in enemy_ids]
                if enemy_cos:
                    best_cos = max(enemy_cos)
                    if best_cos > 0.75:
                        r_dense += cfg.enemy_aim_bonus * ((best_cos - 0.75) / 0.25)

        self._pos_history.append((x, y))
        r_stag = 0.0
        if len(self._pos_history) == cfg.stagnation_window and not (terminated or truncated):
            ox, oy = self._pos_history[0]
            disp = float(np.hypot(x - ox, y - oy))
            if disp < cfg.stagnation_min_dist and not fighting:
                r_stag = -cfg.stagnation_penalty

        # 6. Terminal bonuses/penalties & step cost
        r_exit = 0.0
        if curr_privileged.get("exit_reached"):
            frac_left = max(0.0, 1.0 - float(curr_privileged["tic"]) / max(1, int(curr_privileged["episode_ticks"])))
            r_exit = cfg.exit_bonus + cfg.exit_time_efficiency_bonus * frac_left

        r_death = -cfg.death_penalty if curr_privileged.get("dead") else 0.0
        r_time = -cfg.time_penalty

        self._prev_vitals = curr_vitals.copy()

        total = (
            ext
            + r_kill
            + r_dmg
            + r_hp
            + r_armor
            + r_ammo
            + r_key
            + r_item
            + r_door
            + r_explore
            + r_exit
            + r_death
            + r_stag
            + r_dense
            + r_time
        )
        return RewardBreakdown(
            total=float(total),
            external=float(ext),
            kill=float(r_kill),
            damage_taken=float(r_dmg),
            health_gain=float(r_hp),
            armor_gain=float(r_armor),
            ammo_gain=float(r_ammo),
            key_pickup=float(r_key),
            item_pickup=float(r_item),
            door_progress=float(r_door),
            exploration=float(r_explore),
            exit_bonus=float(r_exit),
            death_penalty=float(r_death),
            stagnation_penalty=float(r_stag),
            time_penalty=float(r_time),
        )
