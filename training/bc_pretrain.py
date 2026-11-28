"""Training-only Behavioral Cloning (`BC`) expert demo collector & pretrainer -> PPO warm-start.

Strictly uses `train`-split / disjoint `seed >= 100,000` procedural maps (with
mirror flips and 90° rotations) and `env.privileged_state()` **only inside `training/`**
to teach `DoomMindActorCritic` (`submission/agent.py` stays 100% pure neural inference):
  1. Keycard -> Locked-Door backtracking progression (`USE` 0->1 single-step edge tap).
  2. Never reversing an opening door (`10`-tick cooldown after `USE=1`).
  3. Burst-tapping pistol `ATTACK` (avoiding continuous pistol spread) & enemy aiming.
  4. Multi-room exploration & exit completion.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from doom_env import spaces as S

from environments.env_factory import make_doom_env, safe_close
from environments.procedural_maps import DOOR_LOCK_ARGS, ProceduralMapSpec, generate_map_spec, write_grid_wad
from models.actor_critic import ARCHITECTURE_NAME, ActorCriticConfig, DoomMindActorCritic
from models.spatial_memory import SpatialMemoryState
from training.checkpoints import CheckpointManager, CheckpointMetadata
from training.rewards import DoomRewardShaper, RewardConfig

LOCK_TO_KEY = {"R": "r", "B": "b", "Y": "y"}
KEY_CHARS = {"r", "b", "y"}
DOOR_CHARS = {"D", "R", "B", "Y"}
ENEMY_ENTITY_TYPES = {S.ENTITY_TYPES.index(n) for n in ("enemy_melee", "enemy_hitscan", "enemy_projectile")}
BUTTON_INDEX = {name: i for i, name in enumerate(S.BUTTONS)}


def _transform_spec(spec: ProceduralMapSpec, rng: np.random.Generator) -> tuple[list[str], int]:
    """Apply train-only mirror flip and 0/90/180/270 rotation matching `CurriculumScheduler`."""
    grid = list(spec.grid)
    angle = int(spec.player_angle)
    if bool(rng.integers(0, 2)):
        grid = [row[::-1] for row in grid]
        if angle in (0, 180):
            angle = (180 - angle) % 360
    rot_k = int(rng.integers(0, 4))
    if rot_k > 0:
        arr = np.array([list(r) for r in grid])
        arr = np.rot90(arr, k=rot_k)
        grid = ["".join(row) for row in arr.tolist()]
        angle = (angle + 90 * rot_k) % 360
    return grid, angle


def _world_to_cell(x: float, y: float, rows: int, cols: int, cell_size: int) -> tuple[int, int]:
    c = max(0, min(cols - 1, int(math.floor(x / cell_size))))
    r = max(0, min(rows - 1, int(math.floor(rows - (y / cell_size)))))
    return (r, c)


def _cell_to_world(r: int, c: int, rows: int, cell_size: int) -> tuple[float, float]:
    return ((c + 0.5) * cell_size, (rows - (r + 0.5)) * cell_size)


def _bfs_path(
    grid: list[str],
    start: tuple[int, int],
    goals: set[tuple[int, int]],
    owned_keys: set[str],
) -> list[tuple[int, int]] | None:
    rows, cols = len(grid), len(grid[0])
    if start in goals:
        return [start]
    q = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or (nr, nc) in parent:
                continue
            ch = grid[nr][nc]
            if ch == "#":
                continue
            if ch in LOCK_TO_KEY and LOCK_TO_KEY[ch] not in owned_keys:
                continue
            parent[(nr, nc)] = (r, c)
            if (nr, nc) in goals:
                path = []
                cur: tuple[int, int] | None = (nr, nc)
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            q.append((nr, nc))
    return None


def _encode_structured_action(fb: int, lr: int, turn: int, attack: int, use: int, next_weapon: int = 0) -> np.ndarray:
    """Convert structured axes into `MultiBinary(9)` action array matching `doom_env.spaces.BUTTONS`."""
    act = np.zeros(9, dtype=np.int8)
    if fb == 1:
        act[BUTTON_INDEX["MOVE_FORWARD"]] = 1
    elif fb == 2:
        act[BUTTON_INDEX["MOVE_BACKWARD"]] = 1
    if lr == 1:
        act[BUTTON_INDEX["MOVE_LEFT"]] = 1
    elif lr == 2:
        act[BUTTON_INDEX["MOVE_RIGHT"]] = 1
    if turn == 1:
        act[BUTTON_INDEX["TURN_LEFT"]] = 1
    elif turn == 2:
        act[BUTTON_INDEX["TURN_RIGHT"]] = 1
    act[BUTTON_INDEX["ATTACK"]] = int(attack)
    act[BUTTON_INDEX["USE"]] = int(use)
    act[BUTTON_INDEX["SELECT_NEXT_WEAPON"]] = int(next_weapon)
    return act


def collect_teacher_trajectories(
    *,
    num_episodes: int = 200,
    seed: int = 999,
    categories: tuple[str, ...] = (
        "navigation",
        "navigation",
        "navigation",
        "gauntlet",
        "gauntlet",
        "gauntlet",
        "exploration",
        "exploration",
        "progression",
        "progression",
        "combat",
    ),
    recovery_noise_prob: float = 0.0,
    include_rgb: bool = False,
    peek_locked_prob: float = 0.40,
    wad_dir: str = "/tmp/doom_mind_bc_wads",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect successful & rich `train`-only teacher demonstrations inside real `doom_env`."""
    rng = np.random.default_rng(seed)
    tmp_dir = Path(wad_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, Any]] = []
    stats = {"attempted": 0, "kept": 0, "exited": 0, "keys_collected": 0, "doors_opened": 0, "locked_unlocked": 0}
    ticks_by_cat = {"combat": 1400, "navigation": 1800, "exploration": 2400, "progression": 3200, "gauntlet": 4000}

    for ep_i in range(num_episodes):
        cat = str(categories[ep_i % len(categories)])
        diff = int(rng.integers(1, 6 if cat == "gauntlet" else 5))
        proc_seed = int(rng.integers(200_000, 9_000_000))
        spec = generate_map_spec(cat, seed=proc_seed, difficulty=diff, split="train")
        grid, angle = _transform_spec(spec, rng)
        rows, cols = len(grid), len(grid[0])

        wad_path = tmp_dir / f"bc_{ep_i % 4}.wad"
        write_grid_wad(wad_path, grid, cell_size=spec.cell_size, player_angle=angle, theme_idx=spec.theme_idx)

        exit_cells = {(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "E"}
        key_cells = {(r, c): grid[r][c] for r in range(rows) for c in range(cols) if grid[r][c] in KEY_CHARS}
        health_cells = {(r, c) for r in range(rows) for c in range(cols) if grid[r][c] in ("h", "H")}
        locked_approach_cells = {
            (r + dr, c + dc)
            for r in range(rows)
            for c in range(cols)
            if grid[r][c] in LOCK_TO_KEY
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= r + dr < rows and 0 <= c + dc < cols and grid[r + dr][c + dc] == "."
        }
        peek_locked_first = bool(locked_approach_cells and key_cells and (rng.random() < peek_locked_prob))

        shaper = DoomRewardShaper(
            RewardConfig(
                use_external_reward=True,
                external_scale=0.5,
                kill_bonus=4.0,
                damage_taken_penalty=0.02,
                key_pickup_bonus=20.0,
                door_open_bonus=6.0,
                locked_door_open_bonus=25.0,
                exploration_bonus=0.30,
                exit_bonus=45.0,
                exit_time_efficiency_bonus=8.0,
                death_penalty=2.5,
                time_penalty=0.006,
            )
        )
        env = make_doom_env(
            wad_path,
            "MAP01",
            episode_ticks=ticks_by_cat[cat],
            render_buffers=include_rgb,
            reward_shaper=shaper,
        )
        stats["attempted"] += 1
        try:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            owned_keys: set[str] = set()
            collected_key_cells: set[tuple[int, int]] = set()
            door_cooldown = 0
            prev_use = 0
            attack_phase = 0
            stagnation_steps = 0
            prev_pos = None
            max_keys = 0.0
            opened_doors: set[int] = set()
            unlocked_doors: set[int] = set()
            peeked_locked = not peek_locked_first

            ep_obs: list[dict[str, Any]] = []
            ep_act: list[np.ndarray] = []
            ep_rew: list[float] = []

            for step_t in range(ticks_by_cat[cat] // 4):
                priv = env.unwrapped.privileged_state()
                x, y, ang = float(priv["x"]), float(priv["y"]), float(priv["angle"])
                pr, pc = _world_to_cell(x, y, rows, cols, spec.cell_size)

                # Sync key ownership from grid cell + privileged keys array
                if (pr, pc) in key_cells and (pr, pc) not in collected_key_cells:
                    collected_key_cells.add((pr, pc))
                    owned_keys.add(key_cells[(pr, pc)])
                if float(priv["keys"].sum()) > max_keys:
                    max_keys = float(priv["keys"].sum())
                    # Unlock nearest key char if triggered slightly before center
                    for (kr, kc), kch in key_cells.items():
                        wx, wy = _cell_to_world(kr, kc, rows, spec.cell_size)
                        if math.hypot(wx - x, wy - y) < spec.cell_size * 1.1:
                            owned_keys.add(kch)

                # Track doors opened / unlocked
                ceil = priv.get("sector_ceiling")
                floor = priv.get("sector_floor")
                locks = priv.get("door_lock")
                if ceil is not None and floor is not None and locks is not None:
                    for sid in np.flatnonzero(locks >= 0):
                        sid_i = int(sid)
                        if float(ceil[sid_i]) - float(floor[sid_i]) >= 32.0:
                            opened_doors.add(sid_i)
                            if int(locks[sid_i]) > 0:
                                unlocked_doors.add(sid_i)

                if prev_pos is not None and math.hypot(x - prev_pos[0], y - prev_pos[1]) < 2.0:
                    stagnation_steps += 1
                else:
                    stagnation_steps = 0
                prev_pos = (x, y)

                # Optionally peek locked door first with 0 keys -> demonstrate turning away toward keycard!
                path = None
                if not peeked_locked and not owned_keys:
                    rdist_chk = np.asarray(obs["rays"]["distance"], dtype=np.float32)
                    rhit_chk = np.asarray(obs["rays"]["hit_type"], dtype=np.int64)
                    if any(int(rhit_chk[j]) == 3 and float(rdist_chk[j]) < 0.16 for j in (0, 1, 2, 62, 63)) or (pr, pc) in locked_approach_cells or step_t > 90:
                        peeked_locked = True
                    else:
                        path = _bfs_path(grid, (pr, pc), locked_approach_cells, owned_keys)
                        if path is None:
                            peeked_locked = True

                # Pick target via BFS: Exit if reachable, else required uncollected keycard
                if path is None:
                    path = _bfs_path(grid, (pr, pc), exit_cells, owned_keys)
                if path is None:
                    rem_keys = {pos for pos, _ in key_cells.items() if pos not in collected_key_cells}
                    if rem_keys:
                        path = _bfs_path(grid, (pr, pc), rem_keys, owned_keys)
                if path is None and health_cells and float(priv["health"]) < 60.0:
                    path = _bfs_path(grid, (pr, pc), health_cells, owned_keys)

                # Collinear lookahead: never skip path[1] on a 90-degree maze corner (prevents wall corner clipping!)
                if path and len(path) >= 3:
                    d1 = (path[1][0] - path[0][0], path[1][1] - path[0][1])
                    d2 = (path[2][0] - path[1][0], path[2][1] - path[1][1])
                    wp = path[2] if d1 == d2 else path[1]
                elif path and len(path) > 1:
                    wp = path[1]
                else:
                    wp = (pr, pc)
                tx, ty = _cell_to_world(wp[0], wp[1], rows, spec.cell_size)
                target_ang = math.degrees(math.atan2(ty - y, tx - x))
                ang_err = ((target_ang - ang + 180.0) % 360.0) - 180.0

                # Check visible enemies
                mask = obs["visible_entities"]["mask"].astype(bool)
                etypes = obs["visible_entities"]["entity_type"][mask]
                efeats = obs["visible_entities"]["features"][mask]
                enemy_targets = [
                    (float(f[0]), float(f[1]), float(f[2]))
                    for t, f in zip(etypes, efeats)
                    if int(t) in ENEMY_ENTITY_TYPES and float(f[0]) < 3.2
                ]
                enemy_targets.sort(key=lambda item: item[0])

                # Check front rays for nearby closed/locked doors
                rdist = np.asarray(obs["rays"]["distance"], dtype=np.float32)
                rhit = np.asarray(obs["rays"]["hit_type"], dtype=np.int64)
                front_idx = (0, 1, 2, 3, 61, 62, 63)
                front_door_close = any(int(rhit[j]) in (2, 3) and float(rdist[j]) < 0.125 for j in front_idx)
                next_cell_is_door = False
                if path and len(path) > 1:
                    nr, nc = path[1]
                    if grid[nr][nc] in DOOR_CHARS:
                        next_cell_is_door = True
                if path and len(path) > 2:
                    nr2, nc2 = path[2]
                    if grid[nr2][nc2] in DOOR_CHARS:
                        next_cell_is_door = True

                # Decide controls
                fb, lr, turn, attack, use = 1, 0, 0, 0, 0

                if enemy_targets:
                    edist, esin, ecos = enemy_targets[0]
                    # Aim smoothly toward nearest visible enemy
                    if esin > 0.14:
                        turn = 1  # TURN_LEFT (+angle)
                    elif esin < -0.14:
                        turn = 2  # TURN_RIGHT (-angle)
                    elif ecos < 0.0:
                        turn = 1 if esin >= 0 else 2
                    # Burst-tap ATTACK (prevents continuous pistol spread!) when aligned
                    if ecos > 0.80:
                        attack = 1 if (attack_phase % 2 == 0 or edist < 0.45) else 0
                        attack_phase += 1
                    # Keep strafing/advancing carefully; stop slightly back if close melee
                    if edist < 0.35:
                        fb = 2 if stagnation_steps < 12 else 0
                        lr = 1 if (step_t // 8) % 2 == 0 else 2
                    else:
                        fb = 1 if abs(ang_err) < 85.0 else 0
                        lr = 1 if ((step_t // 10) % 2 == 0 and edist < 1.5) else (2 if edist < 1.5 else 0)
                else:
                    if ang_err > 11.0:
                        turn = 1
                    elif ang_err < -11.0:
                        turn = 2
                    # Turn cleanly before walking forward on sharp 90-degree maze corners
                    fb = 1 if abs(ang_err) < 45.0 else 0
                    # Lateral wall-clearance check using left/right rays so doorways/mazes never catch shoulders
                    left_clear = float(min(rdist[6], rdist[8], rdist[10]))
                    right_clear = float(min(rdist[54], rdist[56], rdist[58]))
                    if left_clear < 0.055 and right_clear > 0.08:
                        lr = 2
                    elif right_clear < 0.055 and left_clear > 0.08:
                        lr = 1
                    if stagnation_steps >= 4:
                        lr = 1 if (step_t // 5) % 2 == 0 else 2
                        if float(rdist[0]) < 0.075 and not front_door_close:
                            fb = 2

                # Clean 1-step 0->1 rising-edge USE tap ONLY at doors with 12-step cooldown
                if door_cooldown > 0:
                    door_cooldown -= 1
                    use = 0
                elif (front_door_close or (next_cell_is_door and stagnation_steps >= 2)) and prev_use == 0:
                    use = 1
                    door_cooldown = 12

                act = _encode_structured_action(fb, lr, turn, attack, use, next_weapon=0)
                obs_rec: dict[str, Any] = {
                    "rays": {"distance": obs["rays"]["distance"].copy(), "hit_type": obs["rays"]["hit_type"].copy()},
                    "visible_entities": {
                        "features": obs["visible_entities"]["features"].copy(),
                        "entity_type": obs["visible_entities"]["entity_type"].copy(),
                        "mask": obs["visible_entities"]["mask"].copy(),
                    },
                    "vitals": obs["vitals"].copy(),
                }
                if include_rgb and "rgb" in obs:
                    obs_rec["rgb"] = obs["rgb"].copy()
                ep_obs.append(obs_rec)
                ep_act.append(act)
                prev_use = use

                exec_act = act
                if (
                    recovery_noise_prob > 0.0
                    and use == 0
                    and not enemy_targets
                    and not front_door_close
                    and ep_i % 2 == 1
                    and rng.random() < recovery_noise_prob
                ):
                    exec_act = _encode_structured_action(1, int(rng.choice([0, 1, 2])), int(rng.choice([0, 1, 2])), 0, 0, 0)
                    prev_use = 0

                obs, step_rew, terminated, truncated, _info = env.step(exec_act)
                ep_rew.append(float(step_rew))
                if terminated or truncated:
                    break

            fpriv = env.unwrapped.privileged_state()
            exited = bool(fpriv.get("exit_reached", False))
            stats["exited"] += int(exited)
            stats["keys_collected"] += len(collected_key_cells)
            stats["doors_opened"] += len(opened_doors)
            stats["locked_unlocked"] += len(unlocked_doors)
            if exited or len(unlocked_doors) > 0 or (len(collected_key_cells) > 0 and not bool(fpriv.get("dead", False))):
                # Compute discounted empirical return targets G_t for critic warmup
                rets = np.zeros(len(ep_rew), dtype=np.float32)
                g_acc = 0.0
                for idx_t in range(len(ep_rew) - 1, -1, -1):
                    g_acc = ep_rew[idx_t] + 0.995 * g_acc
                    rets[idx_t] = g_acc
                episodes.append({"obs": ep_obs, "actions": np.asarray(ep_act, dtype=np.int8), "returns": rets, "category": cat})
                stats["kept"] += 1
        finally:
            safe_close(env)

    return episodes, stats


def pretrain_bc_from_demos(
    episodes: list[dict[str, Any]],
    *,
    model_cfg: ActorCriticConfig | None = None,
    init_weights: str | Path | None = None,
    epochs: int = 18,
    seq_len: int = 32,
    batch_seqs: int = 16,
    lr: float = 4e-4,
    seed: int = 42,
    device: str = "cpu",
    checkpoint_dir: str | Path = "checkpoints/ppo/experiments/ppo_bc_pretrain",
    export_path: str | Path = "checkpoints/ppo/best/ppo_bc_init.pt",
) -> dict[str, Any]:
    """Train `DoomMindActorCritic` with recurrent sequence Behavioral Cloning and export PPO-resumable ckpt."""
    if not episodes:
        raise RuntimeError("No teacher episodes collected for Behavioral Cloning")

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    mcfg = model_cfg or ActorCriticConfig(
        ray_dim=96,
        entity_dim=80,
        vitals_dim=48,
        fusion_dim=160,
        hidden_dim=160,
        use_gru=True,
        use_episodic_memory=False,
        action_mode="structured",
    )
    policy = DoomMindActorCritic(mcfg).to(dev)
    if init_weights is not None and Path(init_weights).is_file():
        bundle = torch.load(init_weights, map_location=dev, weights_only=False)
        sd = bundle.get("model_state", bundle)
        cur_sd = policy.state_dict()
        partial_keys = 0
        exact_keys = 0
        for k, v in sd.items():
            if k not in cur_sd:
                continue
            tgt = cur_sd[k]
            if v.shape == tgt.shape:
                tgt.copy_(v)
                exact_keys += 1
            elif k.startswith("fusion.") and v.ndim == tgt.ndim:
                # Transfer 3-modality [ray, ent, vit] weights into 4-modality [ray, ent, vit, vis]
                slices = tuple(slice(0, min(a, b)) for a, b in zip(v.shape, tgt.shape))
                if k == "fusion.mix.0.weight" and tgt.shape[1] > v.shape[1]:
                    tgt[:, v.shape[1] :].mul_(0.25)
                elif k == "fusion.gate_net.0.weight" and tgt.shape[0] > v.shape[0]:
                    tgt[v.shape[0] :, :].zero_()
                tgt[slices].copy_(v[slices])
                partial_keys += 1
        policy.load_state_dict(cur_sd, strict=True)
        print(f"Loaded init weights from {init_weights}: exact={exact_keys}, partial_fusion={partial_keys}")

    # Slice episodes into fixed `seq_len` chunks with exact validity masks + return targets
    chunks: list[tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]] = []
    for ep in episodes:
        obs_list = ep["obs"]
        act_arr = ep["actions"]
        ret_arr = ep.get("returns", np.zeros(len(obs_list), dtype=np.float32))
        n = len(obs_list)
        for s in range(0, n, seq_len):
            e = min(n, s + seq_len)
            sub_obs = obs_list[s:e]
            sub_act = act_arr[s:e]
            sub_ret = ret_arr[s:e]
            valid = np.ones(len(sub_obs), dtype=np.float32)
            chunks.append((sub_obs, sub_act, sub_ret, valid))

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)

    # Compute structured axis targets directly from MultiBinary(9) teacher actions
    def collate_batch(batch_chunks: list[tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]]):
        bsz = len(batch_chunks)
        max_t = seq_len
        r_dist = np.zeros((max_t, bsz, 64), dtype=np.float32)
        r_hit = np.zeros((max_t, bsz, 64), dtype=np.int64)
        e_feat = np.zeros((max_t, bsz, S.MAX_ENTITIES, len(S.ENTITY_FEATURES)), dtype=np.float32)
        e_type = np.zeros((max_t, bsz, S.MAX_ENTITIES), dtype=np.int64)
        e_mask = np.zeros((max_t, bsz, S.MAX_ENTITIES), dtype=np.float32)
        vit = np.zeros((max_t, bsz, len(S.VITALS_FIELDS)), dtype=np.float32)
        rgb_buf = np.zeros((max_t, bsz, 3, 120, 160), dtype=np.float32) if mcfg.use_rgb else None
        acts = np.zeros((max_t, bsz, 9), dtype=np.int8)
        rets = np.zeros((max_t, bsz), dtype=np.float32)
        masks = np.zeros((max_t, bsz), dtype=np.float32)

        for b_idx, (o_list, a_arr, r_arr, v_arr) in enumerate(batch_chunks):
            for t_idx, o in enumerate(o_list):
                pre = policy.preprocessor.to_tensors(o, torch.device("cpu"), batched=False)
                r_dist[t_idx, b_idx] = pre["ray_distance"].squeeze(0).numpy()
                r_hit[t_idx, b_idx] = pre["ray_hit_type"].squeeze(0).numpy()
                e_feat[t_idx, b_idx] = pre["entity_features"].squeeze(0).numpy()
                e_type[t_idx, b_idx] = pre["entity_type"].squeeze(0).numpy()
                e_mask[t_idx, b_idx] = pre["entity_mask"].squeeze(0).numpy()
                vit[t_idx, b_idx] = pre["vitals"].squeeze(0).numpy()
                if rgb_buf is not None and "rgb" in pre:
                    rgb_buf[t_idx, b_idx] = pre["rgb"].squeeze(0).numpy()
                acts[t_idx, b_idx] = a_arr[t_idx]
                rets[t_idx, b_idx] = r_arr[t_idx]
                masks[t_idx, b_idx] = v_arr[t_idx]

        obs_tensors: dict[str, torch.Tensor] = {
            "ray_distance": torch.as_tensor(r_dist, device=dev),
            "ray_hit_type": torch.as_tensor(r_hit, device=dev),
            "entity_features": torch.as_tensor(e_feat, device=dev),
            "entity_type": torch.as_tensor(e_type, device=dev),
            "entity_mask": torch.as_tensor(e_mask, device=dev),
            "vitals": torch.as_tensor(vit, device=dev),
        }
        if rgb_buf is not None:
            obs_tensors["rgb"] = torch.as_tensor(rgb_buf, device=dev)

        return (
            obs_tensors,
            torch.as_tensor(acts, device=dev),
            torch.as_tensor(rets, device=dev),
            torch.as_tensor(masks, device=dev),
        )

    batch_index_groups = [list(range(i, min(len(chunks), i + batch_seqs))) for i in range(0, len(chunks), batch_seqs)]
    pre_batches = None if mcfg.use_rgb else [collate_batch([chunks[j] for j in g]) for g in batch_index_groups]

    history = []
    policy.train()
    for ep_idx in range(1, epochs + 1):
        ep_loss = 0.0
        ep_use_acc = []
        if pre_batches is not None:
            order = rng.permutation(len(pre_batches))
            n_batches = len(pre_batches)
        else:
            perm_chunks = rng.permutation(len(chunks))
            epoch_groups = [perm_chunks[i : i + batch_seqs] for i in range(0, len(chunks), batch_seqs)]
            order = range(len(epoch_groups))
            n_batches = len(epoch_groups)
        for b_i in order:
            if pre_batches is not None:
                obs_seq, act_seq, ret_seq, mask_seq = pre_batches[int(b_i)]
            else:
                obs_seq, act_seq, ret_seq, mask_seq = collate_batch([chunks[int(j)] for j in epoch_groups[int(b_i)]])
            t_len, bsz = obs_seq["vitals"].shape[:2]
            flat_obs = {k: v.reshape(t_len * bsz, *v.shape[2:]) for k, v in obs_seq.items()}
            fused = policy.encode_observations(flat_obs).view(t_len, bsz, policy.cfg.fusion_dim)
            init_st = policy.memory.initial_state(bsz, dev)
            mem_seq, _ = policy.memory.forward_sequence(fused, init_st, done_seq=None)
            logits = policy.actor_head(mem_seq)
            values = policy.critic_head(mem_seq).squeeze(-1)

            # Axis targets
            b0, b1 = act_seq[..., 0] > 0, act_seq[..., 1] > 0
            fb_tgt = torch.where(b0 & ~b1, 1, torch.where(b1 & ~b0, 2, 0))
            b2, b3 = act_seq[..., 2] > 0, act_seq[..., 3] > 0
            lr_tgt = torch.where(b2 & ~b3, 1, torch.where(b3 & ~b2, 2, 0))
            b4, b5 = act_seq[..., 4] > 0, act_seq[..., 5] > 0
            turn_tgt = torch.where(b4 & ~b5, 1, torch.where(b5 & ~b4, 2, 0))
            trig_tgt = act_seq[..., 6:9].float()

            m_flat = mask_seq.reshape(-1)
            denom = m_flat.sum().clamp(min=1.0)
            loss_fb = (F.cross_entropy(logits[..., 0:3].reshape(-1, 3), fb_tgt.reshape(-1), reduction="none") * m_flat).sum() / denom
            loss_lr = (F.cross_entropy(logits[..., 3:6].reshape(-1, 3), lr_tgt.reshape(-1), reduction="none") * m_flat).sum() / denom
            loss_turn = (F.cross_entropy(logits[..., 6:9].reshape(-1, 3), turn_tgt.reshape(-1), reduction="none") * m_flat).sum() / denom

            trig_bce = F.binary_cross_entropy_with_logits(logits[..., 9:12], trig_tgt, reduction="none")
            # trig_tgt[..., 0] = ATTACK, trig_tgt[..., 1] = USE, trig_tgt[..., 2] = SELECT_NEXT_WEAPON
            # Up-weight rare 0->1 USE=1 door taps (weight=6.5 on positive USE frames) + burst ATTACK=1 (2.0)
            atk_pos_w = torch.where(trig_tgt[..., 0] > 0.5, 2.0, 1.0)
            use_pos_w = torch.where(trig_tgt[..., 1] > 0.5, 6.5, 1.0)
            loss_atk = (trig_bce[..., 0] * atk_pos_w * mask_seq).sum() / denom
            loss_use = (trig_bce[..., 1] * use_pos_w * mask_seq).sum() / denom
            loss_wpn = (trig_bce[..., 2] * mask_seq).sum() / denom

            loss_critic = (F.smooth_l1_loss(values, ret_seq, reduction="none") * mask_seq).sum() / denom
            loss = loss_fb + loss_lr + loss_turn + loss_atk + 1.5 * loss_use + 0.5 * loss_wpn + 0.02 * loss_critic

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())

            with torch.no_grad():
                use_pred = (logits[..., 10] > 0.0)
                pos_use = (trig_tgt[..., 1] > 0.5) & (mask_seq > 0.5)
                if pos_use.any():
                    ep_use_acc.append(float(use_pred[pos_use].float().mean().item()))

        scheduler.step()

        rec = {
            "epoch": ep_idx,
            "loss": round(ep_loss / max(1, n_batches), 4),
            "use_pos_recall": round(float(np.mean(ep_use_acc)) if ep_use_acc else 0.0, 4),
        }
        history.append(rec)
        if ep_idx in (1, 5, 10, epochs):
            print(f"[BC Epoch {ep_idx}/{epochs}] loss={rec['loss']:.4f} use_pos_recall={rec['use_pos_recall']:.3f}")

    # Save both resumable PPO checkpoint (latest.pt) and inference export
    mgr = CheckpointManager(checkpoint_dir)
    fresh_opt = torch.optim.Adam(policy.parameters(), lr=1.5e-4, eps=1e-5)
    mgr.save(
        model_state=policy.state_dict(),
        optimizer_state={"policy_optimizer": fresh_opt.state_dict()},
        curriculum_state=None,
        metadata=CheckpointMetadata(
            step=0,
            update=0,
            episodes=len(episodes),
            stage_id=1,
            val_score=0.0,
            architecture=ARCHITECTURE_NAME,
            config={"model": policy.export_metadata()["model_config"], "bc_epochs": epochs},
        ),
        is_best=True,
    )
    out = Path(export_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mgr.export_inference_weights(
        policy.state_dict(),
        out,
        metadata=policy.export_metadata(extra={"trained_steps": 0, "bc_episodes": len(episodes), "bc_epochs": epochs}),
    )
    return {"episodes": len(episodes), "chunks": len(chunks), "history": history, "exported": str(out), "checkpoint_dir": str(checkpoint_dir)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Collect train-only BFS teacher demos and pretrain DoomMindActorCritic with BC")
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--hidden-dim", type=int, default=160)
    ap.add_argument("--visual-dim", type=int, default=64)
    ap.add_argument("--use-rgb", action="store_true")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--init-weights", default=None)
    ap.add_argument("--checkpoint-dir", default="checkpoints/ppo/experiments/ppo_bc_pretrain")
    ap.add_argument("--export-path", default="checkpoints/ppo/best/ppo_bc_init.pt")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    episodes, dstats = collect_teacher_trajectories(
        num_episodes=args.episodes,
        seed=args.seed,
        include_rgb=args.use_rgb,
    )
    print("Teacher demo stats:", json.dumps(dstats))
    mcfg = ActorCriticConfig(
        ray_dim=96,
        entity_dim=80,
        vitals_dim=48,
        visual_dim=args.visual_dim if args.use_rgb else 0,
        fusion_dim=args.hidden_dim,
        hidden_dim=args.hidden_dim,
        use_gru=True,
        use_episodic_memory=False,
        use_rgb=args.use_rgb,
        action_mode="structured",
    )
    res = pretrain_bc_from_demos(
        episodes,
        model_cfg=mcfg,
        init_weights=args.init_weights,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        export_path=args.export_path,
    )
    res["demo_stats"] = dstats
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
