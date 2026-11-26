# DOOM-MIND Training Infrastructure

## 1. Environment Runners

`environments/vector_env.py` provides two vectorized runners over the official `doom_env.make_env`:
- `SyncVectorDoomEnv`: zero-IPC synchronous runner, optimal for `N=1..2` or debugging.
- `SubprocVectorDoomEnv`: `spawn`-context multiprocess worker pool, optimal for `N=2..4` parallel ViZDoom instances alongside GPU policy updates in Google Colab.

Both runners accept a `map_sampler(slot_idx)` callback (connected to `CurriculumScheduler.sample_slot_spec`) that automatically switches maps and randomizes episode seeds upon episode completion.

## 2. Permitted Reward Shaping (`training/rewards.py`)

`DoomRewardShaper` uses `env.privileged_state()` strictly during training (never exposed in observations and never imported by `submission/`). All coefficients are configurable via `RewardConfig`:

- **Combat**: kill bonus (`+1.5`), damage taken penalty (`-0.025/HP`), health gain (`+0.015/HP`), armor gain (`+0.01`), ammo gain (`+0.005`).
- **Progression**: keycard pickup (`+3.5`), item pickup (`+0.15`), unlocked door opened (`+0.6`), locked door unlocked (`+3.0`).
- **Exploration**: first-time `96x96` grid-cell visitation (`+0.06`, capped at 250 cells/episode), stagnation penalty (`-0.02` if displacement `< 12` units over 12 steps without visible enemy), small step cost (`-0.002`).
- **Terminal**: exit reached (`+10.0` + up to `+2.0` time efficiency), death penalty (`-3.0`).

## 3. Metric-Driven 6-Stage Curriculum (`training/curriculum.py`)

| Stage | Focus | Primary Categories | Replay Mix | Promotion Thresholds |
| --- | --- | --- | --- | --- |
| 1 | Basic Movement & Combat | `combat`, `navigation` (diff 1-2) | 0% | `min_ep=30`, `exit>=0.45`, `surv>=0.60`, `kills>=0.5` |
| 2 | Enemy Survival & Items | `combat` (diff 1-3) | 20% `navigation` | `min_ep=40`, `exit>=0.50`, `surv>=0.65`, `kills>=1.0` |
| 3 | Corridor & Multi-Room Nav | `navigation`, `exploration` (diff 1-4) | 20% `combat` | `min_ep=50`, `exit>=0.50`, `surv>=0.65` |
| 4 | Multi-Room Exploration | `exploration` (diff 2-4) | 25% `combat/nav` | `min_ep=60`, `exit>=0.45`, `surv>=0.65` |
| 5 | Keycard & Locked Doors | `progression` (diff 1-4) | 25% earlier | `min_ep=80`, `exit>=0.40`, `surv>=0.60`, `key>=0.55` |
| 6 | Full Gauntlet | `gauntlet` (diff 2-5) | 30% all earlier | Final stage |

## 4. Checkpointing & Colab Execution

`CheckpointManager` (`training/checkpoints.py`) writes `ckpt_step_<N>.pt`, `latest.pt`, `best.pt`, JSON metadata, curriculum state, optimizer state, and Python/NumPy/PyTorch RNG states.

Run locally or in Colab (`notebooks/DOOM_MIND_TRAINING.ipynb`):
```bash
python -m training.train --total-steps 100000 --num-envs 4 --async-workers --checkpoint-dir /content/drive/MyDrive/DOOM_MIND/checkpoints/run1 --resume
```
