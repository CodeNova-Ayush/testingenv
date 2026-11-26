# DOOM-MIND Architecture & Developer Integration Contract

## System Overview

DOOM-MIND separates environment/training/evaluation infrastructure (**Developer 2**) from the neural architecture and RL optimization (**Developer 1**) via clean, typed interfaces in `environments/interfaces.py`.

```
doom_env (ViZDoom 1.3.3, Freedoom2 IWAD, Contract 1.0.0-draft)
   │
   ├── environments/env_factory.py        # Safe wrapper, WAD URI resolver, training reward wrapper
   ├── environments/observation_utils.py  # Schema check, inspection, shared normalization
   ├── environments/vector_env.py         # SyncVectorDoomEnv & SubprocVectorDoomEnv (spawn)
   ├── environments/procedural_maps.py    # Pure-Python UDMF map generator (Categories A-E)
   ├── environments/map_validator.py      # Compatibility & sector-limit validator
   └── environments/map_registry.py       # Train/Val/Test manifest & queryable sampler
          │
          ▼
   training/
   ├── rewards.py                         # Permitted privileged_state() shaping (training-only)
   ├── curriculum.py                      # Metric-driven 6-stage curriculum + replay mixing
   ├── checkpoints.py                     # Resumable local / Google Drive checkpoints + RNG state
   ├── baseline_policy.py                 # Temporary Dev-2 GRU smoke-test baseline
   └── train.py                           # Orchestration runner (auto-detects Dev-1 modules)
          │
          ▼
   submission/
   ├── agent.py                           # Official DoomAgent(__init__, reset, act)
   ├── model.py                           # Zero-training-dep inference loader & preprocessor
   └── weights/                           # Trained weights (Git LFS)
```

## Observation Preprocessing Contract

Both training (`environments/observation_utils.py`) and inference (`submission/model.py`) apply identical deterministic normalization strictly from the official `doom_env` observation dictionary:

| Key | Raw Space | Preprocessed Shape / Dtype | Normalization |
| --- | --- | --- | --- |
| `rays.distance` | `(64,)` `float32` in `[0, 1]` | `ray_distance`: `(64,)` `float32` | `nan_to_num` + `clip(0, 1)` |
| `rays.hit_type` | `(64,)` `MultiDiscrete([6]*64)` | `ray_hit_type`: `(64,)` `int64` | `clip(0, 5)` |
| `visible_entities.features` | `(32, 5)` `float32` | `entity_features`: `(32, 5)` `float32` | dist `[0,4]`, sin/cos `[-1,1]`, rel_vel `/20` clipped `[-5,5]`, masked |
| `visible_entities.entity_type` | `(32,)` `MultiDiscrete([12]*32)` | `entity_type`: `(32,)` `int64` | zeroed when `mask == 0` |
| `visible_entities.mask` | `(32,)` `MultiBinary(32)` | `entity_mask`: `(32,)` `float32` | `{0.0, 1.0}` |
| `vitals` | `(17,)` `float32` | `vitals`: `(17,)` `float32` | HP/armor `/100`, wpn `/7`, ammo `/100`, keys `{0,1}`, vel `/20` |
| `rgb` / `depth` | `(120,160,3)` / `(120,160)` `uint8` | optional `(3,120,160)` / `(1,120,160)` `float32` | `/255.0` when `include_pixels=True` |

## Integration Contract for Developer 1

Developer 1 owns `models/` and `algorithms/`. To integrate seamlessly with `training/train.py`, `evaluation/evaluate.py`, and `submission/agent.py`:

1. **Policy (`models/actor_critic.py`)**:
   - Implement `RecurrentPolicyProtocol` from `environments/interfaces.py`:
     - `initial_state(batch_size, device)`
     - `forward_step(obs_dict, state, done_mask=None, action=None, deterministic=False) -> PolicyOutput`
     - `get_value(obs_dict, state, done_mask=None)`
   - Expose `build_inference_model(metadata: dict, state_dict: dict, device: torch.device)` so `submission/model.py` can load `submission/weights/model.pt` automatically when `metadata["architecture"] != "dev2_baseline_gru"`.
   - Optionally expose `reset_episodic_memory()` if episodic memory buffers are maintained inside the model.

2. **Training (`algorithms/ppo.py`)**:
   - Expose `train_with_infra(cfg: TrainConfig) -> dict` inside `algorithms/ppo.py`. `training/train.py --trainer auto` automatically delegates to it when `models.actor_critic` and `algorithms.ppo` are importable.
   - Reuse `MapRegistry`, `CurriculumScheduler`, `make_vector_env`, `DoomRewardShaper`, and `CheckpointManager` directly without modifying `env/doom_env/`.
