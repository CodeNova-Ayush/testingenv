# DOOM-MIND — Problem Statement & Competition Compliance Matrix

Authoritative reference: `docs/CONTRACT.md`, `docs/EVALUATION.md`, `docs/RULES.md`, `docs/SUBMISSION.md`, `env/doom_env/limits.py`, `env/doom_env/spaces.py`, and `validate.py`.

## 1. Mission & Gameplay Requirements

| Requirement | Implementation Status | Evidence / Verification |
| --- | --- | --- |
| Autonomous DOOM gameplay | **Verified (Technical)** | `submission/agent.py::DoomAgent` chooses all actions without human input via `DoomMindActorCritic` |
| Reinforcement learning via interaction | **Verified** | `algorithms/ppo.py::RecurrentPPOTrainer` trains directly via `doom_env` rollouts (`SyncVectorDoomEnv` / `SubprocVectorDoomEnv`) |
| No fixed action scripts / pathfinding | **Verified** | Transitive AST audit of `submission/` and `models/` found 0 hardcoded scripts, 0 `A*`/`Dijkstra`, 0 `atan2` aimbots |
| Zero-shot generalization protocol | **Verified (Infra)** | Disjoint train (`39`), val (`15`), and held-out test (`11`) splits (`0` seed/hash overlaps) |
| Combat & survival | **Partially Demonstrated** | Agent fights & survives on some maps in bounded local CPU runs; full Colab T4 convergence pending |
| Multi-room exploration | **Partially Demonstrated** | Agent traverses rooms/cells on local val/test maps; full 6-stage Colab T4 training pending |
| Keycard & locked-door progression | **Infra & Mechanics Verified; Policy Pending** | Real ViZDoom keycard pickup + locked door + exit mechanics verified on procedural maps; full Tier 3 RL convergence pending Colab T4 training |
| Partial observability (ego-centric only) | **Verified** | Policy consumes only `rays`, `visible_entities`, `vitals`, optional `rgb/depth`; 0 global coordinates |

## 2. Sensory & Action Contract Compliance

| Field / Interface | Official Contract (`env/doom_env/spaces.py`) | DOOM-MIND Implementation | Status |
| --- | --- | --- | --- |
| `rgb` | `Box(0, 255, (120, 160, 3), uint8)` | Optional `VisualEncoder` (`use_rgb`), NHWC→NCHW `/ 255.0` | **PASS** |
| `depth` | `Box(0, 255, (120, 160), uint8)` | Optional `VisualEncoder` (`use_depth`), `/ 255.0` | **PASS** |
| `vitals` | `Box(-inf, inf, (17,), float32)` | `VitalsEncoder` separates weapon slot `Embedding(8, 8)` from continuous/binary fields | **PASS** |
| `rays.distance` | `Box(0, 1, (64,), float32)` | `CircularRayEncoder` projects `(B, 64)` continuous distance | **PASS** |
| `rays.hit_type` | `MultiDiscrete([6] * 64)` | `CircularRayEncoder` uses `Embedding(6, 16)` + circular Conv1D | **PASS** |
| `visible_entities.features` | `Box(-inf, inf, (32, 5), float32)` | `EntityAttentionEncoder` scales & masks invalid slots | **PASS** |
| `visible_entities.entity_type` | `MultiDiscrete([12] * 32)` | `EntityAttentionEncoder` uses `Embedding(12, 16, padding_idx=0)` | **PASS** |
| `visible_entities.mask` | `MultiBinary(32)` | Masked self-attention + masked pooling + `empty_scene_emb` fallback | **PASS** |
| Action space | `MultiBinary(9)` | 9 independent `Bernoulli` logits; `int8` `(9,)` in `{0, 1}` | **PASS** |

## 3. Model, Learning & Submission Requirements

| Requirement | Status | Notes |
| --- | --- | --- |
| Custom sensory encoders + multimodal fusion | **PASS** | `ray_encoder.py`, `entity_encoder.py`, `vitals_encoder.py`, `visual_encoder.py`, `fusion.py` |
| Recurrent spatial memory (GRU ± episodic) | **PASS** | `SpatialMemoryCore` unrolls sequences & resets per-env on `done_mask` and `DoomAgent.reset()` |
| Custom PPO + GAE + Recurrent Rollout Buffer | **PASS** | `algorithms/ppo.py`, `algorithms/gae.py`, `algorithms/rollout_buffer.py` (contiguous sequence chunks, truncation bootstrap) |
| Intrinsic curiosity (RND) | **PASS** | `algorithms/curiosity.py` (frozen target, trainable predictor, running norm, checkpointable) |
| `DoomAgent(__init__, reset, act)` offline | **PASS** | Weights loaded once relative to `submission/weights/`; zero network or training imports |
| Official `validate.py` | **PASS** | Passes multi-map dry run (`~0.9 ms` p50 vs `40 ms` budget) |
| Linux Docker `--docker` + CUDA RTX 3090 VRAM | **BLOCKED** | Local host is macOS ARM64 with Docker daemon stopped and no NVIDIA GPU |
| Git LFS & final repo cleanup (`Dockerfile`, push) | **PENDING** | `git-lfs` CLI missing locally; template `Dockerfile` still present until final submission cleanup; local changes uncommitted |
| Two-page project brief PDF | **PASS** | `docs/DOOM_MIND_Project_Brief.pdf` (verified 2 pages) |
