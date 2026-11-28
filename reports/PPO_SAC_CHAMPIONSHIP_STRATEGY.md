# DOOM-MIND — Championship PPO & SAC Optimization Strategy

**Commit:** `cdc3a0b` (`main` + local uncommitted Championship PPO/SAC suite)  
**Primary Constraints ([ENV/CONTRACT](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/docs/CONTRACT.md), [EVALUATION.md](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/docs/EVALUATION.md)):** Unseen random maps across 4 Tiers, `MultiBinary(9)`, offline `DoomAgent`, `2 GB VRAM / 8 GB RAM / 1 CPU thread / <=40 ms per step`.

---

## 1. Strategic Architecture for Both Algorithms

| Design Pillar | PPO (`models/actor_critic.py`, `algorithms/ppo.py`) | Joint-Discrete SAC (`models/sac_networks.py`, `algorithms/sac.py`) |
| --- | --- | --- |
| **Action Space** | Coherent `action_mode="structured"` (`3+3+3` Categorical motion/turn axes + `3` Bernoulli triggers = `12` logits -> `MultiBinary(9)`) | Exact Joint Categorical over all `216` coherent non-self-canceling `MultiBinary(9)` action vectors (`3×3×3×2×2×2`) |
| **Sensory Front-End** | `CircularRayEncoder` (64×360° circular Conv1d) + `EntityAttentionEncoder` (32-slot masked attention) + `VitalsEncoder` + gated `MultimodalFusion` | Exact same ego-centric encoders (`CircularRayEncoder` + `EntityAttentionEncoder` + `VitalsEncoder` + `MultimodalFusion`) |
| **Temporal Memory** | `SpatialMemoryCore` (GRU + per-env `done_mask` reset; chunk BPTT with contiguous `seq_len=32`) | `SpatialMemoryCore` (GRU inside Actor & Twin Qs; boundary-safe `RecurrentSequenceReplayBuffer` with `burn_in=4`, `seq_len=16`, exact truncation `final_obs`) |
| **Stability & Exploration** | Clipped policy + clipped value loss (`clip_vloss`), GAE (`gamma=0.995`, `lam=0.95`), optional RND (`coef=0.004`, delayed warmup) | Twin Critics `Q1/Q2`, Polyak targets (`tau=0.005`), SmoothL1 TD loss, auto-tuned $\alpha$ (`target_entropy = 0.45 ln 216`) |

---

## 2. Generalization-First Training Distribution & Domain Fix

1. **Eliminated Static-Map Memorization:** Extended `CurriculumScheduler` ([training/curriculum.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/training/curriculum.py)) with `procedural_domain_rand_prob=0.65` using a 4-slot ring-buffered WAD generator (`seed >= 100,000`) plus random mirror flips and 4-cardinal spawn rotations (`0°, 90°, 180°, 270°`), paired with `35%` curated/Freedoom2 `train` maps.
2. **Contract-Aligned Door & Combat Shaping ([training/rewards.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/training/rewards.py)):**
   - Added `door_reverse_penalty` to penalize bouncing moving doors shut (`CONTRACT.md` §3).
   - Balanced `wasted_ammo_penalty=0.005`, `revisit_cell_penalty=0.012`, `door_open_bonus=4.5`, `locked_door_open_bonus=15.0`, `key_pickup_bonus=15.0`, `exit_bonus=40.0`.
3. **Colab Tesla T4 Execution ([DOOM_MIND_TRAINING.ipynb](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/notebooks/DOOM_MIND_TRAINING.ipynb)):**
   - Updated Cell 3 for Python `3.10–3.12` CUDA-safe `env/` installation and Cell 10 for multi-million-step `--algo ppo` and `--algo sac` runs with Google Drive resumability.

