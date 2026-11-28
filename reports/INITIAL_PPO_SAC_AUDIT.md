# Phase 1 — Initial PPO & SAC Project Audit

**Repository:** `Yugaantar2.0` (`DOOM-MIND`)  
**Git Commit:** `cdc3a0b` (branch `main`, plus local uncommitted Dev-1 & optimization work)  
**Host Environment:** macOS `26.6.2` (`arm64`), Python `3.13.18`, PyTorch `2.15.0` (`cuda=False`, `mps=True`), ViZDoom `1.3.3`

---

## 1. Inventory of Existing Algorithms & Checkpoints

### PPO (`IMPLEMENTED & EXECUTED`)
- **Modules:** [algorithms/ppo.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/algorithms/ppo.py), [algorithms/gae.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/algorithms/gae.py), [algorithms/rollout_buffer.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/algorithms/rollout_buffer.py), [algorithms/curiosity.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/algorithms/curiosity.py), [models/actor_critic.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/models/actor_critic.py), [training/train_optimized.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/training/train_optimized.py).
- **Existing Checkpoints (Preserved under `checkpoints/ppo/previous/`):**
  - `checkpoints/dev1_opt_v1/`: `16,384`-step structured PPO pilot (`best.pt`, `latest.pt`, `train_log.jsonl`).
  - `checkpoints/dev1_opt_v2/`: `368,640`-step 4-phase curriculum run (`best.pt`, `ckpt_step_000352256.pt`, `360448`, `368640`, `latest.pt`, `train_log.jsonl`).
  - `submission/weights/model.pt` (`1,701,947` bytes): `doom_mind_recurrent_v1`, `416,224` params (`hidden_dim=160`, `action_mode="structured"`), exported from `ckpt_step_000352256.pt`.
  - `submission/weights/baseline_model.pt` (`537,901` bytes): Dev-2 smoke baseline (`dev2_baseline_gru`).
- **Measured Baseline (`26` maps: `15 val` + `11 test`, `seed=0`):**
  - `val`: `6/15` (`40.0%`) exits, `60.0%` survival, `0.533` kills/map, `34.53` unique cells, `6` doors opened, `0` keys.
  - `test`: `3/11` (`27.3%`) exits, `63.6%` survival, `0.636` kills/map, `33.18` unique cells, `7` doors opened, `1` key collected (`proc_progression_test_01`).
  - Tiers 1 & 2 reached `83.3%` Combat exits (`5/6`), `40.0%` Exploration exits (`2/5`), and `50.0%` Navigation exits (`2/4`), while Tier 3 & Tier 4 still recorded `0` locked doors unlocked and `0` exits.

### SAC (`MISSING AT INITIAL AUDIT — TO BE IMPLEMENTED & VERIFIED`)
- `grep -rn -i "sac"` confirmed **zero** SAC modules, replay buffers, checkpoints, or configs existed in the initial repository.
- Action space `MultiBinary(9)` (`512` raw combinations, `216` non-self-canceling coherent combinations) requires a valid discrete/factored SAC formulation with Twin Q-networks, target networks, automatic entropy tuning ($\alpha$), and sequence-preserving replay for recurrent memory.

---

## 2. Critical Domain & Contract Findings (`docs/CONTRACT.md` & `environments/procedural_maps.py`)

1. **`USE` Button Rising-Edge & Door-Reversal Mechanic (`docs/CONTRACT.md` §3):**
   - ViZDoom triggers `USE` **only on the `0 -> 1` transition** (holding `USE=1` fires only once), and pressing `USE` again while a door is already opening **reverses/closes the door**.
   - In prior PPO evaluations, `use_fraction` was either `0.0` (never opens doors) or `0.60–0.98` (holding `USE` across steps / bouncing doors shut), directly explaining why Tier 3/4 opened initial doors yet failed to cleanly unlock & pass through doors reliably.
2. **Spawn-Orientation Bias in `procedural_maps.py`:**
   - Curated procedural `combat`, `progression`, and `gauntlet` maps always spawn at `player_angle=0` (facing East). Domain-randomized training must rotate/flip grids and randomize `player_angle in {0, 90, 180, 270}` so policies rely on 360° rays and entity attention rather than absolute map orientation.
3. **Directory Setup Completed:**
   - Preserved prior checkpoints in `checkpoints/ppo/previous/`.
   - Created `checkpoints/{ppo,sac}/{previous,experiments,best}` and `reports/{experiments,evaluations}`.
