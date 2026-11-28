# DOOM-MIND — Final Failure Analysis

**Evaluated Weights:** `submission/weights/model.pt` (`doom_mind_recurrent_v1`, `416,224` parameters, `hidden_dim=160`, `action_mode="structured"`, `368,640` cumulative PPO steps across Phases 1–4, winning `val` checkpoint `ckpt_step_000352256.pt`).  
**Evaluation Run:** `evaluation/full_gameplay_test.py` across all `26` validation (`15`) and held-out test (`11`) maps (`seed=0`, `device=cpu`, deterministic `DoomAgent`).  
**Companion Data:** [PER_MAP_EVALUATION.csv](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/reports/PER_MAP_EVALUATION.csv) and [TIER_EVALUATION_SUMMARY.csv](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/reports/TIER_EVALUATION_SUMMARY.csv).

---

## 1. Before vs. After Resolution Summary

| Metric (`26` Maps: `15 val` + `11 test`) | Initial `12.8k` Bernoulli+RND | Final `368.6k` Structured PPO (`ckpt_step_000352256`) |
| --- | :---: | :---: |
| **`val` Exit Rate** | `0 / 15` (`0.0%`) | **`6 / 15` (`40.0%`)** |
| **`test` Exit Rate** | `0 / 11` (`0.0%`) | **`3 / 11` (`27.3%`)** |
| **Tier 1 Combat Exit Rate** | `0 / 6` (`0.0%`) | **`5 / 6` (`83.3%`, `4/4` procedural)** |
| **Tier 2 Exploration Exit Rate** | `0 / 5` (`0.0%`) | **`2 / 5` (`40.0%`, incl. `vd_my_way_home`)** |
| **Tier 2 Navigation Exit Rate** | `0 / 4` (`0.0%`) | **`2 / 4` (`50.0%`, `60.25` cells)** |
| **Doors Opened (`val` + `test`)** | `0` | **`13` (`6 val + 7 test`)** |
| **Keys Collected (`val` + `test`)** | `0` | **`1` (`proc_progression_test_01`)** |
| **Unique Cells Mean (`val` / `test`)** | `3.47` / `3.45` | **`34.53` / `33.18`** |
| **Stuck Rate Mean (`val` / `test`)** | `0.912` / `0.946` | **`0.195` / `0.270`** |

---

## 2. Root Causes Diagnosed & Fixed

1. **Conflicting 9-Way Bernoulli Action Space (FIXED):** Independent `Bernoulli(9)` heads simultaneously pressed `MOVE_FORWARD + MOVE_BACKWARD` or `TURN_LEFT + TURN_RIGHT`, canceling motion and spamming `SELECT_NEXT_WEAPON` (`ammo_spent = 0`). Added `action_mode="structured"` in [models/actor_critic.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/models/actor_critic.py) with mutually exclusive 3-way Categoricals (`fb`, `lr`, `turn`) + 3 Bernoullis (`ATTACK`, `USE`, `SELECT_NEXT_WEAPON`) + `step_action` inference in [submission/agent.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/submission/agent.py).
2. **Entropy Dominance & Early RND Noise (FIXED):** `ent_coef=0.02` exceeded `pg_loss` on the 12-logit head and pushed the policy back toward uniform random; short-horizon RND drowned early navigation signals. Lowered `ent_coef` (`0.004–0.006`), disabled RND during early CPU phases, and added PPO value clipping in [algorithms/ppo.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/algorithms/ppo.py).
3. **Resume Learning-Rate Bug (FIXED):** `RecurrentPPOTrainer` restored old optimizer state (`lr = 1e-5`) without re-applying `cfg.learning_rate` on `resume=True`. Fixed in [algorithms/ppo.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/algorithms/ppo.py#L229-L230).
4. **Circle-Looping Reward Trap (FIXED):** `move_progress_bonus` (`+0.008/step`) exceeded `time_penalty` (`-0.002/step`), rewarding running in tight 4-cell loops. Replaced with `revisit_cell_penalty` and `wasted_ammo_penalty` in [training/rewards.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/training/rewards.py), immediately breaking room loops (`unique_cells` rose `10x`).

---

## 3. Remaining Failure Modes (Why Tier 3/4 Locked-Door Unlocks Are Still `0`)

1. **Passive Firing Regression on Final `ckpt_step_000352256` (`wasted_ammo_penalty` vs Combat):** Notice in [PER_MAP_EVALUATION.csv](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/reports/PER_MAP_EVALUATION.csv) that `wasted_ammo_penalty=0.02` curbed blind wall-firing (`attack_fraction` fell from `1.0` to `0.00–0.28`), improving stealth/survival (`100%` on procedural combat & `60.25` cells on navigation), **but suppressed aggressive shooting on `vd_deadly_corridor` (`attack_fraction=0.0`, died in `26` steps) and inside `proc_progression_*` guard rooms (`0/5` survived on Tier 3)**.
2. **Incomplete Multi-Step Key → Backtrack → Locked-Door Chain:** The agent now routinely opens initial doors (`13` total doors opened across Tiers 2–4, up to `78` unique cells on `fd2_map04` and `64` cells on `proc_gauntlet_test_01`) and collected `1` keycard on `proc_progression_test_01`, but `368,640` steps across `884` total episodes (~`13` episodes/map across 66 maps, only `70` episodes in Curriculum Stage 3) is still ~5–10x shorter than needed for reliable long-horizon keycard backtracking + locked-door unlocking (`0` unlocked locally).
3. **Aggressive `USE` Side Effect in Empty Corridors:** To open doors without training on GPU longer, `use_fraction` rose to `0.60–0.98` in corridors; on `proc_exploration_test_00` (`7` cells, `stuck_rate=0.956`), the agent stalled near a corner.

---

## 4. Next Steps to Reach `90+` Competition Score on Google Colab Tesla T4

1. **Train `2M–4M` steps on Colab Tesla T4 (`cuda`):** Run `training/train_optimized.py --total-steps 3000000 --num-envs 16 --device cuda` with `wasted_ammo_penalty=0.005` (so `ATTACK` remains reactive on `vd_deadly_corridor` and `proc_progression` enemies) and delayed RND (`warmup_steps=100000`).
2. **Re-run Multi-Seed Verification & Linux Docker Check:** Verify Tier 3 & 4 exits, key pickups, and locked-door unlocks on `val` & `test` across `--seeds 0 1 2`, then run `python validate.py --docker`, track `submission/weights/model.pt` via `git-lfs`, remove template `Dockerfile`, and commit & push when ready.
