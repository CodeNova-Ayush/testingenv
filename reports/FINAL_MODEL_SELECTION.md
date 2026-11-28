# DOOM-MIND — Final Model Selection Report

**Selection Protocol:** Strictly ranked all PPO, SAC, BC, Critic-Warmed `BC -> PPO`, and RGB Multimodal candidates using the validation (`val`, `15` maps) composite evaluation score (exits, keycards, doors, locked-door unlocks, kills, exploration cells, survival), **never** selecting on held-out `test`.

---

## 1. Validation Ranking (`val`, `15` Maps, `seed=0`)

*(Evaluated with the unified `evaluate_checkpoint` validation formula: `100*exit + 20*keys + 5*doors + 15*locked_doors + 5*kills + 0.5*cells - 15*dead`)*

| Rank | Candidate | Pipeline | `val` Score | `val` Exits | `val` Survival | `val` Kills | `val` Doors / Keys / Unlocks | Status |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **1** | **`BC_RGB_PPO_v2`** (`16k`) | `BCV4_PPO_8k` -> `BC_RGB` (`170`-ep + peek-locked) -> `16,384`-step clean RGB PPO (`balanced`, `ent=0.001`, `locked_door_nokey_penalty=0`) | **`101.033`** | **`53.3%` (`8/15`)** | **`100.0%`** | `2.467` | `12 / 4 / 3` | **SELECTED -> [model.pt](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/submission/weights/model.pt)** |
| 2 | `BC_RGB_PPO_v3` (`40k`) | `BC_RGB_PPO_v2 (16k)` -> `championship` Stage-2 continuation (`40,960` steps) | `94.633` | `53.3%` (`8/15`) | `86.7%` | `2.400` | `10 / 3 / 2` | Saved in [ppo_bc_rgb_ppo_v3.pt](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/checkpoints/ppo/best/ppo_bc_rgb_ppo_v3.pt) |
| 3 | `BCV4_PPO_8k` (prior) | Non-RGB `BC_V4` -> `8,192`-step PPO polish | `79.700` | `46.7%` (`7/15`) | `93.3%` | `1.933` | `9 / 1 / 1` | Preserved in [ppo_bcv4_8k_champion.pt](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/checkpoints/ppo/best/ppo_bcv4_8k_champion.pt) |
| 4 | `BC_RGB` | Partial fusion transfer (`98` exact + `3` partial) + `170`-ep RGB BC (`use_pos_recall=0.937`) | `75.867` | `26.7%` (`4/15`) | `93.3%` | **`2.800`** | **`13 / 5 / 5`** | Saved in [ppo_bc_rgb.pt](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/checkpoints/ppo/best/ppo_bc_rgb.pt) |
| 5 | `BC_RGB_PPO` (`57k`) | `BC_RGB` -> `57k` `championship` PPO with `locked_door_nokey_penalty=0.08`, `ent=0.006` | `69.667` | `26.7%` (`4/15`) | `100.0%` | `2.467` | `11 / 3 / 0` | Diagnostic (penalizing locked doors suppressed unlocks) |
| 6 | `BC_V3` | Non-RGB `BC_Init_94ep` -> `169`-ep Gauntlet-weighted BC | `66.367` | `33.3%` (`5/15`) | `86.7%` | `2.200` | `11 / 2 / 2` | Preserved in [ppo_bc_v3.pt](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/checkpoints/ppo/best/ppo_bc_v3.pt) |

---

## 2. Selected Submission Architecture & Key Milestones (`BC_RGB_PPO_v2`)

- **Model Class:** `DoomMindActorCritic` (`doom_mind_recurrent_v1`, `477,233` params, `use_rgb=True`, `visual_dim=64`, `action_mode="structured"`, `hidden_dim=160`)
- **`two_rooms.wad` (`smoke`):** **EXIT REACHED in `200` steps** (vs `352` previously), `1` door opened, `1` kill (`0.3s` of `21.0s` budget)
- **Held-Out Unseen `test` (`11` maps):** **`72.7%` (`8/11`) exits**, **`100.0%` (`11/11`) survival**, `5` keys, `12` doors, `5` locked-door unlocks — including **`2/2` (`100%`) exits on procedural `proc_gauntlet_test_00` & `proc_gauntlet_test_01`**
- **Unseen `val + test` (`26` maps):** **`61.5%` (`16/26`) exits**, **`100.0%` (`26/26`) survival**, **`100.0%` (`6/6`) Tier 1 Combat exits**, **`100.0%` (`5/5`) Tier 2 Multi-Room Exploration exits**, `40.0%` (`2/5`) Tier 3 Progression exits, `33.3%` (`2/6`) Tier 4 Gauntlet exits
- **All `66` Maps Combined:** **`33/66` (`50.0%`) exits**, **`63/66` (`95.5%`) survival**, `62` doors opened, `17` keys collected, `16` locked doors unlocked, `1.43–1.44 ms` mean latency (`1.48–1.52 ms` p95)
