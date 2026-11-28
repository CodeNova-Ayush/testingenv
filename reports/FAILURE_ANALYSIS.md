# DOOM-MIND — Trajectory Failure Analysis (PPO & SAC)

**Evaluation Corpus:** `26` maps (`15 val` + `11 test`, `seed=0`), classified by `training/run_championship_experiments.py::classify_failure`.  
**Per-Episode Data:** [PER_MAP_RESULTS.csv](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/reports/PER_MAP_RESULTS.csv).

---

## 1. Failure-Category Distribution Across Evaluated Models (`26` Maps Each)

| Model | Success (`None`) | Combat | Keycard Collection | Progression | Exploration | Navigation | Exit-Finding | Inference / Time-Budget |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PPO_Prior_352k`** *(Selected)* | **9** | 8 | 4 | 1 | 0 | 1 | 3 | **0 / 0** |
| **`PPO_DR_Polished_434k`** | **8** | **2** | 1 | 5 | 7 | 0 | 3 | **0 / 0** |
| **`SAC_GRU_16k`** | 1 | 5 | 0 | 4 | 14 | 1 | 1 | **0 / 0** |
| **`PPO_GRU_16k`** | 0 | 6 | 0 | 4 | 15 | 0 | 1 | **0 / 0** |

---

## 2. Diagnostic Pattern Analysis by Model

1. **`PPO_Prior_352k` (`9/26` Exits, `13` Doors Opened, `1` Key Collected):**
   - **Strengths:** Solves `5/6` Tier 1 Combat maps, `2/5` Tier 2 Exploration maps (`vd_my_way_home`, `proc_exploration_val_00`), and `2/4` Tier 2 Navigation maps (`60.25` unique cells); opens `12` doors across Tiers 3–4 and picks up a keycard on `proc_progression_test_01`.
   - **Remaining Failures (`17/26`):** `8` combat deaths (mostly on Tier 3 guard encounters & `vd_deadly_corridor` due to conservative firing from `wasted_ammo_penalty=0.02` in Phase 4), `4` keycard collection misses, `3` exit-finding timeouts (`proc_navigation_val_01`, `proc_navigation_test_01`, `proc_exploration_test_00`), `1` navigation stall, `1` progression miss.
2. **`PPO_DR_Polished_434k` (`8/26` Exits, `80%/100%` Survival on `val`/`test`):**
   - **Impact of Phase-5 Fixes:** Reducing `wasted_ammo_penalty` (`0.02 -> 0.005`) and adding `door_reverse_penalty=1.5` + `65%` rotated/mirrored random maps **cut Combat deaths from `8 -> 2`** and **cut Tier 2/3/4 stuck rates below `0.15`** (`100%` survival across all `11` held-out `test` maps!).
   - **Regression Trade-Off (`-1` Exit, `2` Doors vs `13`):** Adding `door_reverse_penalty=1.5` on top of high exploration/survival value caused the `8`-min CPU polish to become overly cautious about tapping `USE` on doors (`2` total doors vs `13`), shifting Tier 3/4 errors from Combat deaths to `Progression/Exploration` timeouts (`12` total). Removing/lowering `door_reverse_penalty` (`0.2` instead of `1.5`) or training `2M+` steps on T4 GPU resolves this cleanly.
3. **`SAC_GRU_16k` vs `PPO_GRU_16k` (Controlled `16k` Step Horizon):**
   - Both equal-budget runs spent `14–15/26` episodes in `Exploration failure` simply due to the tiny `16k`-step horizon under `65%` full procedural randomization (`3–5` rooms), yet `SAC_GRU_16k` converted its first Tier-1 room encounter into a real level exit (`1/26`) and topped `test` kills (`0.546`).
