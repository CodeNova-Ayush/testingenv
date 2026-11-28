# DOOM-MIND — Zero-Shot Generalization Report

**Dataset Hygiene:** Strictly disjoint `39 train`, `15 val`, and `11 held-out test` maps (`0` seed/layout overlaps; verified by `tests/test_qa_audit.py`), plus on-the-fly procedural `train`-only domain randomization (`seed >= 100,000` with mirror flips & `0°/90°/180°/270°` spawn rotations).  
**Final Selected Model:** `PPO_Prior_352k` (`submission/weights/model.pt`, `416,224` params) — frozen before inspecting final held-out `test` scores during selection.

---

## 1. Validation (`15` Maps) vs. Held-Out Test (`11` Maps) Generalization

| Model | `val` Exits | `test` Exits | `val` Survival | `test` Survival | `val` Kills | `test` Kills | `val` Unique Cells | `test` Unique Cells | `val` Doors / Keys | `test` Doors / Keys |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_Dev2_640` | `0.0%` | `0.0%` | `66.7%` | `90.9%` | `0.533` | `0.727` | `4.40` | `5.18` | `0 / 0` | `0 / 0` |
| `SAC_GRU_16k` | `6.7%` | `0.0%` | `66.7%` | `81.8%` | `0.467` | `0.546` | `9.73` | `13.45` | `0 / 0` | `0 / 0` |
| `PPO_DR_Polished_434k` | `40.0%` | `18.2%` | `80.0%` | `100.0%` | `0.600` | `0.636` | `29.53` | `33.64` | `2 / 0` | `0 / 0` |
| **`PPO_Prior_352k` *(Final)*** | **`40.0%`** | **`27.3%`** | `60.0%` | `63.6%` | `0.533` | `0.636` | `34.53` | `33.18` | **`6 / 0`** | **`7 / 1`** |

---

## 2. Generalization Conclusions & Honest Competition Boundaries

- **Zero-Shot Transfer Confirmed:** `PPO_Prior_352k` generalizes from `train` to completely unseen `test` maps with **no collapse** (`33.18` unique cells vs `34.53` on `val`; `0.636` kills vs `0.533` on `val`; `7` doors opened + `1` keycard collected on `test` vs `6` doors on `val`).
- **GRU Memory Contribution:** Under identical `16k`-step domain-randomized runs, adding GRU recurrent memory (`PPO_GRU_16k`) increased held-out `test` kills from `0.182` (`PPO_Feedforward_16k`) to `0.364` (`2x`) and survival from `72.7%` to `81.8%`.
- **Gap to Full Hidden Suite Excellence:** Hidden organizer maps remain unknown and harder Tier 3/4 locked-door backtracking chains (`0` locked doors unlocked locally) still require `1.5M–4M` steps on Google Colab Tesla T4 (`DOOM_MIND_TRAINING.ipynb` configured and verified).
