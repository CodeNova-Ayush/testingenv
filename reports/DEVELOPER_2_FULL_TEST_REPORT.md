# DOOM-MIND — Developer 2 Full Testing, QA & Verification Report

## 1. Executive Summary

- **Overall Result**: **READY FOR DEVELOPER 1 INTEGRATION** (Developer 2 environment, map pipeline, reward shaping, curriculum, checkpointing, evaluation, and `DoomAgent` submission wrapper are verified and passing; Linux Docker validation and GPU CUDA inference remain `BLOCKED` on this macOS host due to Docker daemon unavailability and no NVIDIA CUDA GPU).
- **Test Execution Summary** (across QA test cases & checks):
  - **Total Checks Executed**: 82 (29 Developer 2 unit/QA tests, 47 official template tests executed on macOS, 6 standalone verification commands/benchmarks/validator runs)
  - **Passed**: 76 (`29/29` Developer 2 unit & QA audit tests + `40/40` portable official `test_env`/`test_remote` tests + `7/8` official `test_validate` tests + `validate.py` 3-map dry run + static/compliance/benchmark/resume/eval runs)
  - **Failed (Platform-Specific Official Template)**: 1 (`tests/test_validate.py::test_cpu_and_ram_limits_are_emulated` — relies on Linux-only `os.sched_getaffinity`)
  - **Blocked (Host Platform / Hardware)**: 4 (`test_hostile_replies_become_protocol_failures[deep_json]` due to macOS 8 KB `socketpair()` buffer, `validate.py --docker` due to Docker daemon stopped, CUDA GPU inference due to Apple Silicon host without NVIDIA GPU, `git-lfs` CLI missing locally)
  - **Skipped**: 0
- **Critical Defects Found & Fixed During Audit**: **1 critical defect** (inverted right-hand wall winding in `compile_grid_to_udmf` trapping players in procedural BSP subsectors) and **3 hardening improvements** (manifest sync/integrity checking, curriculum parameter validation & NaN guards, corrupted weight/checkpoint error handling) were identified, fixed, and re-verified.

---

## 2. Environment Information

- **OS / Platform**: `macOS 26.6.2 (arm64)` (`darwin`)
- **Python Version**: `3.13.18` (managed via `uv`)
- **uv Version**: `0.13.10`
- **ViZDoom Version**: `1.3.3` (`doom_env` contract `1.0.0-draft`)
- **Gymnasium Version**: `1.4.0`
- **NumPy Version**: `2.5.5`
- **PyTorch Version**: `2.15.0` (`cuda=False`, `mps=True` — evaluation tested on `cpu`)
- **Available GPU**: Apple Silicon MPS (no NVIDIA CUDA GPU on local host; Google Colab T4 & evaluation RTX 3090 run on Linux/CUDA)
- **Git Commit**: `4c1acfd` (`Initial commit` + local Developer 2 implementation & QA fixes)
- **Repository Sizes**:
  - Git-tracked baseline files: `231,050` bytes (`225.6 KB`)
  - `maps/` directory (50 procedural WADs + `two_rooms.wad` + `map_manifest.json`): `1,574,557` bytes (`~1.50 MB`)
  - `submission/` directory (including `baseline_model.pt` `537,901` bytes): `549,250` bytes (`~536 KB`)
  - Total projected submission size well under the `1 GB` limit.

---

## 3. Detailed Test Matrix

| Test ID | Module | Test Description | Command | Result | Evidence |
| --- | --- | --- | --- | --- | --- |
| QA-A1 | All Dev-2 Python | Bytecode compilation of `environments`, `training`, `evaluation`, `submission` | `uv run python -m compileall -q environments training evaluation submission` | PASS | Exit code 0 (`COMPILE_OK`) |
| QA-A2 | `submission/` | Security & compliance scan (`privileged_state`, `DoomGame`, network, `atan2`, A*/Dijkstra) | Python AST/text scan across `submission/*.py` | PASS | `SUBMISSION_AUDIT_HITS: {}`; `privileged_state` confined to training/eval/env |
| QA-A3 | `maps/` & `environments/` | Manifest parity (`maps/map_manifest.json` == `environments/map_manifest.json`), WAD hashes, ID uniqueness | `MapRegistry.verify_integrity()` + SHA-256 split overlap check | PASS | `66` entries, `0` duplicates, `0` train/val/test hash overlaps |
| QA-B1..B4 | `environments/env_factory.py`, `vector_env.py` | WAD path resolution, full episode lifecycle, Sync/Subproc vector env, throughput benchmark | `uv run python -m pytest tests/test_environment.py -v` | PASS | 4/4 passed |
| QA-B5..B6 | `environments/observation_utils.py` | Full-episode schema check (`rgb`, `depth`, `vitals`, `rays`, `visible_entities`), NaN detection | `uv run python -m pytest tests/test_observations.py -v` | PASS | 2/2 passed |
| QA-B7..B8 | `submission/agent.py`, `model.py` | `DoomAgent` init, full episode, `<40 ms` step latency, NaN/Inf resilience | `uv run python -m pytest tests/test_agent.py -v` | PASS | 2/2 passed |
| QA-B9 | `submission/agent.py` | `reset()` zeros GRU hidden state & reproduces identical initial action | `uv run python -m pytest tests/test_reset.py -v` | PASS | 1/1 passed |
| QA-B10..B15 | `training/`, `evaluation/`, `map_registry.py` | Train/val/test split isolation, grid solvability, reward tracking, curriculum promotion/state, checkpoint save/resume, val eval | `uv run python -m pytest tests/test_curriculum_and_eval.py -v` | PASS | 6/6 passed |
| QA-D1 | `environments/env_factory.py` | Same-seed reproducibility, termination & repeated `safe_close` | `uv run python -m pytest tests/test_qa_audit.py::test_env_factory_resets_and_closures -v` | PASS | 1/1 passed |
| QA-D2 | `environments/observation_utils.py` | 12 edge cases: immutability, missing keys, bad shape, invalid categorical, NaN/Inf, 32-entity full mask, `render_buffers=False` | `uv run python -m pytest tests/test_qa_audit.py::test_observation_edge_cases_and_immutability -v` | PASS | 1/1 passed |
| QA-D3 | `environments/vector_env.py` | `SyncVectorDoomEnv` & `SubprocVectorDoomEnv` across `N=1, 2, 4` with staggered terminations | `uv run python -m pytest tests/test_qa_audit.py -k test_vector_env_sizes -v` | PASS | 6/6 passed |
| QA-D4 | `environments/procedural_maps.py` | Real ViZDoom keycard pickup, locked-door unlock (`USE`), and `Exit_Normal` completion + seed diversity | `uv run python -m pytest tests/test_qa_audit.py -k test_procedural -v` | PASS | 2/2 passed (plus `max_x=1283.9`, `opened_doors=1` on `val_progression_00_s5300.wad`) |
| QA-D5 | `environments/map_registry.py` | Manifest sync & integrity (`verify_integrity()`) | `uv run python -m pytest tests/test_qa_audit.py::test_map_registry_integrity_and_sync -v` | PASS | 1/1 passed |
| QA-D6 | `training/curriculum.py` | Boundary validation (`replay_prob`, `window_size`, `initial_stage`) + 200-sample replay proportion | `uv run python -m pytest tests/test_qa_audit.py::test_curriculum_boundary_validation_and_replay_mix -v` | PASS | 1/1 passed |
| QA-D7 | `training/rewards.py` | Exact math across all 12 reward terms + no duplicate door/cell rewards | `uv run python -m pytest tests/test_qa_audit.py::test_reward_shaper_exact_math -v` | PASS | 1/1 passed |
| QA-D8 | `submission/agent.py`, `checkpoints.py` | Missing weights (`FileNotFoundError`), corrupted weights/ckpt (`RuntimeError`), pruning | `uv run python -m pytest tests/test_qa_audit.py::test_corrupted_and_missing_weights_and_checkpoints -v` | PASS | 1/1 passed |
| QA-E1 | `training/train.py`, `checkpoints.py` | Controlled 512-step train -> save -> resume to 640 steps -> export `baseline_model.pt` | `run_training(512)` then `run_training(640, resume=True)` | PASS | 512->640 steps, finite losses, `weight_delta_l1=20.2021` |
| QA-F1 | `evaluation/evaluate.py` | Held-out evaluation across 10 `val` maps | `evaluate_checkpoint(splits=('val',), seeds=(0,), device='cpu', max_maps=10)` | PASS | 10 episodes completed; `0.30 ms` mean / `0.36 ms` p95 latency |
| QA-G1 | `validate.py` | Official multi-map validator (`two_rooms`, `val_progression_00`, `test_gauntlet_00`) | `uv run python validate.py --map ...` | PASS | Init `0.5s`, p50 `0.5 ms`, p99 `0.6 ms`, `0.2-0.3s` per 525-step episode |
| QA-M1 | `tests/test_env.py`, `test_remote.py` | Official env & protocol suite (excluding `deep_json` macOS buffer block, `--basetemp=/tmp/doom_pt_qa`) | `uv run python -m pytest tests/test_env.py tests/test_remote.py --basetemp=/tmp/doom_pt_qa -k "not deep_json" -q` | PASS | 40/40 passed |
| QA-M2 | `tests/test_remote.py` | `test_hostile_replies_become_protocol_failures[deep_json]` on macOS | Run on macOS `socketpair()` | BLOCKED | macOS 8 KB `SO_SNDBUF` blocks 100 KB pre-send before recv |
| QA-M3 | `tests/test_validate.py` | Official validator tests on macOS | `uv run python -m pytest tests/test_validate.py --basetemp=/tmp/doom_pt_qa_val -q` | FAIL (OS) | 7/8 passed; `test_cpu_and_ram_limits_are_emulated` fails on macOS (`os.sched_getaffinity` Linux-only) |
| QA-L1 | `validate.py --docker` | Sandboxed Linux container check (`--network none`, `--read-only`, `--cpus 1`) | `docker info` | BLOCKED | Docker daemon is not running on this host |
| QA-L2 | `submission/agent.py` (CUDA) | GPU (`cuda`) inference & 2 GB VRAM cap check | Host GPU inspection | BLOCKED | Apple Silicon macOS host has no NVIDIA CUDA GPU |

---

## 4. Environment Performance

Measured after final fixes (`maps/two_rooms.wad`, 100 steps/env, `render_buffers=False`):

| Mode | Workers (`N`) | Init Time (s) | Reset Time (s) | Benchmark Elapsed (s) | Throughput (steps/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SyncVectorDoomEnv` | 1 | 0.2780 | 0.0030 | 0.0292 | 3,424.7 |
| `SyncVectorDoomEnv` | 2 | 0.3468 | 0.0053 | 0.0569 | 3,514.6 |
| `SyncVectorDoomEnv` | 4 | 0.6833 | 0.0172 | 0.1674 | 2,389.0 |
| `SubprocVectorDoomEnv` | 1 | 0.2188 | 0.0920 | 0.0453 | 2,207.2 |
| `SubprocVectorDoomEnv` | 2 | 0.2008 | 0.1140 | 0.0707 | 2,830.8 |
| `SubprocVectorDoomEnv` | 4 | 0.2339 | 0.2352 | 0.1156 | 3,460.5 |

**Finding**: `SyncVectorDoomEnv` peaks at `N=2` (`3,514.6` steps/s) and degrades at `N=4` (`2,389.0` steps/s). `SubprocVectorDoomEnv` scales positively from `N=1` (`2,207.2`) to `N=4` (`3,460.5` steps/s).

---

## 5. Map Validation Results

- **Total maps discovered & validated**: **66 / 66 passed (`0` invalid)** via `python -m environments.map_registry`.
- **Categories**: `combat` (16), `navigation` (12), `exploration` (13), `progression` (12), `gauntlet` (13).
- **Splits**: `train` (39), `val` (15), `test` (11), `smoke` (1).
- **Seed & File Overlap**: `0` overlapping seeds and `0` duplicate SHA-256 WAD hashes across `train`, `val`, and `test`.
- **Map Generation Failures**: `0`.
- **Progression Mechanics Verification**: Explicitly verified in real ViZDoom (`test_procedural_progression_real_vizdoom_key_door_exit` + `val_progression_00_s5300.wad` door traversal). Note: individual random-seed variations across all 50 procedural WADs are validated structurally via `verify_grid_solvable` + `validate_map`, while full ViZDoom scripted playthroughs were executed on `two_rooms.wad`, `val_progression_00_s5300.wad`, and the canonical UDMF progression corridor.

---

## 6. Training Results (Controlled Smoke & Resume Verification)

Executed with Developer 2's temporary `BaselineRecurrentPolicy` (`78,218` params, `num_envs=2`, `rollout_steps=64`, `seed=42`):

- **Run 1 (`512` steps, `4` updates, `3.07s`)**:
  - `pg_loss`: `-0.0051`, `-0.0028`, `-0.0036`, `-0.0021` (all finite)
  - `v_loss`: `0.3578`, `0.2211`, `0.4586`, `0.8097` (all finite)
  - Checkpoint saved at `/tmp/qa_resume_ckpt/latest.pt`.
- **Run 2 (`--resume` to `640` steps, `5` updates, `1.00s`)**:
  - Restored `step=512, update=4`, resumed cleanly to `step=640, update=5` (`pg_loss=-0.0013`, `v_loss=0.0030`).
  - L1 parameter delta across resumed update: `20.2021` (`w1_norm=75.1314 -> w2_norm=75.1361`), confirming optimizer & model weights actively updated.
  - Exported inference weights to `submission/weights/baseline_model.pt` (`537,901` bytes).

---

## 7. Agent Evaluation (`baseline_model.pt`, 640-Step Smoke Checkpoint)

Evaluated across `10` held-out `val` maps (`splits=("val",), seeds=(0,), device="cpu"`):

- **Combat**: `0.70 ± 1.49` kills (max 5), `43.2 ± 53.3` damage taken, `0.40` death rate (`60%` survival), `60.0 ± 49.0` health remaining.
- **Exploration**: `4.2 ± 3.1` unique 96×96 cells (max 9), `324.8 ± 287.3` path distance, `0.974` revisit ratio, `0.888` stuck rate.
- **Progression**: `0.00` keys collected, `0.00` doors opened, `0.00` locked doors unlocked, `0.00` exits reached.
- **Efficiency**: `0.301 ± 0.018 ms` mean latency, `0.358 ± 0.033 ms` P95 latency, `3.22 ms` max latency.
- **Assessment**: The 640-step smoke checkpoint verifies end-to-end execution and low latency, but has **not** learned navigation or progression yet (as expected for a 640-step temporary smoke test).

---

## 8. Competition Compliance Checklist

- [x] `DoomAgent(__init__, reset, act)` exact official interface (`validate.py` PASS).
- [x] `act()` returns `np.ndarray` shape `(9,)`, `dtype=int8`, values in `{0, 1}`.
- [x] No `privileged_state()`, no `DoomGame`, no global coordinates, no `atan2` aimbots, no A*/Dijkstra, no hardcoded action scripts in `submission/`.
- [x] Offline inference relative to `Path(__file__).parent / "weights"`; zero network imports in `submission/`.
- [x] `env/doom_env` and official `tests/test_*.py` remain unmodified.
- [x] Repo size well below `1 GB` (`~2.3 MB` tracked/added code + maps + smoke weights).
- [ ] Weights tracked with Git LFS and pushed (pending final Developer 1 trained weights + user authorization).
- [ ] Template `Dockerfile` removed before final submission (retained temporarily for local Docker testing).
- [ ] Linux `--docker` validation & CUDA RTX 3090/T4 verification (`BLOCKED` on local macOS host).

---

## 9. Defects and Fixes

### Defect 1 (CRITICAL): Inverted BSP Linedef Winding in Procedural UDMF Compiler
- **Description**: In `compile_grid_to_udmf`, one-sided walls and two-sided door boundaries were emitted with `sidefront` on the left side of `v1 -> v2` instead of Doom's right-hand rule.
- **Root Cause**: Horizontal boundary loops passed `(v1, v2, s_up, s_dn)` and `emit_edge` treated the first sector argument as left instead of right, producing inverted subsectors in ZDoom's internal nodebuilder that prevented player movement in `val_progression_00_s5300.wad` (`pos=(240.0, 816.0)` frozen).
- **Files Affected**: `environments/procedural_maps.py`, regenerated all 50 WADs in `maps/`.
- **Fix Applied**: Rewrote `emit_edge` and horizontal/vertical boundary edge calls to strictly enforce Doom's right-hand front-side orientation (`(v_west, v_east, s_dn, s_up)` and `(v_north, v_south, s_lt, s_rt)`), then regenerated all 66 manifest entries.
- **Regression Test**: `test_procedural_progression_real_vizdoom_key_door_exit` + live walk test on `val_progression_00_s5300.wad` (`max_x=1283.9`, `opened_doors=1`) + full `map_registry` 66/66 validation.
- **Final Outcome**: **FIXED & VERIFIED**.

### Defect 2 (MEDIUM): Silent Manifest Divergence & Missing Integrity Checks
- **Description**: `MapRegistry.load()` did not detect if `maps/map_manifest.json` and `environments/map_manifest.json` diverged, nor did `MapRegistry` provide an integrity checker for duplicate paths/seeds or missing WADs.
- **Files Affected**: `environments/map_registry.py`.
- **Fix Applied**: Added sync check in `MapRegistry.load()` and `MapRegistry.verify_integrity()`.
- **Regression Test**: `test_map_registry_integrity_and_sync`.
- **Final Outcome**: **FIXED & VERIFIED**.

### Defect 3 (LOW): Missing Boundary Validation on Curriculum Configs
- **Description**: `StageSpec` and `CurriculumConfig` silently accepted invalid `replay_prob` (`>1` or `<0`), `window_size <= 0`, or out-of-range `initial_stage`, and `record_episode` did not sanitize `NaN` rewards.
- **Files Affected**: `training/curriculum.py`.
- **Fix Applied**: Added `__post_init__` validation and NaN/negative guards in `record_episode`.
- **Regression Test**: `test_curriculum_boundary_validation_and_replay_mix`.
- **Final Outcome**: **FIXED & VERIFIED**.

### Defect 4 (LOW): Unwrapped Deserialization Errors on Corrupted Weights / Checkpoints
- **Description**: Corrupted weight or checkpoint files raised raw `pickle`/`EOFError` exceptions instead of clear `RuntimeError` diagnostics.
- **Files Affected**: `submission/model.py`, `training/checkpoints.py`.
- **Fix Applied**: Wrapped `torch.load` / `pickle.load` with explicit structure validation and contextual `RuntimeError` messages.
- **Regression Test**: `test_corrupted_and_missing_weights_and_checkpoints`.
- **Final Outcome**: **FIXED & VERIFIED**.

---

## 10. Remaining Blockers

1. **Developer 1 Neural Modules & Full Training**: `models/` and `algorithms/` are not yet implemented; full multi-million-step curriculum + curiosity training on Google Colab Tesla T4 is required to replace the 640-step smoke weights (`baseline_model.pt`).
2. **Linux Docker & CUDA Verification**: `docker info` reports Docker daemon unavailable locally and the host lacks an NVIDIA GPU (`BLOCKED` for `validate.py --docker` and CUDA VRAM capping tests).
3. **Git LFS & Submission Cleanup**: `git-lfs` CLI is not installed on this macOS host, changes are uncommitted locally per safety rules, and template `Dockerfile` must be removed prior to final competition commit if disallowed by submission rules.

---

## 11. Final Developer 2 Readiness Assessment

**READY FOR DEVELOPER 1 INTEGRATION**

All 5 Developer 2 responsibilities (`environments/`, `maps/`, `training/` infrastructure, `evaluation/`, and `submission/` harness) are implemented, bug-fixed after real ViZDoom physics verification, passing 29/29 Developer 2 unit/QA tests, passing `validate.py` across smoke/validation/gauntlet maps at `0.5 ms` p50 latency, and exposing clean typed contracts (`RecurrentPolicyProtocol`, `train_with_infra`) for Developer 1 to drop in `models/` and `algorithms/`.
