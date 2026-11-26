# DOOM-MIND — Autonomous Spatially Intelligent DOOM Agent

**Competition:** Yugaantar 2026 · DevForge — Track 1: *"Can It Play DOOM?"*

DOOM-MIND is a modular Deep Reinforcement Learning system built atop the official `doom_env` ViZDoom wrapper for zero-shot generalization on unseen, partially observable DOOM levels.

## Key Capabilities (Developer 2 Infrastructure + Integration Ready for Developer 1)

- **Official `doom_env` Integration (`environments/`)**: Exact contract-compliant environment factory, schema validator, shared ego-centric observation preprocessor, and synchronous/multiprocess vectorized environment runners (`SyncVectorDoomEnv`, `SubprocVectorDoomEnv`).
- **Curated Multi-Category Map Suite & Procedural Generator (`maps/`, `environments/procedural_maps.py`)**: 66 validated maps spanning 5 categories (**Combat**, **Navigation**, **Multi-Room Exploration**, **Keycard Progression**, **Full Gauntlet**) with strictly disjoint `train`, `val`, and `test` seed splits (`maps/map_manifest.json`).
- **Curriculum & Training Infrastructure (`training/`)**: Metric-driven 6-stage curriculum with replay mixing (`curriculum.py`), permitted `privileged_state()` training reward shaping (`rewards.py`), resumable local/Google Drive checkpointing (`checkpoints.py`), and a pluggable training orchestrator (`train.py`).
- **Held-Out Evaluation & Generalization (`evaluation/`)**: Tracks combat, exploration, door/key progression, exit rate, and per-step latency (`evaluate.py`, `metrics.py`, `generalization.py`).
- **Google Colab T4 Pipeline (`notebooks/DOOM_MIND_TRAINING.ipynb`)**: Self-contained 14-section training & evaluation notebook.
- **Competition Submission (`submission/`)**: Lightweight, offline `DoomAgent` (`submission/agent.py`, `submission/model.py`) passing `validate.py` well within the 40 ms step budget (~0.5 ms p50 locally).

## Setup

```bash
uv sync
```

## Quick Commands

```bash
# 1. Regenerate & validate the 66-map curated suite
uv run python -m environments.map_registry

# 2. Run Developer 2 unit & integration tests
uv run python -m pytest tests/test_environment.py tests/test_observations.py tests/test_agent.py tests/test_reset.py tests/test_curriculum_and_eval.py -v

# 3. Run smoke training (automatically delegates to Developer 1 modules if present)
uv run python -m training.train --total-steps 4096 --num-envs 2 --checkpoint-dir checkpoints/smoke

# 4. Evaluate on held-out validation maps
uv run python -m evaluation.evaluate --splits val --device cpu

# 5. Validate official submission compliance
uv run python validate.py --map maps/two_rooms.wad --map maps/progression/val_progression_00_s5300.wad
```

## Documentation

- [Architecture & Dev-1 Integration Contract](docs/ARCHITECTURE.md)
- [Training, Curriculum & Reward Shaping](docs/TRAINING.md)
- [Curated & Procedural Maps](docs/MAPS.md)
- [Experiments & Benchmarks](docs/EXPERIMENTS.md)
- [Two-Page Project Brief (PDF)](docs/DOOM_MIND_Project_Brief.pdf)
- Official competition docs: [CONTRACT.md](docs/CONTRACT.md), [EVALUATION.md](docs/EVALUATION.md), [RULES.md](docs/RULES.md), [SUBMISSION.md](docs/SUBMISSION.md)

## Known Limitations & Current Status

- Developer 2's environment, procedural map generation, curriculum, reward shaping, checkpointing, evaluation, Colab notebook, and `DoomAgent` submission wrapper are implemented and verified.
- Full multi-million-step Google Colab Tesla T4 training with Developer 1's spatial attention, GRU/episodic memory, and RND curiosity modules (`models/`, `algorithms/`) has not yet been executed; the bundled `submission/weights/baseline_model.pt` is a 640-step smoke-tested baseline verifying end-to-end training and submission compatibility.
- Template `Dockerfile` remains in the repo for local `validate.py --docker` checks; verify submission rules regarding removing `Dockerfile` prior to final deadline push.
