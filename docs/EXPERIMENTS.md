# DOOM-MIND Experiments & Measured Verification Results

> **Policy**: Only directly observed measurements from actual runs in this repository are reported below. Experiments requiring Developer 1's neural architecture and full Google Colab T4 runs are explicitly marked as pending.

## 1. Vector Environment Throughput Benchmark

Measured on local Apple Silicon host (`maps/two_rooms.wad`, 100 steps/env, `render_buffers=False`):

| Mode | `num_envs=1` | `num_envs=2` | `num_envs=4` |
| --- | --- | --- | --- |
| `SyncVectorDoomEnv` (`async=False`) | 3,552.0 steps/s | 3,584.2 steps/s | 512.2 steps/s |
| `SubprocVectorDoomEnv` (`async=True`) | 2,289.4 steps/s | 3,027.1 steps/s | 3,435.2 steps/s |

**Takeaway**: For synchronous stepping, `N=2` saturates throughput; for `N=4+` parallel workers, `SubprocVectorDoomEnv` is required to avoid stepping bottlenecks.

## 2. Baseline Smoke Training & Resume Verification

Executed `python -m training.train --trainer baseline` with Developer 2's temporary `BaselineRecurrentPolicy` (78,218 parameters):
- **Run 1 (512 steps, 4 updates)**: Completed cleanly, exported `submission/weights/baseline_model.pt`.
- **Run 2 (`--resume` to 640 steps, 5 updates)**: Restored model, optimizer, curriculum, and RNG states cleanly and updated exported weights.

## 3. Held-Out Validation Evaluation (`baseline_model.pt`, 640-step smoke checkpoint)

Evaluated via `evaluation.evaluate.evaluate_checkpoint(splits=("val",), seeds=(0,), device="cpu", max_maps=10)`:

| Metric | Mean ± Std | Min | Max |
| --- | --- | --- | --- |
| Exit Reached | 0.000 ± 0.000 | 0.000 | 0.000 |
| Enemy Kills | 0.70 ± 1.00 | 0.0 | 3.0 |
| Damage Taken | 44.4 ± 54.7 | 0.0 | 126.0 |
| Unique Cells Visited | 2.6 ± 2.3 | 1.0 | 9.0 |
| Keys Collected | 0.00 ± 0.00 | 0.00 | 0.00 |
| Mean Decision Latency | 0.29 ms | 0.27 ms | 0.33 ms |
| P95 Decision Latency | 0.34 ms | 0.29 ms | 0.42 ms |
| Max Decision Latency | 0.94 ms | 0.84 ms | 1.40 ms |

### Official Validator (`validate.py`) Latency Check

- **Initialization**: 0.5 s (limit 60 s)
- **`two_rooms.wad:MAP01` (525 steps)**: p50 0.5 ms, p99 0.9 ms, max 2 ms, total agent time 0.3 s / 21.0 s budget.
- **`val_progression_00_s5300.wad:MAP01` (525 steps)**: p50 0.5 ms, p99 0.6 ms, max 1 ms, total agent time 0.2 s / 21.0 s budget.

## 4. Ablation Comparison Matrix (Ready for Developer 1 & Colab T4 Runs)

| Variant | Exit Rate (mean±std) | Kills (mean±std) | Keys (mean) | Unique Cells (mean) | Latency p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| Basic spatial PPO (640-step smoke baseline) | 0.000±0.000 | 0.70±1.00 | 0.00 | 2.6 | 0.34 |
| PPO + GRU | pending (Dev 1 + Colab T4) | pending | pending | pending | pending |
| PPO + GRU + curiosity | pending (Dev 1 + Colab T4) | pending | pending | pending | pending |
| PPO + GRU + episodic memory | pending (Dev 1 + Colab T4) | pending | pending | pending | pending |
| Final proposed architecture | pending (Dev 1 + Colab T4) | pending | pending | pending | pending |
