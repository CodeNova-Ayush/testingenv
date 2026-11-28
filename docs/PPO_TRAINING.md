# DOOM-MIND Custom Recurrent PPO & Curiosity Training (`algorithms/`)

## 1. Recurrent Rollout Collection (`algorithms/rollout_buffer.py`)

- Collects `(T, N)` trajectories (`rollout_steps × num_envs`) directly from Developer 2’s `SyncVectorDoomEnv` or `SubprocVectorDoomEnv`.
- Records `done_before` (episode reset boundary masks), `terminated`, `truncated`, `trunc_bootstrap_values`, and the exact `SpatialMemoryState` (`step_states[t]`) before each step.
- Yields temporally contiguous sequence chunks `(seq_len, env_batch, ...)` initialized from their exact recorded `step_states[t0]` — never shuffling individual timesteps across recurrent boundaries.

## 2. Generalized Advantage Estimation (`algorithms/gae.py`)

`compute_gae` explicitly separates three boundary regimes:
1. **True termination (`terminated=True`, exit or death)**: next value = `0.0`, advantage trace stops (`nonterminal = 0.0`).
2. **Time-limit truncation (`truncated=True`, tick cap)**: next value = `V(final_observation)` computed from `infos[i]["final_observation"]`, and advantage trace stops across the autoreset boundary (`nonterminal = 0.0`).
3. **Continuing step**: bootstraps from `values[t+1]` (or `next_value` at `t=T-1`) with `gamma * gae_lambda`.

## 3. Clipped PPO Objective & Diagnostics

- Joint action log-probability sums over all 9 independent Bernoulli buttons (`dist.log_prob(a).sum(dim=-1)`), and entropy sums across the 9 dimensions.
- Clipped surrogate objective + `0.5 * vf_coef * MSE(V, R)` − `ent_coef * H(π)` with global gradient norm clipping (`max_grad_norm=0.5`), linear LR annealing, and explicit `FloatingPointError` detection on non-finite loss or gradient norms.
- Logs `pg_loss`, `v_loss`, `entropy`, `approx_kl`, `clip_fraction`, `grad_norm`, `explained_var`, `rnd_loss`, `mean_intrinsic_rew`, `lr`, and curriculum episode metrics to `train_log.jsonl`.

## 4. RND Intrinsic Curiosity (`algorithms/curiosity.py`)

- `RNDCuriosity` operates on a `99-D` permitted observation summary (`64` ray distances + `6` ray hit histogram + `12` masked entity histogram + `17` vitals — zero `privileged_state`).
- Target network parameters are frozen (`requires_grad_(False)`); predictor network trains via MSE with `RunningMeanStd` normalization, warmup, optional linear decay, and reward clipping.
- Predictor weights, optimizer state, and `RunningMeanStd` statistics are saved/restored inside Developer 2’s `CheckpointManager` (`train_with_infra`).

## 5. Running Training

```bash
# Auto-detects Developer 1's algorithms.ppo.train_with_infra(cfg)
uv run python -m training.train --trainer auto --total-steps 100000 --num-envs 4 --async-workers --checkpoint-dir checkpoints/dev1_main --export-path submission/weights/model.pt --resume
```
