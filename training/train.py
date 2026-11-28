"""Modular DOOM-MIND training orchestration script (Developer 2 infrastructure).

Connects:
  - `environments.map_registry.MapRegistry`
  - `training.curriculum.CurriculumScheduler`
  - `environments.vector_env` (`SyncVectorDoomEnv` / `SubprocVectorDoomEnv`)
  - `training.rewards.DoomRewardShaper`
  - `training.checkpoints.CheckpointManager`
  - `evaluation.evaluate`

Supports:
  - `--trainer auto` (uses Developer 1's `models/` & `algorithms/` if present,
    otherwise falls back cleanly to Developer 2's temporary `BaselineRecurrentPolicy`)
  - `--trainer baseline` (explicitly run Developer 2's lightweight PPO smoke trainer)
  - `--resume` to continue from the latest saved checkpoint
  - `--export-weights submission/weights/baseline_model.pt`
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from environments.map_registry import MapRegistry
from environments.vector_env import EnvSlotSpec, make_vector_env
from training.baseline_policy import BaselineConfig, BaselineRecurrentPolicy, obs_batch_to_tensors
from training.checkpoints import CheckpointManager, CheckpointMetadata
from training.curriculum import CurriculumConfig, CurriculumScheduler
from training.rewards import DoomRewardShaper, RewardConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TrainConfig:
    total_steps: int = 4096
    num_envs: int = 2
    rollout_steps: int = 64
    async_workers: bool = False
    render_buffers: bool = False
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 3
    seed: int = 42
    checkpoint_dir: str = "checkpoints/run"
    checkpoint_interval: int = 4
    eval_interval: int = 8
    eval_episodes: int = 4
    export_path: str = "submission/weights/baseline_model.pt"
    trainer: str = "auto"
    initial_stage: int = 1
    resume: bool = False
    device: str = "auto"


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(spec)


def _try_load_dev1_trainer():
    """Detect if Developer 1's `models.actor_critic` and `algorithms.ppo` exist."""
    try:
        ac_mod = importlib.import_module("models.actor_critic")
        ppo_mod = importlib.import_module("algorithms.ppo")
        return ac_mod, ppo_mod
    except ImportError:
        return None, None


def _compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_steps, n_envs = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(n_envs, device=rewards.device)
    for t in reversed(range(t_steps)):
        if t == t_steps - 1:
            next_nonterminal = 1.0 - dones[t]
            next_val = next_value
        else:
            next_nonterminal = 1.0 - dones[t]
            next_val = values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def run_training(cfg: TrainConfig) -> dict[str, Any]:
    """Run training loop using Developer 1's modules if available or Developer 2's baseline."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = resolve_device(cfg.device)

    if cfg.trainer in ("auto", "dev1"):
        ac_mod, ppo_mod = _try_load_dev1_trainer()
        if ac_mod is not None and ppo_mod is not None and hasattr(ppo_mod, "train_with_infra"):
            return ppo_mod.train_with_infra(cfg)
        if cfg.trainer == "dev1":
            raise RuntimeError(
                "Requested --trainer dev1, but models.actor_critic / algorithms.ppo "
                "with `train_with_infra(cfg)` were not found."
            )

    registry = MapRegistry.load()
    curriculum = CurriculumScheduler(
        registry,
        CurriculumConfig(seed=cfg.seed, initial_stage=cfg.initial_stage),
    )

    init_specs = [curriculum.sample_slot_spec(i) for i in range(cfg.num_envs)]
    reward_cfg = RewardConfig()
    vec_env = make_vector_env(
        init_specs,
        async_workers=cfg.async_workers,
        render_buffers=cfg.render_buffers,
        reward_shaper_fn=functools.partial(DoomRewardShaper, reward_cfg),
        map_sampler=curriculum.sample_slot_spec,
    )

    policy = BaselineRecurrentPolicy(BaselineConfig()).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate, eps=1e-5)
    ckpt_mgr = CheckpointManager(cfg.checkpoint_dir)

    global_step = 0
    update = 0
    best_val_score = -1e9
    if cfg.resume and ckpt_mgr.latest_path() is not None:
        payload = ckpt_mgr.load(map_location=str(device))
        policy.load_state_dict(payload["model_state"])
        if payload.get("optimizer_state") is not None:
            optimizer.load_state_dict(payload["optimizer_state"])
        if payload.get("curriculum_state") is not None:
            curriculum.load_state_dict(payload["curriculum_state"])
        meta = payload.get("metadata", {})
        global_step = int(meta.get("step", 0))
        update = int(meta.get("update", 0))
        best_val_score = float(meta.get("val_score", -1e9))

    log_path = Path(cfg.checkpoint_dir) / "train_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    obs_raw, _ = vec_env.reset()
    hidden = policy.initial_state(cfg.num_envs, device)
    done_mask = torch.zeros(cfg.num_envs, dtype=torch.bool, device=device)

    t_start = time.perf_counter()
    num_updates = max(1, (cfg.total_steps - global_step + cfg.num_envs * cfg.rollout_steps - 1) // (cfg.num_envs * cfg.rollout_steps))

    try:
        for _ in range(num_updates):
            if global_step >= cfg.total_steps:
                break
            update += 1
            ep_rewards = np.zeros(cfg.num_envs, dtype=np.float32)

            # Rollout storage (lightweight baseline trainer)
            obs_buf: list[dict[str, torch.Tensor]] = []
            act_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, 9), dtype=torch.int8, device=device)
            logp_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=device)
            val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=device)
            rew_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=device)
            done_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=device)
            init_hidden = hidden.detach().clone()

            policy.eval()
            for t in range(cfg.rollout_steps):
                obs_t = obs_batch_to_tensors(obs_raw, device, batched=True)
                obs_buf.append(obs_t)
                with torch.no_grad():
                    out = policy.forward_step(obs_t, hidden, done_mask=done_mask)
                hidden = out.next_state.detach()
                act_buf[t] = out.action
                logp_buf[t] = out.log_prob
                val_buf[t] = out.value

                next_raw, rews, terms, truncs, infos = vec_env.step(out.action.cpu().numpy())
                dones = terms | truncs
                rew_buf[t] = torch.as_tensor(rews, dtype=torch.float32, device=device)
                done_buf[t] = torch.as_tensor(dones, dtype=torch.float32, device=device)
                done_mask = torch.as_tensor(dones, dtype=torch.bool, device=device)
                ep_rewards += rews
                global_step += cfg.num_envs

                for i in range(cfg.num_envs):
                    if dones[i]:
                        fpriv = infos[i].get("final_privileged_state", {})
                        curriculum.record_episode(
                            exit_reached=bool(fpriv.get("exit_reached", False)),
                            dead=bool(fpriv.get("dead", False)),
                            kills=int(fpriv.get("kills", 0)),
                            keys_collected=int(np.sum(fpriv.get("keys", 0))),
                            episode_reward=float(ep_rewards[i]),
                        )
                        ep_rewards[i] = 0.0
                obs_raw = next_raw

            with torch.no_grad():
                next_obs_t = obs_batch_to_tensors(obs_raw, device, batched=True)
                next_val = policy.get_value(next_obs_t, hidden, done_mask=done_mask)

            adv, ret = _compute_gae(rew_buf, done_buf, val_buf, next_val, cfg.gamma, cfg.gae_lambda)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Sequence BPTT PPO-style update over env trajectories
            policy.train()
            last_pg_loss = 0.0
            last_v_loss = 0.0
            for _epoch in range(cfg.update_epochs):
                h_cur = init_hidden.clone()
                pg_losses, v_losses, ent_losses = [], [], []
                for t in range(cfg.rollout_steps):
                    d_t = done_buf[t - 1] > 0.5 if t > 0 else torch.zeros(cfg.num_envs, dtype=torch.bool, device=device)
                    step_out = policy.forward_step(obs_buf[t], h_cur, done_mask=d_t, action=act_buf[t])
                    h_cur = step_out.next_state
                    ratio = torch.exp(step_out.log_prob - logp_buf[t])
                    pg1 = -adv[t] * ratio
                    pg2 = -adv[t] * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_losses.append(torch.max(pg1, pg2).mean())
                    v_losses.append(0.5 * ((step_out.value - ret[t]) ** 2).mean())
                    ent_losses.append(step_out.entropy.mean())

                pg_loss = torch.stack(pg_losses).mean()
                v_loss = torch.stack(v_losses).mean()
                ent_loss = torch.stack(ent_losses).mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                optimizer.step()
                last_pg_loss = float(pg_loss.item())
                last_v_loss = float(v_loss.item())

            c_metrics = curriculum.metrics()
            elapsed = max(1e-6, time.perf_counter() - t_start)
            rec = {
                "update": update,
                "step": global_step,
                "sps": round(global_step / elapsed, 1),
                "pg_loss": round(last_pg_loss, 4),
                "v_loss": round(last_v_loss, 4),
                **{k: round(v, 4) for k, v in c_metrics.items()},
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if update % cfg.checkpoint_interval == 0 or global_step >= cfg.total_steps:
                val_score = float(c_metrics["exit_rate"] * 10.0 + c_metrics["mean_reward"])
                is_best = val_score > best_val_score
                if is_best:
                    best_val_score = val_score
                ckpt_mgr.save(
                    model_state=policy.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    curriculum_state=curriculum.state_dict(),
                    metadata=CheckpointMetadata(
                        step=global_step,
                        update=update,
                        episodes=int(c_metrics["total_episodes"]),
                        stage_id=int(c_metrics["stage_id"]),
                        val_score=val_score,
                        architecture="dev2_baseline_gru",
                        config=asdict(cfg),
                    ),
                    is_best=is_best,
                )
    finally:
        vec_env.close()

    exported = None
    if cfg.export_path:
        exported = str(
            ckpt_mgr.export_inference_weights(
                policy.state_dict(),
                REPO_ROOT / cfg.export_path,
                metadata={
                    "architecture": "dev2_baseline_gru",
                    "hidden_dim": policy.cfg.hidden_dim,
                    "trained_steps": global_step,
                    "curriculum_stage": int(curriculum.current_stage.stage_id),
                },
            )
        )

    return {
        "steps": global_step,
        "updates": update,
        "final_metrics": curriculum.metrics(),
        "best_val_score": best_val_score,
        "exported_weights": exported,
        "checkpoint_dir": str(cfg.checkpoint_dir),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="DOOM-MIND training runner (Developer 2 infrastructure)")
    ap.add_argument("--total-steps", type=int, default=4096)
    ap.add_argument("--num-envs", type=int, default=2)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--async-workers", action="store_true")
    ap.add_argument("--checkpoint-dir", default="checkpoints/baseline")
    ap.add_argument("--export-path", default="submission/weights/baseline_model.pt")
    ap.add_argument("--trainer", choices=["auto", "dev1", "baseline"], default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        async_workers=args.async_workers,
        checkpoint_dir=args.checkpoint_dir,
        export_path=args.export_path,
        trainer=args.trainer,
        resume=args.resume,
        seed=args.seed,
        device=args.device,
    )
    summary = run_training(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
