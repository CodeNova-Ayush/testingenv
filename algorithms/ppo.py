"""Custom Recurrent PPO Trainer integrated with Developer 2 infrastructure (`algorithms/ppo.py`)."""

from __future__ import annotations

import functools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from algorithms.curiosity import RNDConfig, RNDCuriosity
from algorithms.gae import compute_gae
from algorithms.rollout_buffer import RecurrentRolloutBuffer
from environments.map_registry import MapRegistry
from environments.vector_env import make_vector_env
from models.actor_critic import ARCHITECTURE_NAME, ActorCriticConfig, DoomMindActorCritic
from models.spatial_memory import SpatialMemoryState
from training.checkpoints import CheckpointManager, CheckpointMetadata
from training.curriculum import CurriculumConfig, CurriculumScheduler
from training.rewards import DoomRewardShaper, RewardConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PPOAlgoConfig:
    total_steps: int = 8192
    num_envs: int = 2
    rollout_steps: int = 64
    seq_len: int = 32
    num_minibatches: int = 2
    update_epochs: int = 4
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    seed: int = 42
    async_workers: bool = False
    render_buffers: bool = False
    checkpoint_dir: str = "checkpoints/dev1_ppo"
    checkpoint_interval: int = 4
    export_path: str | None = "submission/weights/model.pt"
    export_best: bool = False
    initial_stage: int = 1
    resume: bool = False
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.rollout_steps <= 0 or self.seq_len <= 0:
            raise ValueError("rollout_steps and seq_len must be > 0")
        if self.rollout_steps % self.seq_len != 0:
            raise ValueError(f"rollout_steps ({self.rollout_steps}) must be divisible by seq_len ({self.seq_len})")
        if not (0.0 <= self.gamma <= 1.0) or not (0.0 <= self.gae_lambda <= 1.0):
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if self.clip_coef <= 0.0:
            raise ValueError("clip_coef must be > 0")


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    var_y = torch.var(y_true)
    if float(var_y.item()) < 1e-8:
        return 0.0
    return float((1.0 - torch.var(y_true - y_pred) / var_y).item())


class RecurrentPPOTrainer:
    """Trains `DoomMindActorCritic` with recurrent sequence chunks, GAE, and optional RND."""

    def __init__(
        self,
        ppo_cfg: PPOAlgoConfig,
        model_cfg: ActorCriticConfig | None = None,
        rnd_cfg: RNDConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        curriculum_cfg: CurriculumConfig | None = None,
    ):
        self.cfg = ppo_cfg
        self.model_cfg = model_cfg or ActorCriticConfig()
        self.rnd_cfg = rnd_cfg or RNDConfig(enabled=False)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.curriculum_cfg = curriculum_cfg or CurriculumConfig(seed=self.cfg.seed, initial_stage=self.cfg.initial_stage)
        self.device = _resolve_device(self.cfg.device)

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.policy = DoomMindActorCritic(self.model_cfg).to(self.device)
        self.curiosity = RNDCuriosity(self.rnd_cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.learning_rate, eps=1e-5)

    def _update_policy(self, buffer: RecurrentRolloutBuffer, update_idx: int, total_updates: int) -> dict[str, float]:
        if self.cfg.anneal_lr and total_updates > 1:
            frac = max(0.05, 1.0 - float(update_idx - 1) / float(total_updates))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.cfg.learning_rate * frac

        adv = buffer.advantages
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
        buffer.advantages.copy_(adv_norm)

        pg_losses, v_losses, entropies, kls, clip_fracs, grad_norms = [], [], [], [], [], []
        self.policy.train()
        rng = torch.Generator().manual_seed(self.cfg.seed + update_idx)

        for _ in range(self.cfg.update_epochs):
            for batch in buffer.iter_sequence_chunks(
                seq_len=self.cfg.seq_len,
                num_minibatches=self.cfg.num_minibatches,
                rng=rng,
            ):
                new_logp, ent, new_val, _ = self.policy.forward_sequence(
                    batch.obs_seq,
                    batch.init_state,
                    batch.done_seq,
                    batch.actions,
                )
                log_ratio = new_logp - batch.old_log_probs
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean()

                pg1 = -batch.advantages * ratio
                pg2 = -batch.advantages * torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                if self.cfg.clip_vloss:
                    v_loss_unclipped = (new_val - batch.returns) ** 2
                    v_clipped = batch.old_values + torch.clamp(
                        new_val - batch.old_values, -self.cfg.clip_coef, self.cfg.clip_coef
                    )
                    v_loss_clipped = (v_clipped - batch.returns) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((new_val - batch.returns) ** 2).mean()
                ent_mean = ent.mean()
                loss = pg_loss - self.cfg.ent_coef * ent_mean + self.cfg.vf_coef * v_loss

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite PPO loss encountered: {loss.item()}")

                self.optimizer.zero_grad()
                loss.backward()
                gnorm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                if not torch.isfinite(gnorm):
                    raise FloatingPointError(f"Non-finite gradient norm encountered: {gnorm}")
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(ent_mean.item()))
                kls.append(float(approx_kl.item()))
                clip_fracs.append(float(clip_frac.item()))
                grad_norms.append(float(gnorm.item()))

        rnd_loss = 0.0
        if self.rnd_cfg.enabled:
            flat_obs = {
                k: v.reshape(self.cfg.rollout_steps * self.cfg.num_envs, *v.shape[2:])
                for k, v in buffer.obs.items()
            }
            rnd_loss = self.curiosity.update_predictor(flat_obs)

        ev = _explained_variance(buffer.values.reshape(-1), buffer.returns.reshape(-1))
        return {
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "grad_norm": float(np.mean(grad_norms)),
            "explained_var": ev,
            "rnd_loss": rnd_loss,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        registry = MapRegistry.load()
        curriculum = CurriculumScheduler(registry, self.curriculum_cfg)
        init_specs = [curriculum.sample_slot_spec(i) for i in range(cfg.num_envs)]
        vec_env = make_vector_env(
            init_specs,
            async_workers=cfg.async_workers,
            render_buffers=cfg.render_buffers or self.model_cfg.use_rgb or self.model_cfg.use_depth,
            reward_shaper_fn=functools.partial(DoomRewardShaper, self.reward_cfg),
            map_sampler=curriculum.sample_slot_spec,
        )

        ckpt_mgr = CheckpointManager(cfg.checkpoint_dir)
        global_step = 0
        update = 0
        best_val_score = -1e9
        best_state_dict: dict[str, torch.Tensor] | None = None
        best_stage_id = int(curriculum.current_stage.stage_id)
        best_steps = 0

        if cfg.resume and ckpt_mgr.latest_path() is not None:
            payload = ckpt_mgr.load(map_location=str(self.device))
            self.policy.load_state_dict(payload["model_state"])
            opt_state = payload.get("optimizer_state")
            if isinstance(opt_state, dict) and "policy_optimizer" in opt_state:
                self.optimizer.load_state_dict(opt_state["policy_optimizer"])
                if opt_state.get("rnd_state") is not None:
                    self.curiosity.load_exported_state(opt_state["rnd_state"])
            elif opt_state is not None:
                self.optimizer.load_state_dict(opt_state)
            if payload.get("curriculum_state") is not None:
                curriculum.load_state_dict(payload["curriculum_state"])
            meta = payload.get("metadata", {})
            global_step = int(meta.get("step", 0))
            update = int(meta.get("update", 0))
            best_val_score = float(meta.get("val_score", -1e9))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.cfg.learning_rate

        buffer = RecurrentRolloutBuffer(
            cfg.rollout_steps,
            cfg.num_envs,
            self.device,
            include_rgb=self.model_cfg.use_rgb,
            include_depth=self.model_cfg.use_depth,
        )

        log_path = Path(cfg.checkpoint_dir) / "train_log.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        obs_raw, _ = vec_env.reset()
        hidden: SpatialMemoryState = self.policy.initial_state(cfg.num_envs, self.device)
        done_mask = torch.zeros(cfg.num_envs, dtype=torch.bool, device=self.device)

        steps_per_update = cfg.num_envs * cfg.rollout_steps
        remaining_steps = max(0, cfg.total_steps - global_step)
        num_updates = max(1, (remaining_steps + steps_per_update - 1) // steps_per_update) if remaining_steps > 0 else 0
        total_updates = update + num_updates
        t_start = time.perf_counter()

        try:
            for _ in range(num_updates):
                update += 1
                buffer.reset()
                ep_rewards = np.zeros(cfg.num_envs, dtype=np.float32)
                intrinsic_sum = 0.0

                self.policy.eval()
                for _t in range(cfg.rollout_steps):
                    obs_t = self.policy.preprocessor.to_tensors(obs_raw, self.device, batched=True)
                    state_before = hidden.detach()
                    with torch.no_grad():
                        out = self.policy.forward_step(obs_t, hidden, done_mask=done_mask)
                        intr = self.curiosity.compute_intrinsic_reward(obs_t, global_step=global_step)

                    next_raw, ext_rews, terms, truncs, infos = vec_env.step(out.action.cpu().numpy())
                    dones = terms | truncs

                    # Compute truncation bootstrap V(final_obs) where an episode hit the tick cap
                    trunc_boot = torch.zeros(cfg.num_envs, dtype=torch.float32, device=self.device)
                    for i in range(cfg.num_envs):
                        if truncs[i] and not terms[i] and "final_observation" in infos[i]:
                            f_obs_t = self.policy.preprocessor.to_tensors(
                                infos[i]["final_observation"], self.device, batched=False
                            )
                            st_ns = out.next_state
                            if torch.is_tensor(st_ns):
                                s_i = st_ns[:, i : i + 1, :]
                            else:
                                s_i = SpatialMemoryState(
                                    gru_hidden=st_ns.gru_hidden[:, i : i + 1, :],
                                    mem_buffer=None if st_ns.mem_buffer is None else st_ns.mem_buffer[i : i + 1],
                                    mem_valid=None if st_ns.mem_valid is None else st_ns.mem_valid[i : i + 1],
                                    mem_ptr=None if st_ns.mem_ptr is None else st_ns.mem_ptr[i : i + 1],
                                )
                            with torch.no_grad():
                                trunc_boot[i] = self.policy.get_value(f_obs_t, s_i).squeeze(0)

                    ext_t = torch.as_tensor(ext_rews, dtype=torch.float32, device=self.device)
                    tot_rew_t = ext_t + intr
                    intrinsic_sum += float(intr.mean().item())

                    buffer.add(
                        obs_t=obs_t,
                        action=out.action,
                        log_prob=out.log_prob,
                        value=out.value,
                        reward=tot_rew_t,
                        terminated=torch.as_tensor(terms, dtype=torch.bool, device=self.device),
                        truncated=torch.as_tensor(truncs, dtype=torch.bool, device=self.device),
                        trunc_bootstrap_value=trunc_boot,
                        done_before=done_mask,
                        state_before=state_before,
                    )

                    hidden = out.next_state.detach()
                    done_mask = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
                    ep_rewards += ext_rews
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
                    next_obs_t = self.policy.preprocessor.to_tensors(obs_raw, self.device, batched=True)
                    next_val = self.policy.get_value(next_obs_t, hidden, done_mask=done_mask)

                adv, ret = compute_gae(
                    buffer.rewards,
                    buffer.values,
                    buffer.terminated,
                    buffer.truncated,
                    buffer.trunc_bootstrap_values,
                    next_val,
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                buffer.advantages.copy_(adv)
                buffer.returns.copy_(ret)

                ppo_metrics = self._update_policy(buffer, update, total_updates)
                c_metrics = curriculum.metrics()
                elapsed = max(1e-6, time.perf_counter() - t_start)

                rec = {
                    "update": update,
                    "step": global_step,
                    "sps": round(global_step / elapsed, 1),
                    "mean_intrinsic_rew": round(intrinsic_sum / cfg.rollout_steps, 5),
                    **{k: round(v, 5) for k, v in ppo_metrics.items()},
                    **{k: round(v, 4) for k, v in c_metrics.items()},
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

                if update % cfg.checkpoint_interval == 0 or global_step >= cfg.total_steps:
                    val_score = float(c_metrics["exit_rate"] * 10.0 + c_metrics["mean_reward"])
                    is_best = val_score > best_val_score
                    if is_best:
                        best_val_score = val_score
                        best_state_dict = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}
                        best_stage_id = int(c_metrics["stage_id"])
                        best_steps = global_step
                    ckpt_mgr.save(
                        model_state=self.policy.state_dict(),
                        optimizer_state={
                            "policy_optimizer": self.optimizer.state_dict(),
                            "rnd_state": self.curiosity.export_state(),
                        },
                        curriculum_state=curriculum.state_dict(),
                        metadata=CheckpointMetadata(
                            step=global_step,
                            update=update,
                            episodes=int(c_metrics["total_episodes"]),
                            stage_id=int(c_metrics["stage_id"]),
                            val_score=val_score,
                            architecture=ARCHITECTURE_NAME,
                            config={
                                "ppo": asdict(cfg),
                                "model": asdict(self.model_cfg),
                                "rnd": asdict(self.rnd_cfg),
                            },
                            extra={"rnd_rms": self.curiosity.rms.state_dict()},
                        ),
                        is_best=is_best,
                    )
        finally:
            vec_env.close()

        exported = None
        if cfg.export_path:
            out_path = Path(cfg.export_path)
            if not out_path.is_absolute():
                out_path = REPO_ROOT / out_path
            use_best = cfg.export_best and best_state_dict is not None
            state_to_export = best_state_dict if use_best else self.policy.state_dict()
            exported = str(
                ckpt_mgr.export_inference_weights(
                    state_to_export,
                    out_path,
                    metadata=self.policy.export_metadata(
                        extra={
                            "trained_steps": best_steps if use_best else global_step,
                            "curriculum_stage": best_stage_id if use_best else int(curriculum.current_stage.stage_id),
                        }
                    ),
                )
            )

        return {
            "architecture": ARCHITECTURE_NAME,
            "param_count": sum(p.numel() for p in self.policy.parameters()),
            "steps": global_step,
            "updates": update,
            "final_metrics": curriculum.metrics(),
            "best_val_score": best_val_score,
            "exported_weights": exported,
            "checkpoint_dir": str(cfg.checkpoint_dir),
        }


def train_with_infra(
    cfg: Any,
    *,
    model_cfg: ActorCriticConfig | None = None,
    rnd_cfg: RNDConfig | None = None,
    reward_cfg: RewardConfig | None = None,
) -> dict[str, Any]:
    """Official Developer 1 entry point invoked by `training/train.py --trainer auto|dev1`."""
    export_path = getattr(cfg, "export_path", "submission/weights/model.pt")
    if export_path == "submission/weights/baseline_model.pt":
        export_path = "submission/weights/model.pt"

    rollout_steps = int(getattr(cfg, "rollout_steps", 64))
    seq_len = min(32, rollout_steps)
    while rollout_steps % seq_len != 0 and seq_len > 1:
        seq_len -= 1

    ppo_cfg = PPOAlgoConfig(
        total_steps=int(getattr(cfg, "total_steps", 8192)),
        num_envs=int(getattr(cfg, "num_envs", 2)),
        rollout_steps=rollout_steps,
        seq_len=seq_len,
        num_minibatches=2 if int(getattr(cfg, "num_envs", 2)) >= 2 else 1,
        update_epochs=int(getattr(cfg, "update_epochs", 4)),
        learning_rate=float(getattr(cfg, "learning_rate", 2.5e-4)),
        gamma=float(getattr(cfg, "gamma", 0.99)),
        gae_lambda=float(getattr(cfg, "gae_lambda", 0.95)),
        clip_coef=float(getattr(cfg, "clip_coef", 0.2)),
        ent_coef=float(getattr(cfg, "ent_coef", 0.01)),
        vf_coef=float(getattr(cfg, "vf_coef", 0.5)),
        max_grad_norm=float(getattr(cfg, "max_grad_norm", 0.5)),
        seed=int(getattr(cfg, "seed", 42)),
        async_workers=bool(getattr(cfg, "async_workers", False)),
        render_buffers=bool(getattr(cfg, "render_buffers", False)),
        checkpoint_dir=str(getattr(cfg, "checkpoint_dir", "checkpoints/dev1_ppo")),
        checkpoint_interval=int(getattr(cfg, "checkpoint_interval", 4)),
        export_path=export_path,
        initial_stage=int(getattr(cfg, "initial_stage", 1)),
        resume=bool(getattr(cfg, "resume", False)),
        device=str(getattr(cfg, "device", "auto")),
    )
    trainer = RecurrentPPOTrainer(ppo_cfg, model_cfg=model_cfg, rnd_cfg=rnd_cfg, reward_cfg=reward_cfg)
    return trainer.train()
