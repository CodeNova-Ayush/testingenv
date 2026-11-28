"""Recurrent Joint-Discrete Soft Actor-Critic (SAC) Trainer (`algorithms/sac.py`).

Implements exact Joint-Discrete SAC over the 216 coherent `MultiBinary(9)` joint
actions (Christodoulou 2019), extended with:
  - Recurrent GRU spatial memory + sequence-preserving replay with burn-in prefixes
  - Exact termination vs. time-limit truncation bootstrapping using pre-reset `final_obs`
  - Twin Q-networks (`Q1`, `Q2`), Polyak-averaged target Q-networks, Huber TD loss
  - Automatic entropy temperature tuning (`alpha = exp(log_alpha)`)
  - Optional RND intrinsic curiosity, identical `MapRegistry` / `CurriculumScheduler` /
    `DoomRewardShaper` / `CheckpointManager` integration for fair PPO vs. SAC comparisons
"""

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
import torch.nn.functional as F

from algorithms.curiosity import RNDConfig, RNDCuriosity
from algorithms.replay_buffer import RecurrentSequenceReplayBuffer
from environments.map_registry import MapRegistry
from environments.vector_env import make_vector_env
from models.sac_networks import (
    NUM_COHERENT_ACTIONS,
    SAC_ARCHITECTURE_NAME,
    DiscreteSACActor,
    DiscreteSACQNetwork,
    SACModelConfig,
)
from models.spatial_memory import SpatialMemoryState
from training.checkpoints import CheckpointManager, CheckpointMetadata
from training.curriculum import CurriculumConfig, CurriculumScheduler
from training.rewards import DoomRewardShaper, RewardConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SACAlgoConfig:
    total_steps: int = 32768
    num_envs: int = 4
    replay_capacity_per_env: int = 8192
    learning_starts: int = 1024
    batch_size: int = 32
    burn_in: int = 8
    seq_len: int = 16
    train_freq: int = 16  # env iterations (total env steps = train_freq * num_envs)
    gradient_steps: int = 4
    gamma: float = 0.995
    tau: float = 0.005
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    alpha_lr: float = 3.0e-4
    init_alpha: float = 0.2
    auto_alpha: bool = True
    target_entropy_ratio: float = 0.45  # H_target = ratio * ln(216) (~2.42)
    max_grad_norm: float = 1.0
    seed: int = 42
    async_workers: bool = False
    render_buffers: bool = False
    checkpoint_dir: str = "checkpoints/sac/experiments/run1"
    checkpoint_interval: int = 16  # updates between checkpoint saves
    export_path: str | None = "submission/weights/sac_model.pt"
    initial_stage: int = 1
    resume: bool = False
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.seq_len <= 0 or self.burn_in < 0:
            raise ValueError("seq_len must be > 0 and burn_in >= 0")
        if not (0.0 <= self.gamma <= 1.0) or not (0.0 < self.tau <= 1.0):
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _slice_mem_state(state: SpatialMemoryState, k: int, b: int) -> SpatialMemoryState:
    return SpatialMemoryState(
        gru_hidden=state.gru_hidden[:, b : b + 1, :].contiguous(),
        mem_buffer=None if state.mem_buffer is None else state.mem_buffer[b : b + 1],
        mem_valid=None if state.mem_valid is None else state.mem_valid[b : b + 1],
        mem_ptr=None if state.mem_ptr is None else state.mem_ptr[b : b + 1],
    )


def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for sp, tp in zip(source.parameters(), target.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


class RecurrentDiscreteSACTrainer:
    """Trains Recurrent Joint-Discrete SAC on `doom_env` with Twin Critics & auto-entropy tuning."""

    def __init__(
        self,
        sac_cfg: SACAlgoConfig,
        model_cfg: SACModelConfig | None = None,
        rnd_cfg: RNDConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        curriculum_cfg: CurriculumConfig | None = None,
    ):
        self.cfg = sac_cfg
        self.model_cfg = model_cfg or SACModelConfig()
        self.rnd_cfg = rnd_cfg or RNDConfig(enabled=False)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.curriculum_cfg = curriculum_cfg or CurriculumConfig(
            seed=self.cfg.seed, initial_stage=self.cfg.initial_stage
        )
        self.device = _resolve_device(self.cfg.device)

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.actor = DiscreteSACActor(self.model_cfg).to(self.device)
        self.q1 = DiscreteSACQNetwork(self.model_cfg).to(self.device)
        self.q2 = DiscreteSACQNetwork(self.model_cfg).to(self.device)
        self.target_q1 = DiscreteSACQNetwork(self.model_cfg).to(self.device)
        self.target_q2 = DiscreteSACQNetwork(self.model_cfg).to(self.device)
        self.target_q1.load_state_dict(self.q1.state_dict())
        self.target_q2.load_state_dict(self.q2.state_dict())
        for p in [*self.target_q1.parameters(), *self.target_q2.parameters()]:
            p.requires_grad_(False)

        self.log_alpha = nn.Parameter(
            torch.tensor([float(np.log(max(1e-4, self.cfg.init_alpha)))], dtype=torch.float32, device=self.device)
        )
        self.target_entropy = float(self.cfg.target_entropy_ratio * np.log(NUM_COHERENT_ACTIONS))

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=self.cfg.critic_lr, eps=1e-5
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr, eps=1e-5)
        self.curiosity = RNDCuriosity(self.rnd_cfg).to(self.device)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.clamp(self.log_alpha.exp(), min=1e-4, max=5.0)

    def _run_sequence_with_burnin(
        self,
        net: DiscreteSACActor | DiscreteSACQNetwork,
        obs_seq: dict[str, torch.Tensor],
        done_seq: torch.Tensor,
        *,
        burn_in: int,
    ) -> tuple[torch.Tensor, list[Any] | None]:
        """Run GRU burn-in prefix under `no_grad`, then forward active sequence `(L_rem, B, A)`."""
        bsz = done_seq.shape[1]
        is_actor = isinstance(net, DiscreteSACActor)

        if burn_in > 0:
            burn_obs = {k: v[:burn_in] for k, v in obs_seq.items()}
            burn_done = done_seq[:burn_in]
            with torch.no_grad():
                init_s = net.initial_state(bsz, self.device)
                if is_actor:
                    _, state_after_burn = net.forward_logits_sequence(burn_obs, init_s, burn_done)
                else:
                    _, state_after_burn = net.forward_q_sequence(burn_obs, init_s, burn_done)
        else:
            state_after_burn = net.initial_state(bsz, self.device)

        active_obs = {k: v[burn_in:] for k, v in obs_seq.items()}
        active_done = done_seq[burn_in:]
        if is_actor:
            out, _ = net.forward_logits_sequence(active_obs, state_after_burn, active_done)
        else:
            out, _ = net.forward_q_sequence(active_obs, state_after_burn, active_done)
        return out, None

    def update_step(self, replay: RecurrentSequenceReplayBuffer) -> dict[str, float]:
        """Execute one gradient update step for Twin Critics, Actor, Alpha, Target Qs, and optional RND."""
        cfg = self.cfg
        total_len = cfg.burn_in + cfg.seq_len
        batch = replay.sample_sequences(
            batch_size=cfg.batch_size,
            total_seq_len=total_len,
            device=self.device,
            rng=self.rng,
        )
        b_in = cfg.burn_in
        L = cfg.seq_len

        obs_t_to_next = batch.obs_seq  # (burn_in + seq_len + 1, B, ...)
        done_t_to_next = batch.done_seq

        # 1. Twin Q Critic Update
        with torch.no_grad():
            actor_logits_all, _ = self._run_sequence_with_burnin(
                self.actor, obs_t_to_next, done_t_to_next, burn_in=b_in
            )  # (L + 1, B, 216)
            tq1_all, _ = self._run_sequence_with_burnin(
                self.target_q1, obs_t_to_next, done_t_to_next, burn_in=b_in
            )
            tq2_all, _ = self._run_sequence_with_burnin(
                self.target_q2, obs_t_to_next, done_t_to_next, burn_in=b_in
            )

            next_logits = actor_logits_all[1:]  # (L, B, 216)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = F.log_softmax(next_logits, dim=-1)
            next_min_q = torch.min(tq1_all[1:], tq2_all[1:])
            alpha_val = self.alpha.detach()
            v_next = (next_probs * (next_min_q - alpha_val * next_log_probs)).sum(dim=-1)  # (L, B)

            # Evaluate exact final_obs soft value for any truncated steps inside active window [b_in : b_in + L]
            if batch.trunc_final_obs is not None and batch.trunc_final_indices:
                trunc_items = [
                    (idx, k - b_in, b)
                    for idx, (k, b) in enumerate(batch.trunc_final_indices)
                    if b_in <= k < b_in + L
                ]
                if trunc_items:
                    sel_idx = torch.tensor([it[0] for it in trunc_items], dtype=torch.long, device=self.device)
                    f_obs = {k: v[sel_idx] for k, v in batch.trunc_final_obs.items()}
                    f_logits, _ = self.actor.forward_logits_sequence(
                        {k: v.unsqueeze(0) for k, v in f_obs.items()},
                        self.actor.initial_state(len(trunc_items), self.device),
                        None,
                    )
                    fq1, _ = self.target_q1.forward_q_sequence(
                        {k: v.unsqueeze(0) for k, v in f_obs.items()},
                        self.target_q1.initial_state(len(trunc_items), self.device),
                        None,
                    )
                    fq2, _ = self.target_q2.forward_q_sequence(
                        {k: v.unsqueeze(0) for k, v in f_obs.items()},
                        self.target_q2.initial_state(len(trunc_items), self.device),
                        None,
                    )
                    fp = F.softmax(f_logits.squeeze(0), dim=-1)
                    flp = F.log_softmax(f_logits.squeeze(0), dim=-1)
                    fv = (fp * (torch.min(fq1.squeeze(0), fq2.squeeze(0)) - alpha_val * flp)).sum(dim=-1)
                    for j, (_, tk, tb) in enumerate(trunc_items):
                        v_next[tk, tb] = fv[j]

            rew_active = batch.reward[b_in:]
            term_active = batch.terminated[b_in:].float()
            td_target = rew_active + cfg.gamma * (1.0 - term_active) * v_next

        # Forward current Q1, Q2 over [0 : burn_in + seq_len]
        obs_curr = {k: v[:-1] for k, v in obs_t_to_next.items()}
        done_curr = done_t_to_next[:-1]
        q1_all, _ = self._run_sequence_with_burnin(self.q1, obs_curr, done_curr, burn_in=b_in)
        q2_all, _ = self._run_sequence_with_burnin(self.q2, obs_curr, done_curr, burn_in=b_in)

        act_active = batch.action_idx[b_in:].unsqueeze(-1)  # (L, B, 1)
        q1_taken = q1_all.gather(-1, act_active).squeeze(-1)
        q2_taken = q2_all.gather(-1, act_active).squeeze(-1)

        q1_loss = F.smooth_l1_loss(q1_taken, td_target)
        q2_loss = F.smooth_l1_loss(q2_taken, td_target)
        critic_loss = q1_loss + q2_loss

        self.critic_opt.zero_grad()
        critic_loss.backward()
        c_gnorm = nn.utils.clip_grad_norm_([*self.q1.parameters(), *self.q2.parameters()], cfg.max_grad_norm)
        self.critic_opt.step()

        # 2. Actor Update (Exact expectation over 216 discrete joint actions)
        logits_curr, _ = self._run_sequence_with_burnin(self.actor, obs_curr, done_curr, burn_in=b_in)
        probs = F.softmax(logits_curr, dim=-1)
        log_probs = F.log_softmax(logits_curr, dim=-1)
        with torch.no_grad():
            min_q_curr = torch.min(q1_all.detach(), q2_all.detach())
        actor_loss = (probs * (self.alpha.detach() * log_probs - min_q_curr)).sum(dim=-1).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        a_gnorm = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
        self.actor_opt.step()

        # 3. Temperature (alpha) Update
        entropy = -(probs.detach() * log_probs.detach()).sum(dim=-1)
        if cfg.auto_alpha:
            alpha_loss = -(self.log_alpha * (self.target_entropy - entropy).detach()).mean()
            # Note: d/d(log_alpha) = -(target_H - H) = H - target_H: increases alpha if H < target_H!
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(-10.0, 2.0)
            alpha_loss_val = float(alpha_loss.item())
        else:
            alpha_loss_val = 0.0

        # 4. Target Polyak Update
        _soft_update(self.q1, self.target_q1, cfg.tau)
        _soft_update(self.q2, self.target_q2, cfg.tau)

        rnd_loss = 0.0
        if self.rnd_cfg.enabled:
            flat_rnd = {k: v[b_in:].reshape(-1, *v.shape[2:]) for k, v in obs_curr.items()}
            rnd_loss = self.curiosity.update_predictor(flat_rnd)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": alpha_loss_val,
            "alpha": float(self.alpha.item()),
            "entropy": float(entropy.mean().item()),
            "mean_q": float(min_q_curr.mean().item()),
            "critic_gnorm": float(c_gnorm.item()),
            "actor_gnorm": float(a_gnorm.item()),
            "rnd_loss": rnd_loss,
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

        replay = RecurrentSequenceReplayBuffer(
            cfg.replay_capacity_per_env,
            cfg.num_envs,
            include_rgb=self.model_cfg.use_rgb,
            include_depth=self.model_cfg.use_depth,
        )
        ckpt_mgr = CheckpointManager(cfg.checkpoint_dir)
        global_step = 0
        updates = 0
        best_val_score = -1e9

        if cfg.resume and ckpt_mgr.latest_path() is not None:
            payload = ckpt_mgr.load(map_location=str(self.device))
            mstate = payload["model_state"]
            if isinstance(mstate, dict) and "actor" in mstate:
                self.actor.load_state_dict(mstate["actor"])
                self.q1.load_state_dict(mstate["q1"])
                self.q2.load_state_dict(mstate["q2"])
                self.target_q1.load_state_dict(mstate["target_q1"])
                self.target_q2.load_state_dict(mstate["target_q2"])
                self.log_alpha.data.copy_(mstate["log_alpha"].to(self.device))
            opt_state = payload.get("optimizer_state")
            if isinstance(opt_state, dict) and "actor_opt" in opt_state:
                self.actor_opt.load_state_dict(opt_state["actor_opt"])
                self.critic_opt.load_state_dict(opt_state["critic_opt"])
                self.alpha_opt.load_state_dict(opt_state["alpha_opt"])
                if opt_state.get("rnd_state") is not None:
                    self.curiosity.load_exported_state(opt_state["rnd_state"])
            if payload.get("curriculum_state") is not None:
                curriculum.load_state_dict(payload["curriculum_state"])
            meta = payload.get("metadata", {})
            global_step = int(meta.get("step", 0))
            updates = int(meta.get("update", 0))
            best_val_score = float(meta.get("val_score", -1e9))

        log_path = Path(cfg.checkpoint_dir) / "train_log.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        obs_raw, _ = vec_env.reset()
        hidden = self.actor.initial_state(cfg.num_envs, self.device)
        done_mask = np.zeros(cfg.num_envs, dtype=bool)
        ep_rewards = np.zeros(cfg.num_envs, dtype=np.float32)

        t_start = time.perf_counter()
        iters = max(0, (cfg.total_steps - global_step + cfg.num_envs - 1) // cfg.num_envs)
        min_replay_steps = max(cfg.learning_starts // cfg.num_envs, cfg.burn_in + cfg.seq_len + 2)
        last_metrics: dict[str, float] = {}

        try:
            for it in range(1, iters + 1):
                obs_np = self.actor.preprocessor.encode_numpy(obs_raw, batched=True)
                obs_t = {
                    k: (torch.as_tensor(v, device=self.device).long() if k in ("ray_hit_type", "entity_type") else torch.as_tensor(v, device=self.device).float())
                    for k, v in obs_np.items()
                }
                self.actor.eval()
                with torch.no_grad():
                    done_t = torch.as_tensor(done_mask, dtype=torch.bool, device=self.device)
                    w_state = self.actor._wrap_state(hidden)
                    mem_out, next_state = self.actor.backbone.forward_step(obs_t, w_state, done_mask=done_t)
                    logits = torch.nan_to_num(self.actor.policy_head(mem_out), nan=0.0, posinf=15.0, neginf=-15.0)
                    if global_step < cfg.learning_starts:
                        a_idx = torch.randint(0, NUM_COHERENT_ACTIONS, (cfg.num_envs,), device=self.device)
                    else:
                        a_idx = torch.distributions.Categorical(logits=logits).sample()
                    act_bin = self.actor.action_table[a_idx]
                    intr = self.curiosity.compute_intrinsic_reward(obs_t, global_step=global_step)

                next_raw, ext_rews, terms, truncs, infos = vec_env.step(act_bin.cpu().numpy())
                dones = terms | truncs
                tot_rew = ext_rews + intr.cpu().numpy()
                ep_rewards += ext_rews
                global_step += cfg.num_envs

                final_obs_map: dict[int, dict[str, np.ndarray]] = {}
                for i in range(cfg.num_envs):
                    if dones[i]:
                        if "final_observation" in infos[i]:
                            final_obs_map[i] = self.actor.preprocessor.encode_numpy(
                                infos[i]["final_observation"], batched=False
                            )
                            final_obs_map[i] = {k: v[0] for k, v in final_obs_map[i].items()}
                        fpriv = infos[i].get("final_privileged_state", {})
                        curriculum.record_episode(
                            exit_reached=bool(fpriv.get("exit_reached", False)),
                            dead=bool(fpriv.get("dead", False)),
                            kills=int(fpriv.get("kills", 0)),
                            keys_collected=int(np.sum(fpriv.get("keys", 0))),
                            episode_reward=float(ep_rewards[i]),
                        )
                        ep_rewards[i] = 0.0

                replay.add_step(
                    obs_np=obs_np,
                    action_idx=a_idx.cpu().numpy(),
                    reward=tot_rew.astype(np.float32),
                    terminated=terms,
                    truncated=truncs,
                    done_before=done_mask,
                    final_obs_by_env=final_obs_map,
                )

                hidden = self.actor._unwrap_state(next_state.detach())
                done_mask = dones
                obs_raw = next_raw

                if replay.size >= min_replay_steps and (it % cfg.train_freq == 0 or it == iters):
                    self.actor.train()
                    self.q1.train()
                    self.q2.train()
                    step_logs = [self.update_step(replay) for _ in range(cfg.gradient_steps)]
                    updates += 1
                    last_metrics = {k: float(np.mean([m[k] for m in step_logs])) for k in step_logs[0]}
                    c_metrics = curriculum.metrics()
                    elapsed = max(1e-6, time.perf_counter() - t_start)
                    rec = {
                        "update": updates,
                        "step": global_step,
                        "sps": round((it * cfg.num_envs) / elapsed, 1),
                        **{k: round(v, 5) for k, v in last_metrics.items()},
                        **{k: round(v, 4) for k, v in c_metrics.items()},
                    }
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")

                    if updates % cfg.checkpoint_interval == 0 or global_step >= cfg.total_steps:
                        val_score = float(c_metrics["exit_rate"] * 10.0 + c_metrics["mean_reward"])
                        is_best = val_score > best_val_score
                        if is_best:
                            best_val_score = val_score
                        ckpt_mgr.save(
                            model_state={
                                "actor": self.actor.state_dict(),
                                "q1": self.q1.state_dict(),
                                "q2": self.q2.state_dict(),
                                "target_q1": self.target_q1.state_dict(),
                                "target_q2": self.target_q2.state_dict(),
                                "log_alpha": self.log_alpha.detach().cpu(),
                            },
                            optimizer_state={
                                "actor_opt": self.actor_opt.state_dict(),
                                "critic_opt": self.critic_opt.state_dict(),
                                "alpha_opt": self.alpha_opt.state_dict(),
                                "rnd_state": self.curiosity.export_state(),
                            },
                            curriculum_state=curriculum.state_dict(),
                            metadata=CheckpointMetadata(
                                step=global_step,
                                update=updates,
                                episodes=int(c_metrics["total_episodes"]),
                                stage_id=int(c_metrics["stage_id"]),
                                val_score=val_score,
                                architecture=SAC_ARCHITECTURE_NAME,
                                config={"sac": asdict(cfg), "model": asdict(self.model_cfg), "rnd": asdict(self.rnd_cfg)},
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
            exported = str(
                ckpt_mgr.export_inference_weights(
                    self.actor.state_dict(),
                    out_path,
                    metadata=self.actor.export_metadata(
                        extra={"trained_steps": global_step, "curriculum_stage": int(curriculum.current_stage.stage_id)}
                    ),
                )
            )

        return {
            "architecture": SAC_ARCHITECTURE_NAME,
            "actor_param_count": sum(p.numel() for p in self.actor.parameters()),
            "total_train_params": sum(p.numel() for p in [*self.actor.parameters(), *self.q1.parameters(), *self.q2.parameters()]),
            "steps": global_step,
            "updates": updates,
            "final_metrics": curriculum.metrics(),
            "last_sac_metrics": last_metrics,
            "best_val_score": best_val_score,
            "exported_weights": exported,
            "checkpoint_dir": str(cfg.checkpoint_dir),
        }
