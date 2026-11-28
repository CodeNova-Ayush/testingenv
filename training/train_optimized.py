"""Optimized Multi-Tier Recurrent PPO training script for DOOM-MIND (`training/train_optimized.py`).

Uses:
  - Non-conflicting factored structured action head (`action_mode='structured'`)
  - CircularRayEncoder + EntityAttentionEncoder + VitalsEncoder + MultimodalFusion + GRU SpatialMemoryCore
  - Clipped value & policy PPO losses with dense spatial/combat/key/door reward shaping
  - Fast progressive 4-stage multi-tier curriculum culminating in balanced all-category training
  - Automatic held-out `val` selection so the strongest generalizing weights are exported
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from algorithms.curiosity import RNDConfig
from algorithms.ppo import PPOAlgoConfig, RecurrentPPOTrainer
from algorithms.sac import RecurrentDiscreteSACTrainer, SACAlgoConfig
from models.actor_critic import ActorCriticConfig
from models.sac_networks import SACModelConfig
from training.checkpoints import CheckpointManager
from training.curriculum import CurriculumConfig, StageSpec
from training.rewards import RewardConfig

FAST_MULTI_TIER_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id=1,
        name="All-Category Fundamentals (Diff 1-3)",
        primary_categories=("navigation", "combat", "exploration", "progression", "gauntlet"),
        replay_categories=(),
        replay_prob=0.0,
        min_difficulty=1,
        max_difficulty=3,
        min_episodes=32,
        target_exit_rate=0.20,
        target_survival_rate=0.50,
    ),
    StageSpec(
        stage_id=2,
        name="All-Tier Intermediate Mastery (Diff 1-4)",
        primary_categories=("combat", "exploration", "progression", "gauntlet"),
        replay_categories=("navigation",),
        replay_prob=0.15,
        min_difficulty=1,
        max_difficulty=4,
        min_episodes=48,
        target_exit_rate=0.20,
        target_survival_rate=0.45,
        target_key_rate=0.08,
    ),
    StageSpec(
        stage_id=3,
        name="Full Competition Suite (Diff 1-5)",
        primary_categories=("combat", "navigation", "exploration", "progression", "gauntlet"),
        replay_categories=(),
        replay_prob=0.0,
        min_difficulty=1,
        max_difficulty=5,
        min_episodes=120,
        target_exit_rate=0.75,
        target_survival_rate=0.75,
    ),
)

CHAMPIONSHIP_FOCUS_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id=1,
        name="Tier-3/4 Key & Exploration Focus (Diff 1-3)",
        primary_categories=("progression", "exploration", "gauntlet"),
        replay_categories=("combat", "navigation"),
        replay_prob=0.25,
        min_difficulty=1,
        max_difficulty=3,
        min_episodes=48,
        target_exit_rate=0.25,
        target_survival_rate=0.55,
        target_key_rate=0.15,
    ),
    StageSpec(
        stage_id=2,
        name="All-Tier Mastery + Progression Priority (Diff 1-4)",
        primary_categories=("progression", "gauntlet", "exploration"),
        replay_categories=("combat", "navigation"),
        replay_prob=0.25,
        min_difficulty=1,
        max_difficulty=4,
        min_episodes=80,
        target_exit_rate=0.40,
        target_survival_rate=0.65,
        target_key_rate=0.25,
    ),
    StageSpec(
        stage_id=3,
        name="Full Competition Gauntlet & Unlocks (Diff 1-5)",
        primary_categories=("progression", "gauntlet", "exploration", "combat", "navigation"),
        replay_categories=("progression", "gauntlet"),
        replay_prob=0.35,
        min_difficulty=1,
        max_difficulty=5,
        min_episodes=160,
        target_exit_rate=0.80,
        target_survival_rate=0.80,
    ),
)


def build_optimized_configs(
    *,
    total_steps: int = 81920,
    num_envs: int = 8,
    rollout_steps: int = 128,
    seed: int = 42,
    device: str = "auto",
    checkpoint_dir: str = "checkpoints/dev1_optimized",
    export_path: str = "submission/weights/model.pt",
    resume: bool = False,
    hidden_dim: int = 160,
    rnd_enabled: bool = False,
    learning_rate: float | None = None,
    ent_coef: float = 0.006,
    anneal_lr: bool | None = None,
    domain_rand_prob: float = 0.65,
    wasted_ammo_penalty: float = 0.005,
    door_reverse_penalty: float = 1.5,
    use_spam_penalty: float = 0.0,
    locked_door_nokey_penalty: float = 0.0,
    use_rgb: bool = False,
    curriculum_profile: str = "balanced",
) -> tuple[PPOAlgoConfig, ActorCriticConfig, RNDConfig, RewardConfig, CurriculumConfig]:
    lr = learning_rate if learning_rate is not None else (2.5e-4 if resume else 3.0e-4)
    do_anneal = anneal_lr if anneal_lr is not None else True
    ppo_cfg = PPOAlgoConfig(
        total_steps=total_steps,
        num_envs=num_envs,
        rollout_steps=rollout_steps,
        seq_len=32,
        num_minibatches=4 if num_envs >= 4 else 1,
        update_epochs=4,
        learning_rate=lr,
        anneal_lr=do_anneal,
        gamma=0.995,
        gae_lambda=0.95,
        clip_coef=0.2,
        clip_vloss=True,
        vf_coef=0.5,
        ent_coef=ent_coef,
        max_grad_norm=0.5,
        seed=seed,
        async_workers=True,
        render_buffers=use_rgb,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval=8,
        export_path=export_path,
        export_best=False,
        resume=resume,
        device=device,
    )
    model_cfg = ActorCriticConfig(
        ray_dim=96,
        entity_dim=80,
        vitals_dim=48,
        visual_dim=64,
        fusion_dim=hidden_dim,
        hidden_dim=hidden_dim,
        use_gru=True,
        use_episodic_memory=False,
        use_rgb=use_rgb,
        action_mode="structured",
    )
    rnd_cfg = RNDConfig(
        enabled=rnd_enabled,
        coef=0.004,
        warmup_steps=16384,
        decay_steps=max(total_steps, 65536),
    )
    reward_cfg = RewardConfig(
        use_external_reward=True,
        external_scale=0.5,
        kill_bonus=4.0,
        damage_taken_penalty=0.02,
        health_gain_bonus=0.025,
        armor_gain_bonus=0.015,
        ammo_gain_bonus=0.02,
        key_pickup_bonus=20.0 if curriculum_profile == "championship" else 15.0,
        item_pickup_bonus=0.5,
        door_open_bonus=6.0 if curriculum_profile == "championship" else 4.5,
        locked_door_open_bonus=25.0 if curriculum_profile == "championship" else 15.0,
        exploration_bonus=0.30,
        exploration_cell_size=64.0,
        max_exploration_cells=600,
        stagnation_window=20,
        stagnation_min_dist=40.0,
        stagnation_penalty=0.05,
        time_penalty=0.006,
        move_progress_bonus=0.0,
        wall_bump_penalty=0.04,
        enemy_aim_bonus=0.05,
        revisit_cell_penalty=0.012,
        wasted_ammo_penalty=wasted_ammo_penalty,
        door_reverse_penalty=door_reverse_penalty,
        use_spam_penalty=use_spam_penalty,
        locked_door_nokey_penalty=locked_door_nokey_penalty,
        exit_bonus=45.0 if curriculum_profile == "championship" else 40.0,
        exit_time_efficiency_bonus=8.0,
        death_penalty=2.5,
    )
    stages = CHAMPIONSHIP_FOCUS_STAGES if curriculum_profile == "championship" else FAST_MULTI_TIER_STAGES
    curriculum_cfg = CurriculumConfig(
        window_size=32,
        seed=seed,
        initial_stage=1,
        stages=stages,
        procedural_domain_rand_prob=domain_rand_prob,
    )
    return ppo_cfg, model_cfg, rnd_cfg, reward_cfg, curriculum_cfg


def select_best_checkpoint_on_val(
    checkpoint_dir: str | Path,
    export_path: str | Path,
    *,
    device: str = "cpu",
    max_val_maps: int | None = None,
) -> dict:
    """Evaluate `best.pt` and `latest.pt` on `val` split and export whichever achieves higher gameplay score."""
    from evaluation.evaluate import evaluate_checkpoint

    import torch

    ckpt_mgr = CheckpointManager(checkpoint_dir)
    candidates = []
    seen_paths: list[Path] = []
    for p in [*sorted(ckpt_mgr.dir.glob("ckpt_step_*.pt")), ckpt_mgr.dir / "best.pt", ckpt_mgr.dir / "latest.pt"]:
        if p.is_file() and p not in seen_paths:
            seen_paths.append(p)
    for p in seen_paths:
        name = p.name
        payload = torch.load(p, map_location=device, weights_only=False)
        tmp_export = ckpt_mgr.dir / f"_eval_{name}"
        meta = payload.get("metadata", {})
        cfg_meta = meta.get("config", {}).get("model")
        ckpt_mgr.export_inference_weights(
            payload["model_state"]["actor"]
            if isinstance(payload["model_state"], dict) and "actor" in payload["model_state"]
            else payload["model_state"],
            tmp_export,
            metadata={
                "architecture": meta.get("architecture", "doom_mind_recurrent_v1"),
                "model_config": cfg_meta,
                "trained_steps": meta.get("step", 0),
                "curriculum_stage": meta.get("stage_id", 1),
            },
        )
        ev = evaluate_checkpoint(
            splits=("val",),
            seeds=(0,),
            device=device,
            max_maps=max_val_maps,
            weights_path=str(tmp_export),
        )
        ov = ev["overall"]
        score = (
            ov["exit_reached"]["mean"] * 100.0
            + ov["keys_collected"]["mean"] * 20.0
            + ov["doors_opened"]["mean"] * 5.0
            + ov["locked_doors_opened"]["mean"] * 15.0
            + ov["kills"]["mean"] * 5.0
            + ov["unique_cells"]["mean"] * 0.5
            + ov["dead"]["mean"] * -15.0
        )
        candidates.append({"name": name, "score": score, "overall": ov, "tmp_export": tmp_export})

    if not candidates:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    winner = max(candidates, key=lambda c: c["score"])
    out = Path(export_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(winner["tmp_export"].read_bytes())
    for c in candidates:
        c["tmp_export"].unlink(missing_ok=True)
    return {
        "winner": winner["name"],
        "val_selection_score": winner["score"],
        "winner_val_summary": {
            "exit_rate": winner["overall"]["exit_reached"]["mean"],
            "survival_rate": 1.0 - winner["overall"]["dead"]["mean"],
            "kills_mean": winner["overall"]["kills"]["mean"],
            "unique_cells_mean": winner["overall"]["unique_cells"]["mean"],
            "stuck_rate_mean": winner["overall"]["stuck_rate"]["mean"],
            "keys_mean": winner["overall"]["keys_collected"]["mean"],
            "doors_mean": winner["overall"]["doors_opened"]["mean"],
        },
        "exported": str(out),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Optimized Multi-Tier DOOM-MIND Training")
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--total-steps", type=int, default=81920)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--hidden-dim", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoint-dir", default="checkpoints/dev1_optimized")
    ap.add_argument("--export-path", default="submission/weights/model.pt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rnd", action="store_true")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ent-coef", type=float, default=0.006)
    ap.add_argument("--domain-rand-prob", type=float, default=0.65)
    ap.add_argument("--wasted-ammo-penalty", type=float, default=0.005)
    ap.add_argument("--door-reverse-penalty", type=float, default=1.5)
    ap.add_argument("--use-spam-penalty", type=float, default=0.0)
    ap.add_argument("--locked-door-nokey-penalty", type=float, default=0.0)
    ap.add_argument("--use-rgb", action="store_true")
    ap.add_argument("--curriculum-profile", choices=["balanced", "championship"], default="balanced")
    ap.add_argument("--select-best", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    ppo_cfg, model_cfg, rnd_cfg, reward_cfg, curriculum_cfg = build_optimized_configs(
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        export_path=args.export_path,
        resume=args.resume,
        hidden_dim=args.hidden_dim,
        rnd_enabled=args.rnd,
        learning_rate=args.lr,
        ent_coef=args.ent_coef,
        domain_rand_prob=args.domain_rand_prob,
        wasted_ammo_penalty=args.wasted_ammo_penalty,
        door_reverse_penalty=args.door_reverse_penalty,
        use_spam_penalty=args.use_spam_penalty,
        locked_door_nokey_penalty=args.locked_door_nokey_penalty,
        use_rgb=args.use_rgb,
        curriculum_profile=args.curriculum_profile,
    )
    if args.algo == "sac":
        sac_cfg = SACAlgoConfig(
            total_steps=args.total_steps,
            num_envs=args.num_envs,
            replay_capacity_per_env=max(4096, args.total_steps // max(1, args.num_envs)),
            learning_starts=min(2048, max(256, args.total_steps // 16)),
            batch_size=16,
            burn_in=4,
            seq_len=16,
            train_freq=32,
            gradient_steps=4,
            actor_lr=args.lr or 3e-4,
            critic_lr=args.lr or 3e-4,
            seed=args.seed,
            async_workers=True,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_interval=8,
            export_path=args.export_path,
            resume=args.resume,
            device=args.device,
        )
        sac_mcfg = SACModelConfig(
            ray_dim=model_cfg.ray_dim,
            entity_dim=model_cfg.entity_dim,
            vitals_dim=model_cfg.vitals_dim,
            fusion_dim=args.hidden_dim,
            hidden_dim=args.hidden_dim,
            use_gru=True,
        )
        trainer = RecurrentDiscreteSACTrainer(
            sac_cfg,
            model_cfg=sac_mcfg,
            rnd_cfg=rnd_cfg,
            reward_cfg=reward_cfg,
            curriculum_cfg=curriculum_cfg,
        )
    else:
        trainer = RecurrentPPOTrainer(
            ppo_cfg,
            model_cfg=model_cfg,
            rnd_cfg=rnd_cfg,
            reward_cfg=reward_cfg,
            curriculum_cfg=curriculum_cfg,
        )
    res = trainer.train()
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    if args.select_best:
        res["val_selection"] = select_best_checkpoint_on_val(
            args.checkpoint_dir, args.export_path, device="cpu"
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
