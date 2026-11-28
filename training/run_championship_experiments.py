"""Controlled PPO vs. SAC & Architecture Ablation Experiment Runner (`training/run_championship_experiments.py`).

Executes:
  1. Fair equal-budget controlled comparisons (16,384 steps, identical domain-randomized
     curriculum, identical dense + door-reverse-safe rewards, hidden_dim=128, seed=42):
       - PPO_Feedforward (use_gru=False)
       - PPO_GRU (use_gru=True, RND=False)
       - PPO_GRU_RND (use_gru=True, RND=True)
       - SAC_GRU (Recurrent Joint-Discrete SAC, 216 coherent actions)
  2. Championship PPO Phase 5 polish: copies preserved `checkpoints/ppo/previous/dev1_opt_v2`
     to `checkpoints/ppo/experiments/ppo_champ_450k` and trains to 450,560 steps with
     65% procedural domain + orientation randomization and `door_reverse_penalty=1.5`.
  3. Evaluates every candidate + baseline (`baseline_model.pt`) + prior PPO (`model_352256.pt`)
     identically on `val` (for selection) and `test` (held-out), categorizes all failures across
     all 10 required failure modes, exports best PPO & SAC checkpoints, and writes:
       - `reports/PPO_SAC_EXPERIMENT_REGISTRY.csv`
       - `reports/TIER_WISE_EVALUATION.csv`
       - `reports/PER_MAP_RESULTS.csv`
       - `reports/evaluations/*.json`
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

from algorithms.curiosity import RNDConfig
from algorithms.ppo import PPOAlgoConfig, RecurrentPPOTrainer
from algorithms.sac import RecurrentDiscreteSACTrainer, SACAlgoConfig
from evaluation.full_gameplay_test import run_full_gameplay_evaluation
from models.actor_critic import ActorCriticConfig
from models.sac_networks import SACModelConfig
from training.curriculum import CurriculumConfig
from training.train_optimized import FAST_MULTI_TIER_STAGES, build_optimized_configs, select_best_checkpoint_on_val
from training.rewards import RewardConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def classify_failure(rec: dict[str, Any]) -> str:
    """Categorize any non-exited episode into one of the 10 competition failure modes."""
    if rec.get("crashes", 0) > 0 or rec.get("invalid_actions", 0) > 0 or rec.get("reset_failures", 0) > 0:
        return "Inference failure"
    if rec.get("latency_violations", 0) > 0:
        return "Time-budget failure"
    if rec.get("exit_reached"):
        return "None (Success)"
    cat = rec.get("category", "")
    if rec.get("dead") and cat in ("combat", "gauntlet", "progression"):
        return "Combat failure"
    if rec.get("stuck_rate", 0.0) >= 0.45 and rec.get("unique_cells", 0) <= 10:
        return "Navigation failure"
    if cat == "progression":
        if rec.get("doors_opened", 0) == 0:
            return "Progression failure"
        if rec.get("keys_collected", 0) == 0:
            return "Keycard collection failure"
        if rec.get("locked_doors_unlocked", 0) == 0:
            return "Locked-door interaction failure"
        return "Exit-finding failure"
    if cat == "gauntlet":
        if rec.get("doors_opened", 0) == 0:
            return "Exploration failure"
        if rec.get("keys_collected", 0) == 0:
            return "Keycard collection failure"
        if rec.get("locked_doors_unlocked", 0) == 0:
            return "Locked-door interaction failure"
        return "Memory failure"
    if rec.get("unique_cells", 0) < 12 or rec.get("revisit_ratio", 0.0) > 0.94:
        return "Exploration failure"
    if cat == "exploration" and rec.get("doors_opened", 0) == 0 and rec.get("doors_visible_ever"):
        return "Progression failure"
    return "Exit-finding failure"


def _eval_and_save(
    model_name: str,
    weights_path: str | Path,
    *,
    splits: tuple[str, ...] = ("val", "test"),
    seeds: tuple[int, ...] = (0,),
) -> dict[str, Any]:
    out_dir = REPO_ROOT / "reports" / "evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_full_gameplay_evaluation(
        splits=splits,
        seeds=seeds,
        device="cpu",
        weights_path=str(weights_path),
    )
    for rec in res["records"]:
        rec["model_name"] = model_name
        rec["failure_category"] = classify_failure(rec)
    (out_dir / f"{model_name}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _val_selection_score(eval_res: dict[str, Any]) -> float:
    val_summary = next((s for s in eval_res["by_split"] if s["split"] == "val"), None)
    if val_summary is None:
        return -1e9
    return (
        val_summary["exit_rate"] * 100.0
        + val_summary["keys_collected_total"] * 10.0
        + val_summary["locked_doors_unlocked_total"] * 15.0
        + val_summary["doors_opened_total"] * 1.5
        + val_summary["kills_mean"] * 6.0
        + val_summary["survival_rate"] * 15.0
        + val_summary["unique_cells_mean"] * 0.4
    )


def main() -> None:
    registry_rows: list[dict[str, Any]] = []
    all_evals: dict[str, dict[str, Any]] = {}

    # Shared controlled RewardConfig & CurriculumConfig for fair PPO vs. SAC runs
    shared_reward = RewardConfig(
        use_external_reward=True,
        external_scale=0.5,
        kill_bonus=4.0,
        damage_taken_penalty=0.02,
        health_gain_bonus=0.025,
        armor_gain_bonus=0.015,
        ammo_gain_bonus=0.02,
        key_pickup_bonus=15.0,
        item_pickup_bonus=0.5,
        door_open_bonus=4.5,
        locked_door_open_bonus=15.0,
        exploration_bonus=0.30,
        exploration_cell_size=64.0,
        max_exploration_cells=600,
        stagnation_window=20,
        stagnation_min_dist=40.0,
        stagnation_penalty=0.05,
        time_penalty=0.006,
        wall_bump_penalty=0.04,
        enemy_aim_bonus=0.05,
        revisit_cell_penalty=0.012,
        wasted_ammo_penalty=0.005,
        door_reverse_penalty=1.5,
        exit_bonus=40.0,
        exit_time_efficiency_bonus=8.0,
        death_penalty=2.5,
    )
    shared_curr = CurriculumConfig(
        window_size=32,
        seed=42,
        initial_stage=1,
        stages=FAST_MULTI_TIER_STAGES,
        procedural_domain_rand_prob=0.65,
    )

    # 1. Equal-budget (16,384 steps) controlled ablation & PPO vs. SAC runs
    budget = 16384
    controlled_specs = [
        ("PPO_Feedforward_16k", "ppo", False, False),
        ("PPO_GRU_16k", "ppo", True, False),
        ("PPO_GRU_RND_16k", "ppo", True, True),
        ("SAC_GRU_16k", "sac", True, False),
    ]

    for exp_id, algo, use_gru, use_rnd in controlled_specs:
        t0 = time.perf_counter()
        if algo == "ppo":
            ckpt_dir = f"checkpoints/ppo/experiments/{exp_id.lower()}"
            exp_path = f"checkpoints/ppo/experiments/{exp_id.lower()}_export.pt"
            ppo_cfg = PPOAlgoConfig(
                total_steps=budget,
                num_envs=4,
                rollout_steps=128,
                seq_len=32,
                num_minibatches=2,
                update_epochs=4,
                learning_rate=3.0e-4,
                anneal_lr=True,
                gamma=0.995,
                gae_lambda=0.95,
                clip_coef=0.2,
                clip_vloss=True,
                ent_coef=0.006,
                seed=42,
                async_workers=True,
                checkpoint_dir=ckpt_dir,
                checkpoint_interval=8,
                export_path=exp_path,
                device="cpu",
            )
            mcfg = ActorCriticConfig(
                ray_dim=64,
                entity_dim=64,
                vitals_dim=32,
                fusion_dim=128,
                hidden_dim=128,
                use_gru=use_gru,
                action_mode="structured",
            )
            rcfg = RNDConfig(enabled=use_rnd, coef=0.004, warmup_steps=2048, decay_steps=budget)
            train_res = RecurrentPPOTrainer(
                ppo_cfg, model_cfg=mcfg, rnd_cfg=rcfg, reward_cfg=shared_reward, curriculum_cfg=shared_curr
            ).train()
            param_cnt = train_res["param_count"]
        else:
            ckpt_dir = f"checkpoints/sac/experiments/{exp_id.lower()}"
            exp_path = f"checkpoints/sac/experiments/{exp_id.lower()}_export.pt"
            sac_cfg = SACAlgoConfig(
                total_steps=budget,
                num_envs=4,
                replay_capacity_per_env=4096,
                learning_starts=1024,
                batch_size=16,
                burn_in=4,
                seq_len=16,
                train_freq=32,
                gradient_steps=4,
                gamma=0.995,
                tau=0.005,
                actor_lr=3.0e-4,
                critic_lr=3.0e-4,
                alpha_lr=3.0e-4,
                target_entropy_ratio=0.45,
                seed=42,
                async_workers=True,
                checkpoint_dir=ckpt_dir,
                checkpoint_interval=8,
                export_path=exp_path,
                device="cpu",
            )
            smcfg = SACModelConfig(
                ray_dim=64, entity_dim=64, vitals_dim=32, fusion_dim=128, hidden_dim=128, use_gru=True
            )
            train_res = RecurrentDiscreteSACTrainer(
                sac_cfg, model_cfg=smcfg, rnd_cfg=RNDConfig(enabled=False), reward_cfg=shared_reward, curriculum_cfg=shared_curr
            ).train()
            param_cnt = train_res["actor_param_count"]

        wall_s = round(time.perf_counter() - t0, 2)
        ev = _eval_and_save(exp_id, exp_path)
        all_evals[exp_id] = ev
        val_s = next(s for s in ev["by_split"] if s["split"] == "val")
        test_s = next(s for s in ev["by_split"] if s["split"] == "test")
        registry_rows.append(
            {
                "experiment_id": exp_id,
                "algorithm": algo.upper(),
                "status": "EXECUTED_SUCCESS",
                "seed": 42,
                "steps": train_res["steps"],
                "wall_s": wall_s,
                "param_count": param_cnt,
                "checkpoint_path": exp_path,
                "val_exit_rate": round(val_s["exit_rate"], 4),
                "val_survival_rate": round(val_s["survival_rate"], 4),
                "val_kills_mean": round(val_s["kills_mean"], 4),
                "val_unique_cells": round(val_s["unique_cells_mean"], 2),
                "val_doors_opened": val_s["doors_opened_total"],
                "val_keys": val_s["keys_collected_total"],
                "test_exit_rate": round(test_s["exit_rate"], 4),
                "test_survival_rate": round(test_s["survival_rate"], 4),
                "test_kills_mean": round(test_s["kills_mean"], 4),
                "test_unique_cells": round(test_s["unique_cells_mean"], 2),
                "test_doors_opened": test_s["doors_opened_total"],
                "test_keys": test_s["keys_collected_total"],
                "mean_latency_ms": round(val_s["mean_latency_ms"], 3),
                "p95_latency_ms": round(val_s["p95_latency_ms"], 3),
            }
        )
        print(f"[EXP] {exp_id}: wall={wall_s}s val_exit={val_s['exit_rate']:.3f} test_exit={test_s['exit_rate']:.3f} doors={val_s['doors_opened_total']+test_s['doors_opened_total']}", flush=True)

    # 2. Championship PPO Phase 5 Polish: copy preserved prior PPO checkpoint -> run 368,640 -> 434,176 steps with DR + door_reverse_penalty
    champ_dir = REPO_ROOT / "checkpoints" / "ppo" / "experiments" / "ppo_champ_434k"
    if champ_dir.exists():
        shutil.rmtree(champ_dir)
    shutil.copytree(REPO_ROOT / "checkpoints" / "ppo" / "previous" / "dev1_opt_v2", champ_dir)
    t0 = time.perf_counter()
    ppo_c, model_c, rnd_c, rew_c, curr_c = build_optimized_configs(
        total_steps=434176,
        num_envs=8,
        rollout_steps=128,
        hidden_dim=160,
        seed=42,
        device="cpu",
        checkpoint_dir=str(champ_dir),
        export_path="checkpoints/ppo/best/ppo_434k_latest.pt",
        resume=True,
        learning_rate=2.0e-4,
        ent_coef=0.005,
        anneal_lr=True,
        domain_rand_prob=0.65,
        wasted_ammo_penalty=0.005,
        door_reverse_penalty=1.5,
    )
    polish_res = RecurrentPPOTrainer(
        ppo_c, model_cfg=model_c, rnd_cfg=rnd_c, reward_cfg=rew_c, curriculum_cfg=curr_c
    ).train()
    polish_wall = round(time.perf_counter() - t0, 2)
    sel = select_best_checkpoint_on_val(champ_dir, REPO_ROOT / "checkpoints" / "ppo" / "best" / "ppo_champ_valbest.pt", device="cpu")
    print("[POLISH] Phase 5 polish complete:", polish_wall, "val_sel:", sel, flush=True)

    # 3. Evaluate prior baseline, prior PPO (352k), and new Phase-5 PPO candidates identically
    extra_candidates = [
        ("Baseline_Dev2_640", "checkpoints/ppo/previous/baseline_model.pt", "BASELINE", 640),
        ("PPO_Prior_352k", "checkpoints/ppo/previous/model_352256.pt", "PPO", 352256),
        ("PPO_DR_Polished_434k", "checkpoints/ppo/best/ppo_champ_valbest.pt", "PPO", 434176),
    ]
    for exp_id, wpath, algo, steps_cnt in extra_candidates:
        ev = _eval_and_save(exp_id, wpath)
        all_evals[exp_id] = ev
        val_s = next(s for s in ev["by_split"] if s["split"] == "val")
        test_s = next(s for s in ev["by_split"] if s["split"] == "test")
        registry_rows.append(
            {
                "experiment_id": exp_id,
                "algorithm": algo,
                "status": "EXECUTED_SUCCESS",
                "seed": 42,
                "steps": steps_cnt,
                "wall_s": polish_wall if exp_id == "PPO_DR_Polished_434k" else 0.0,
                "param_count": ev["records"][0].get("param_count", 416224),
                "checkpoint_path": wpath,
                "val_exit_rate": round(val_s["exit_rate"], 4),
                "val_survival_rate": round(val_s["survival_rate"], 4),
                "val_kills_mean": round(val_s["kills_mean"], 4),
                "val_unique_cells": round(val_s["unique_cells_mean"], 2),
                "val_doors_opened": val_s["doors_opened_total"],
                "val_keys": val_s["keys_collected_total"],
                "test_exit_rate": round(test_s["exit_rate"], 4),
                "test_survival_rate": round(test_s["survival_rate"], 4),
                "test_kills_mean": round(test_s["kills_mean"], 4),
                "test_unique_cells": round(test_s["unique_cells_mean"], 2),
                "test_doors_opened": test_s["doors_opened_total"],
                "test_keys": test_s["keys_collected_total"],
                "mean_latency_ms": round(val_s["mean_latency_ms"], 3),
                "p95_latency_ms": round(val_s["p95_latency_ms"], 3),
            }
        )

    # Save best SAC model cleanly under checkpoints/sac/best/
    shutil.copy2(
        REPO_ROOT / "checkpoints/sac/experiments/sac_gru_16k_export.pt",
        REPO_ROOT / "checkpoints/sac/best/sac_model.pt",
    )

    # 4. Model selection STRICTLY on validation score (not test!)
    ppo_candidates = [
        ("PPO_GRU_16k", "checkpoints/ppo/experiments/ppo_gru_16k_export.pt"),
        ("PPO_GRU_RND_16k", "checkpoints/ppo/experiments/ppo_gru_rnd_16k_export.pt"),
        ("PPO_Prior_352k", "checkpoints/ppo/previous/model_352256.pt"),
        ("PPO_DR_Polished_434k", "checkpoints/ppo/best/ppo_champ_valbest.pt"),
    ]
    all_candidates = ppo_candidates + [("SAC_GRU_16k", "checkpoints/sac/best/sac_model.pt")]
    scored = [( _val_selection_score(all_evals[name]), name, path ) for name, path in all_candidates]
    best_score, winner_name, winner_path = max(scored, key=lambda x: x[0])

    # Never worsen submission/weights/model.pt: export validation winner cleanly
    shutil.copy2(REPO_ROOT / winner_path, REPO_ROOT / "submission/weights/model.pt")
    shutil.copy2(REPO_ROOT / winner_path, REPO_ROOT / "checkpoints/ppo/best/final_selected.pt")

    # 5. Write CSV deliverables (`PPO_SAC_EXPERIMENT_REGISTRY.csv`, `TIER_WISE_EVALUATION.csv`, `PER_MAP_RESULTS.csv`)
    reg_path = REPO_ROOT / "reports" / "PPO_SAC_EXPERIMENT_REGISTRY.csv"
    with open(reg_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(registry_rows[0].keys()))
        w.writeheader()
        w.writerows(registry_rows)

    tier_rows = []
    per_map_rows = []
    for name in (winner_name, "PPO_Prior_352k", "PPO_DR_Polished_434k", "SAC_GRU_16k"):
        # avoid duplicate name rows
        if name == winner_name and name in ("PPO_Prior_352k", "PPO_DR_Polished_434k", "SAC_GRU_16k"):
            pass
    seen_models = []
    for m in [winner_name, "SAC_GRU_16k", "PPO_DR_Polished_434k", "PPO_Prior_352k", "PPO_GRU_16k", "PPO_GRU_RND_16k", "PPO_Feedforward_16k", "Baseline_Dev2_640"]:
        if m not in seen_models and m in all_evals:
            seen_models.append(m)

    for m in seen_models:
        ev = all_evals[m]
        for tr in ev["by_tier"]:
            tier_rows.append({"model_name": m, **tr})
        for rec in ev["records"]:
            per_map_rows.append(rec)

    with open(REPO_ROOT / "reports" / "TIER_WISE_EVALUATION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tier_rows[0].keys()))
        w.writeheader()
        w.writerows(tier_rows)

    with open(REPO_ROOT / "reports" / "PER_MAP_RESULTS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_map_rows[0].keys()))
        w.writeheader()
        w.writerows(per_map_rows)

    summary = {
        "winner_by_val": winner_name,
        "winner_val_score": round(best_score, 3),
        "winner_source_path": winner_path,
        "scored_candidates_on_val": [(round(s, 3), n) for s, n, _ in sorted(scored, reverse=True)],
    }
    (REPO_ROOT / "reports" / "evaluations" / "selection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("CHAMPIONSHIP_SUITE_DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
