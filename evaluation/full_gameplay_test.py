"""Comprehensive tier-by-tier gameplay evaluation & diagnostics runner (`evaluation/full_gameplay_test.py`).

Evaluates `DoomAgent` (strictly offline, official observations only) across
all four competition tiers (Combat, Exploration, Progression, Gauntlet),
recording combat, exploration, progression, reliability, behavioral failure modes,
and latency metrics into CSV and JSON reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from doom_env import action_space as official_action_space
from doom_env import limits as L
from doom_env import observation_space as official_observation_space
from doom_env import spaces as S

from environments.env_factory import make_doom_env, safe_close
from environments.interfaces import validate_action_array
from environments.map_registry import MapEntry, MapRegistry
from evaluation.metrics import EpisodeTracker

CATEGORY_TO_TIER = {
    "combat": "Tier 1: Combat & Survival",
    "navigation": "Tier 2: Navigation",
    "exploration": "Tier 2: Multi-Room Exploration",
    "progression": "Tier 3: Keycard & Locked-Door Progression",
    "gauntlet": "Tier 4: Full Gauntlet",
}


@dataclass
class GameplayEpisodeRecord:
    map_id: str
    map_name: str
    category: str
    tier: str
    split: str
    difficulty: int
    seed: int
    decisions: int
    ticks_used: int
    episode_ticks_cap: int
    total_ext_reward: float

    # Combat
    kills: int
    damage_taken: float
    health_remaining: float
    dead: bool
    survived: bool
    ammo_spent: float

    # Exploration
    unique_cells: int
    path_distance: float
    revisit_ratio: float
    stuck_rate: float

    # Progression
    keys_visible_ever: bool
    keys_collected: int
    doors_visible_ever: bool
    locked_doors_visible_ever: bool
    doors_opened: int
    locked_doors_unlocked: int
    exit_reached: bool

    # Behavioral failure diagnostics
    attack_fraction: float
    use_fraction: float
    move_fraction: float
    noop_fraction: float

    # Reliability & Performance
    crashes: int
    invalid_actions: int
    reset_failures: int
    latency_violations: int
    reset_ms: float
    first_action_ms: float
    mean_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    error: str = ""


def evaluate_single_episode(
    agent,
    entry: MapEntry,
    *,
    seed: int = 0,
    episode_ticks: int | None = None,
    render_buffers: bool = True,
) -> GameplayEpisodeRecord:
    ticks_cap = int(episode_ticks if episode_ticks is not None else entry.episode_ticks)
    tier = CATEGORY_TO_TIER.get(entry.category, entry.category)
    env = None

    crashes = 0
    invalid_actions = 0
    reset_failures = 0
    latency_violations = 0
    total_ext_reward = 0.0
    keys_visible_ever = False
    doors_visible_ever = False
    locked_doors_visible_ever = False

    attack_steps = 0
    use_steps = 0
    move_steps = 0
    noop_steps = 0

    key_type_id = S.ENTITY_TYPES.index("key")
    ray_door_id = S.RAY_HIT_TYPES.index("door")
    ray_locked_id = S.RAY_HIT_TYPES.index("locked_door")

    try:
        env = make_doom_env(
            entry.wad_path,
            entry.map_name,
            episode_ticks=ticks_cap,
            render_buffers=render_buffers,
        )
        obs, _ = env.reset(seed=seed)

        t_rst = time.perf_counter()
        try:
            agent.reset()
        except Exception as exc:
            reset_failures += 1
            raise RuntimeError(f"agent.reset() failed: {exc}") from exc
        reset_ms = (time.perf_counter() - t_rst) * 1000.0
        if reset_ms > L.RESET_TIMEOUT_S * 1000.0:
            latency_violations += 1

        tracker = EpisodeTracker(
            map_id=entry.map_id,
            category=entry.category,
            split=entry.split,
            difficulty=entry.difficulty,
            seed=seed,
        )
        tracker.start(env.privileged_state(), obs, reset_ms=reset_ms)

        step_idx = 0
        while True:
            # Track permitted sensory detections (for progression diagnostics)
            emask = obs["visible_entities"]["mask"].astype(bool)
            etypes = obs["visible_entities"]["entity_type"][emask]
            if np.any(etypes == key_type_id):
                keys_visible_ever = True
            rhits = obs["rays"]["hit_type"]
            if np.any(rhits == ray_door_id):
                doors_visible_ever = True
            if np.any(rhits == ray_locked_id):
                locked_doors_visible_ever = True

            t0 = time.perf_counter()
            raw_action = agent.act(obs)
            dt = time.perf_counter() - t0
            limit_s = L.FIRST_ACT_TIMEOUT_S if step_idx == 0 else L.ACT_TIMEOUT_S
            if dt > limit_s:
                latency_violations += 1

            try:
                action = validate_action_array(raw_action, env.action_space.shape)
            except Exception:
                invalid_actions += 1
                raise

            if action[6] == 1:
                attack_steps += 1
            if action[7] == 1:
                use_steps += 1
            if np.any(action[:4] == 1):
                move_steps += 1
            if np.all(action == 0):
                noop_steps += 1

            obs, ext_r, term, trunc, _ = env.step(action)
            total_ext_reward += float(ext_r)
            tracker.record_step(env.privileged_state(), obs, action, dt)
            step_idx += 1
            if term or trunc:
                break

        ep = tracker.finalize(env.privileged_state(), param_count=int(getattr(agent, "param_count", 0)))
        if sum(tracker.latencies_s) > L.agent_budget_s(ticks_cap):
            latency_violations += 1
        n = max(1, ep.steps)
        return GameplayEpisodeRecord(
            map_id=entry.map_id,
            map_name=entry.map_name,
            category=entry.category,
            tier=tier,
            split=entry.split,
            difficulty=entry.difficulty,
            seed=seed,
            decisions=ep.steps,
            ticks_used=ep.ticks_used,
            episode_ticks_cap=ticks_cap,
            total_ext_reward=total_ext_reward,
            kills=ep.kills,
            damage_taken=ep.damage_taken,
            health_remaining=ep.health_remaining,
            dead=ep.dead,
            survived=not ep.dead,
            ammo_spent=ep.ammo_spent,
            unique_cells=ep.unique_cells,
            path_distance=ep.path_distance,
            revisit_ratio=ep.revisit_ratio,
            stuck_rate=ep.stuck_rate,
            keys_visible_ever=keys_visible_ever,
            keys_collected=ep.keys_collected,
            doors_visible_ever=doors_visible_ever,
            locked_doors_visible_ever=locked_doors_visible_ever,
            doors_opened=ep.doors_opened,
            locked_doors_unlocked=ep.locked_doors_opened,
            exit_reached=ep.exit_reached,
            attack_fraction=attack_steps / n,
            use_fraction=use_steps / n,
            move_fraction=move_steps / n,
            noop_fraction=noop_steps / n,
            crashes=crashes,
            invalid_actions=invalid_actions,
            reset_failures=reset_failures,
            latency_violations=latency_violations,
            reset_ms=ep.reset_ms,
            first_action_ms=ep.first_action_ms,
            mean_latency_ms=ep.mean_latency_ms,
            p95_latency_ms=ep.p95_latency_ms,
            max_latency_ms=ep.max_latency_ms,
        )
    except Exception as exc:
        crashes += 1
        return GameplayEpisodeRecord(
            map_id=entry.map_id,
            map_name=entry.map_name,
            category=entry.category,
            tier=tier,
            split=entry.split,
            difficulty=entry.difficulty,
            seed=seed,
            decisions=0,
            ticks_used=0,
            episode_ticks_cap=ticks_cap,
            total_ext_reward=total_ext_reward,
            kills=0,
            damage_taken=0.0,
            health_remaining=0.0,
            dead=True,
            survived=False,
            ammo_spent=0.0,
            unique_cells=0,
            path_distance=0.0,
            revisit_ratio=0.0,
            stuck_rate=0.0,
            keys_visible_ever=keys_visible_ever,
            keys_collected=0,
            doors_visible_ever=doors_visible_ever,
            locked_doors_visible_ever=locked_doors_visible_ever,
            doors_opened=0,
            locked_doors_unlocked=0,
            exit_reached=False,
            attack_fraction=0.0,
            use_fraction=0.0,
            move_fraction=0.0,
            noop_fraction=0.0,
            crashes=crashes,
            invalid_actions=invalid_actions,
            reset_failures=reset_failures,
            latency_violations=latency_violations,
            reset_ms=0.0,
            first_action_ms=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
            max_latency_ms=0.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        safe_close(env)


def summarize_by_group(records: list[GameplayEpisodeRecord], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[GameplayEpisodeRecord]] = {}
    for r in records:
        groups.setdefault(str(getattr(r, key)), []).append(r)

    rows = []
    for gname, eps in sorted(groups.items()):
        n = len(eps)
        rows.append(
            {
                key: gname,
                "episodes": n,
                "exits": sum(1 for e in eps if e.exit_reached),
                "exit_rate": float(np.mean([float(e.exit_reached) for e in eps])),
                "survival_rate": float(np.mean([float(e.survived) for e in eps])),
                "kills_mean": float(np.mean([e.kills for e in eps])),
                "kills_std": float(np.std([e.kills for e in eps])),
                "damage_mean": float(np.mean([e.damage_taken for e in eps])),
                "unique_cells_mean": float(np.mean([e.unique_cells for e in eps])),
                "unique_cells_std": float(np.std([e.unique_cells for e in eps])),
                "stuck_rate_mean": float(np.mean([e.stuck_rate for e in eps])),
                "keys_collected_total": sum(e.keys_collected for e in eps),
                "doors_opened_total": sum(e.doors_opened for e in eps),
                "locked_doors_unlocked_total": sum(e.locked_doors_unlocked for e in eps),
                "mean_latency_ms": float(np.mean([e.mean_latency_ms for e in eps])),
                "p95_latency_ms": float(np.mean([e.p95_latency_ms for e in eps])),
                "max_latency_ms": float(np.max([e.max_latency_ms for e in eps])),
                "crashes": sum(e.crashes for e in eps),
                "invalid_actions": sum(e.invalid_actions for e in eps),
                "latency_violations": sum(e.latency_violations for e in eps),
            }
        )
    return rows


def run_full_gameplay_evaluation(
    *,
    splits: tuple[str, ...] = ("val", "test"),
    seeds: tuple[int, ...] = (0,),
    device: str = "cpu",
    weights_path: str | None = None,
    per_map_csv: str | Path | None = "reports/PER_MAP_EVALUATION.csv",
    tier_csv: str | Path | None = "reports/TIER_EVALUATION_SUMMARY.csv",
) -> dict[str, Any]:
    from submission.agent import DoomAgent

    reg = MapRegistry.load()
    entries = reg.filter(splits=list(splits), validated_only=True)
    t_init0 = time.perf_counter()
    agent = (
        DoomAgent(official_observation_space(), official_action_space(), device, weights_path=weights_path)
        if weights_path is not None
        else DoomAgent(official_observation_space(), official_action_space(), device)
    )
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    records: list[GameplayEpisodeRecord] = []
    for entry in entries:
        for seed in seeds:
            records.append(evaluate_single_episode(agent, entry, seed=seed))

    tier_rows = summarize_by_group(records, "tier")
    split_rows = summarize_by_group(records, "split")

    if per_map_csv:
        p = Path(per_map_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        dicts = [asdict(r) for r in records]
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dicts[0].keys()))
            writer.writeheader()
            writer.writerows(dicts)

    if tier_csv:
        p = Path(tier_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(tier_rows[0].keys()))
            writer.writeheader()
            writer.writerows(tier_rows)

    return {
        "init_ms": init_ms,
        "param_count": int(getattr(agent, "param_count", 0)),
        "total_episodes": len(records),
        "by_tier": tier_rows,
        "by_split": split_rows,
        "records": [asdict(r) for r in records],
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run full multi-tier gameplay evaluation")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--per-map-csv", default="reports/PER_MAP_EVALUATION.csv")
    ap.add_argument("--tier-csv", default="reports/TIER_EVALUATION_SUMMARY.csv")
    args = ap.parse_args(argv)

    res = run_full_gameplay_evaluation(
        splits=tuple(args.splits),
        seeds=tuple(args.seeds),
        device=args.device,
        weights_path=args.weights,
        per_map_csv=args.per_map_csv,
        tier_csv=args.tier_csv,
    )
    print(json.dumps({"init_ms": res["init_ms"], "total_episodes": res["total_episodes"], "by_split": res["by_split"], "by_tier": res["by_tier"]}, indent=2))


if __name__ == "__main__":
    main()
