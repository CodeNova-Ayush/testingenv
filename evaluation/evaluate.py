"""Offline held-out evaluation runner for DOOM-MIND `DoomAgent`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from doom_env import action_space as official_action_space
from doom_env import observation_space as official_observation_space

from environments.env_factory import make_doom_env, safe_close
from environments.interfaces import validate_action_array
from environments.map_registry import MapEntry, MapRegistry
from evaluation.metrics import EpisodeMetrics, EpisodeTracker, aggregate_metrics


def evaluate_agent(
    agent,
    entries: list[MapEntry],
    *,
    seeds: tuple[int, ...] = (0,),
    render_buffers: bool = True,
    param_count: int = 0,
) -> dict[str, Any]:
    """Evaluate an initialized `DoomAgent` across `entries` x `seeds`.

    Strictly passes ONLY official observations to `agent.act(obs)` and calls
    `agent.reset()` before every episode.
    """
    episodes: list[EpisodeMetrics] = []
    by_category: dict[str, list[EpisodeMetrics]] = {}

    for entry in entries:
        for seed in seeds:
            env = make_doom_env(
                entry.wad_path,
                entry.map_name,
                episode_ticks=entry.episode_ticks,
                render_buffers=render_buffers,
            )
            try:
                obs, _ = env.reset(seed=seed)
                t0 = time.perf_counter()
                agent.reset()
                reset_ms = (time.perf_counter() - t0) * 1000.0

                tracker = EpisodeTracker(
                    map_id=entry.map_id,
                    category=entry.category,
                    split=entry.split,
                    difficulty=entry.difficulty,
                    seed=seed,
                )
                tracker.start(env.privileged_state(), obs, reset_ms=reset_ms)

                while True:
                    ta = time.perf_counter()
                    raw_action = agent.act(obs)
                    dt = time.perf_counter() - ta
                    action = validate_action_array(raw_action, env.action_space.shape)

                    obs, _, term, trunc, _ = env.step(action)
                    tracker.record_step(env.privileged_state(), obs, action, dt)
                    if term or trunc:
                        break

                ep = tracker.finalize(env.privileged_state(), param_count=param_count)
                episodes.append(ep)
                by_category.setdefault(entry.category, []).append(ep)
            finally:
                safe_close(env)

    return {
        "overall": aggregate_metrics(episodes),
        "by_category": {cat: aggregate_metrics(eps) for cat, eps in sorted(by_category.items())},
        "episodes": [ep.to_dict() for ep in episodes],
    }


def evaluate_checkpoint(
    *,
    splits: tuple[str, ...] = ("val",),
    categories: list[str] | None = None,
    seeds: tuple[int, ...] = (0,),
    device: str = "cpu",
    max_maps: int | None = None,
    weights_path: str | None = None,
    output_json: str | None = None,
) -> dict[str, Any]:
    """Instantiate `submission.agent.DoomAgent` and evaluate on `MapRegistry` splits."""
    from submission.agent import DoomAgent

    registry = MapRegistry.load()
    entries = registry.filter(splits=list(splits), categories=categories, validated_only=True)
    if max_maps is not None:
        entries = entries[:max_maps]
    if not entries:
        raise ValueError(f"No validated maps found for splits={splits}, categories={categories}")

    t_init = time.perf_counter()
    if weights_path is not None:
        agent = DoomAgent(official_observation_space(), official_action_space(), device, weights_path=weights_path)
    else:
        agent = DoomAgent(official_observation_space(), official_action_space(), device)
    init_ms = (time.perf_counter() - t_init) * 1000.0

    param_count = int(getattr(agent, "param_count", 0))
    res = evaluate_agent(agent, entries, seeds=seeds, render_buffers=True, param_count=param_count)
    res["init_ms"] = init_ms
    res["device"] = device
    res["splits"] = list(splits)

    if output_json:
        p = Path(output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate DOOM-MIND submission agent")
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-maps", type=int, default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    res = evaluate_checkpoint(
        splits=tuple(args.splits),
        categories=args.categories,
        seeds=tuple(args.seeds),
        device=args.device,
        max_maps=args.max_maps,
        weights_path=args.weights,
        output_json=args.out,
    )
    print(json.dumps({"init_ms": res["init_ms"], "overall": res["overall"], "by_category": res["by_category"]}, indent=2))


if __name__ == "__main__":
    main()
