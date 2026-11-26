"""Map compatibility validator against the official `doom_env` wrapper."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from doom_env.mapinfo import load_mapinfo

from .env_factory import make_doom_env, resolve_wad_path, safe_close
from .observation_utils import validate_observation


@dataclass
class MapValidationResult:
    wad: str
    map_name: str
    valid: bool
    num_sectors: int = 0
    num_doors: int = 0
    num_locked_doors: int = 0
    map_format: str = ""
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_map(
    wad: str | Path,
    map_name: str = "MAP01",
    *,
    smoke_steps: int = 12,
    episode_ticks: int = 120,
    seed: int = 0,
) -> MapValidationResult:
    """Validate that a WAD map loads cleanly in `doom_env` and yields valid observations."""
    errors: list[str] = []
    warn_msgs: list[str] = []
    try:
        wad_path = resolve_wad_path(wad)
    except FileNotFoundError as exc:
        return MapValidationResult(wad=str(wad), map_name=map_name, valid=False, errors=[str(exc)])

    try:
        info = load_mapinfo(wad_path, map_name.upper())
    except Exception as exc:
        return MapValidationResult(
            wad=str(wad),
            map_name=map_name,
            valid=False,
            errors=[f"mapinfo parse failed: {type(exc).__name__}: {exc}"],
        )

    if info.num_sectors >= 2048:
        warn_msgs.append(f"num_sectors={info.num_sectors} >= 2048 ViZDoom sector reporting limit")

    locked_count = sum(1 for lock in info.door_sectors.values() if lock > 0)
    env = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            env = make_doom_env(
                wad_path,
                map_name,
                episode_ticks=episode_ticks,
                render_buffers=True,
            )
            obs, _ = env.reset(seed=seed)
            obs_errs = validate_observation(obs, env.observation_space)
            errors.extend(obs_errs)
            priv = env.privileged_state()
            if not (np.isfinite(priv["x"]) and np.isfinite(priv["y"])):
                errors.append("non-finite spawn coordinates")

            rng = np.random.default_rng(seed)
            for step_idx in range(smoke_steps):
                action = rng.integers(0, 2, size=env.action_space.shape, dtype=np.int8)
                obs, reward, term, trunc, _ = env.step(action)
                if not np.isfinite(reward):
                    errors.append(f"non-finite reward at step {step_idx}")
                step_errs = validate_observation(obs, env.observation_space)
                if step_errs:
                    errors.extend(f"step {step_idx}: {e}" for e in step_errs)
                    break
                if term or trunc:
                    break
        warn_msgs.extend(str(w.message) for w in caught)
    except Exception as exc:
        errors.append(f"runtime failure: {type(exc).__name__}: {exc}")
    finally:
        safe_close(env)

    return MapValidationResult(
        wad=str(wad),
        map_name=map_name.upper(),
        valid=(len(errors) == 0),
        num_sectors=info.num_sectors,
        num_doors=len(info.door_sectors),
        num_locked_doors=locked_count,
        map_format=info.format,
        warnings=warn_msgs,
        errors=errors,
    )
