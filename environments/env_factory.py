"""Official ViZDoom (`doom_env`) environment factory and safe lifecycle helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import vizdoom as vd
from doom_env import make_env as _official_make_env

from .interfaces import RewardShaperProtocol

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for constructing a `doom_env` instance."""

    wad: str
    map_name: str = "MAP01"
    episode_ticks: int = 2100
    render_buffers: bool = True
    render_mode: str | None = None
    seed: int | None = None


def resolve_wad_path(wad_spec: str | Path) -> Path:
    """Resolve a WAD specification into an existing filesystem path.

    Supports:
      - `builtin://freedoom2.wad` or `freedoom2.wad` -> ViZDoom bundled IWAD
      - `vizdoom://scenarios/<name>.wad` -> ViZDoom bundled scenario WADs
      - Relative paths resolved against CWD or repository root
      - Absolute filesystem paths
    """
    raw = str(wad_spec)
    vd_dir = Path(vd.__file__).resolve().parent
    if raw in ("builtin://freedoom2.wad", "freedoom2.wad"):
        p = vd_dir / "freedoom2.wad"
        if p.is_file():
            return p
    if raw.startswith("vizdoom://"):
        rel = raw[len("vizdoom://") :].lstrip("/")
        p = vd_dir / rel
        if p.is_file():
            return p
        raise FileNotFoundError(f"Bundled ViZDoom WAD not found: {p}")

    candidate = Path(raw)
    if candidate.is_file():
        return candidate.resolve()
    repo_candidate = REPO_ROOT / raw
    if repo_candidate.is_file():
        return repo_candidate.resolve()
    raise FileNotFoundError(f"WAD file not found: {wad_spec!r}")


class ShapedDoomWrapper(gym.Wrapper):
    """Training-only wrapper that applies a permitted `RewardShaperProtocol`
    using `env.privileged_state()` and the current observation, while keeping the
    agent's observation dictionary 100% untouched.
    """

    def __init__(self, env: gym.Env, reward_shaper: RewardShaperProtocol):
        super().__init__(env)
        self.reward_shaper = reward_shaper
        self._prev_priv: dict[str, Any] | None = None
        self._prev_action: np.ndarray | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        priv = self.env.unwrapped.privileged_state()
        self.reward_shaper.reset(priv, obs)
        self._prev_priv = priv
        self._prev_action = None
        info = dict(info)
        info["privileged_state"] = priv
        return obs, info

    def step(self, action):
        obs, ext_reward, terminated, truncated, info = self.env.step(action)
        curr_priv = self.env.unwrapped.privileged_state()
        assert self._prev_priv is not None, "call reset() before step()"
        step_info = dict(info)
        step_info["action"] = action
        step_info["prev_action"] = self._prev_action
        breakdown = self.reward_shaper.compute(
            self._prev_priv,
            curr_priv,
            obs,
            float(ext_reward),
            bool(terminated),
            bool(truncated),
            step_info,
        )
        self._prev_priv = curr_priv
        self._prev_action = np.asarray(action, dtype=np.int8).copy()
        info = dict(info)
        info["external_reward"] = float(ext_reward)
        info["reward_breakdown"] = breakdown
        info["privileged_state"] = curr_priv
        return obs, float(breakdown.total), terminated, truncated, info

    def privileged_state(self) -> dict[str, Any]:
        return self.env.unwrapped.privileged_state()

    def sector_polygons(self):
        return self.env.unwrapped.sector_polygons()


def make_doom_env(
    wad: str | Path,
    map_name: str = "MAP01",
    *,
    episode_ticks: int = 2100,
    render_buffers: bool = True,
    render_mode: str | None = None,
    reward_shaper: RewardShaperProtocol | None = None,
) -> gym.Env:
    """Create an official `DoomEnv` instance using exact `doom_env.make_env` parameters.

    Args:
        wad: Path or `vizdoom://` / `builtin://` WAD spec.
        map_name: Lump name (e.g. `"MAP01"`).
        episode_ticks: Episode tick limit (default 2100 = 60s game time).
        render_buffers: Set False to skip RGB/depth rendering for faster CPU simulation.
        render_mode: Optional Gymnasium render mode (`"rgb_array"` or `None`).
        reward_shaper: Optional training-only reward shaper wrapper.
    """
    wad_path = resolve_wad_path(wad)
    env = _official_make_env(
        str(wad_path),
        map_name.upper(),
        episode_ticks=int(episode_ticks),
        render_buffers=bool(render_buffers),
        render_mode=render_mode,
    )
    if reward_shaper is not None:
        env = ShapedDoomWrapper(env, reward_shaper)
    return env


def safe_close(env: gym.Env | None) -> None:
    """Safely close a Gymnasium environment without raising on double-close."""
    if env is None:
        return
    try:
        env.close()
    except Exception:
        pass
