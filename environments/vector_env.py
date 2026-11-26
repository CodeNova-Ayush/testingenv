"""Vectorized ViZDoom environment runners (`SyncVectorDoomEnv` and `SubprocVectorDoomEnv`).

Supports multi-map sampling / curriculum switching across episodes, optional
training-only reward shaping, and clean process cleanup across macOS and Linux.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .env_factory import make_doom_env, safe_close
from .interfaces import RewardShaperProtocol


@dataclass
class EnvSlotSpec:
    wad: str
    map_name: str = "MAP01"
    episode_ticks: int = 2100
    seed: int = 0


def _stack_obs(obs_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a list of raw `doom_env` observations into batched NumPy arrays."""
    return {
        "rgb": np.stack([o["rgb"] for o in obs_list], axis=0),
        "depth": np.stack([o["depth"] for o in obs_list], axis=0),
        "vitals": np.stack([o["vitals"] for o in obs_list], axis=0),
        "rays": {
            "distance": np.stack([o["rays"]["distance"] for o in obs_list], axis=0),
            "hit_type": np.stack([o["rays"]["hit_type"] for o in obs_list], axis=0),
        },
        "visible_entities": {
            "features": np.stack([o["visible_entities"]["features"] for o in obs_list], axis=0),
            "entity_type": np.stack([o["visible_entities"]["entity_type"] for o in obs_list], axis=0),
            "mask": np.stack([o["visible_entities"]["mask"] for o in obs_list], axis=0),
        },
    }


class SyncVectorDoomEnv:
    """Synchronous multi-map vectorized wrapper over `doom_env`.

    Automatically resets completed episodes, optionally calling `map_sampler(env_idx)`
    to pick the next map/seed on reset so curriculum stages update seamlessly.
    """

    def __init__(
        self,
        specs: list[EnvSlotSpec],
        *,
        render_buffers: bool = False,
        reward_shaper_fn: Callable[[], RewardShaperProtocol] | None = None,
        map_sampler: Callable[[int], EnvSlotSpec] | None = None,
    ):
        if not specs:
            raise ValueError("SyncVectorDoomEnv requires at least one EnvSlotSpec")
        self.num_envs = len(specs)
        self.specs = list(specs)
        self.render_buffers = render_buffers
        self.reward_shaper_fn = reward_shaper_fn
        self.map_sampler = map_sampler

        self._envs = [self._build_env(s) for s in self.specs]
        self.observation_space = self._envs[0].observation_space
        self.action_space = self._envs[0].action_space
        self._closed = False

    def _build_env(self, spec: EnvSlotSpec):
        shaper = self.reward_shaper_fn() if self.reward_shaper_fn is not None else None
        return make_doom_env(
            spec.wad,
            spec.map_name,
            episode_ticks=spec.episode_ticks,
            render_buffers=self.render_buffers,
            reward_shaper=shaper,
        )

    def _switch_slot(self, idx: int, new_spec: EnvSlotSpec) -> None:
        old = self.specs[idx]
        if (
            new_spec.wad != old.wad
            or new_spec.map_name != old.map_name
            or new_spec.episode_ticks != old.episode_ticks
        ):
            safe_close(self._envs[idx])
            self._envs[idx] = self._build_env(new_spec)
        self.specs[idx] = new_spec

    def reset(self, seeds: list[int] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        obs_list, infos = [], []
        for i, env in enumerate(self._envs):
            if self.map_sampler is not None and seeds is None:
                self._switch_slot(i, self.map_sampler(i))
            seed = seeds[i] if seeds is not None else self.specs[i].seed
            obs, info = self._envs[i].reset(seed=seed)
            info = dict(info)
            info["map_spec"] = self.specs[i]
            obs_list.append(obs)
            infos.append(info)
        return _stack_obs(obs_list), infos

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        actions = np.asarray(actions)
        if actions.shape[0] != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {actions.shape}")

        obs_list = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []

        for i in range(self.num_envs):
            obs, rew, term, trunc, info = self._envs[i].step(actions[i])
            rewards[i] = float(rew)
            terminated[i] = bool(term)
            truncated[i] = bool(trunc)
            info = dict(info)
            info["map_spec"] = self.specs[i]

            if term or trunc:
                info["final_observation"] = obs
                info["final_privileged_state"] = self._envs[i].unwrapped.privileged_state()
                if self.map_sampler is not None:
                    self._switch_slot(i, self.map_sampler(i))
                obs, reset_info = self._envs[i].reset(seed=self.specs[i].seed)
                info["reset_info"] = reset_info
            obs_list.append(obs)
            infos.append(info)

        return _stack_obs(obs_list), rewards, terminated, truncated, infos

    def set_slot_spec(self, idx: int, spec: EnvSlotSpec) -> None:
        self._switch_slot(idx, spec)

    def privileged_states(self) -> list[dict[str, Any]]:
        return [e.unwrapped.privileged_state() for e in self._envs]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for e in self._envs:
                safe_close(e)


def _worker_loop(
    conn,
    init_spec: EnvSlotSpec,
    render_buffers: bool,
    reward_shaper_fn: Callable[[], RewardShaperProtocol] | None,
) -> None:
    current_spec = init_spec

    def _make(spec: EnvSlotSpec):
        shaper = reward_shaper_fn() if reward_shaper_fn is not None else None
        return make_doom_env(
            spec.wad,
            spec.map_name,
            episode_ticks=spec.episode_ticks,
            render_buffers=render_buffers,
            reward_shaper=shaper,
        )

    env = _make(current_spec)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                spec, seed = payload
                if spec is not None and (
                    spec.wad != current_spec.wad
                    or spec.map_name != current_spec.map_name
                    or spec.episode_ticks != current_spec.episode_ticks
                ):
                    safe_close(env)
                    current_spec = spec
                    env = _make(current_spec)
                elif spec is not None:
                    current_spec = spec
                obs, info = env.reset(seed=seed if seed is not None else current_spec.seed)
                info = dict(info)
                info["map_spec"] = current_spec
                conn.send((obs, info))
            elif cmd == "step":
                action, next_spec = payload
                obs, rew, term, trunc, info = env.step(action)
                info = dict(info)
                info["map_spec"] = current_spec
                if term or trunc:
                    info["final_observation"] = obs
                    info["final_privileged_state"] = env.unwrapped.privileged_state()
                    if next_spec is not None:
                        if (
                            next_spec.wad != current_spec.wad
                            or next_spec.map_name != current_spec.map_name
                            or next_spec.episode_ticks != current_spec.episode_ticks
                        ):
                            safe_close(env)
                            current_spec = next_spec
                            env = _make(current_spec)
                        else:
                            current_spec = next_spec
                    obs, reset_info = env.reset(seed=current_spec.seed)
                    info["reset_info"] = reset_info
                conn.send((obs, float(rew), bool(term), bool(trunc), info))
            elif cmd == "priv":
                conn.send(env.unwrapped.privileged_state())
            elif cmd == "close":
                break
    finally:
        safe_close(env)
        conn.close()


class SubprocVectorDoomEnv:
    """Multiprocess vectorized ViZDoom runner using spawned worker processes."""

    def __init__(
        self,
        specs: list[EnvSlotSpec],
        *,
        render_buffers: bool = False,
        reward_shaper_fn: Callable[[], RewardShaperProtocol] | None = None,
        map_sampler: Callable[[int], EnvSlotSpec] | None = None,
    ):
        if not specs:
            raise ValueError("SubprocVectorDoomEnv requires at least one EnvSlotSpec")
        self.num_envs = len(specs)
        self.specs = list(specs)
        self.map_sampler = map_sampler
        self._pending_specs: list[EnvSlotSpec | None] = [
            map_sampler(i) if map_sampler is not None else None for i in range(self.num_envs)
        ]
        self._closed = False

        ctx = mp.get_context("spawn")
        self._remotes = []
        self._procs = []
        for s in self.specs:
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(child_conn, s, render_buffers, reward_shaper_fn),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._remotes.append(parent_conn)
            self._procs.append(proc)

        # Probe spaces from a lightweight helper without blocking worker startup
        probe = make_doom_env(specs[0].wad, specs[0].map_name, episode_ticks=specs[0].episode_ticks, render_buffers=False)
        self.observation_space = probe.observation_space
        self.action_space = probe.action_space
        probe.close()

    def reset(self, seeds: list[int] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        for i, remote in enumerate(self._remotes):
            spec = self.map_sampler(i) if (self.map_sampler is not None and seeds is None) else None
            if spec is not None:
                self.specs[i] = spec
            seed = seeds[i] if seeds is not None else self.specs[i].seed
            remote.send(("reset", (spec, seed)))
        results = [r.recv() for r in self._remotes]
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]
        return _stack_obs(obs_list), infos

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        actions = np.asarray(actions)
        if actions.shape[0] != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {actions.shape}")
        for i, remote in enumerate(self._remotes):
            remote.send(("step", (actions[i], self._pending_specs[i])))
        results = [r.recv() for r in self._remotes]
        obs_list = [r[0] for r in results]
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminated = np.array([r[2] for r in results], dtype=bool)
        truncated = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        for i in range(self.num_envs):
            if (terminated[i] or truncated[i]) and self.map_sampler is not None:
                if self._pending_specs[i] is not None:
                    self.specs[i] = self._pending_specs[i]
                self._pending_specs[i] = self.map_sampler(i)
        return _stack_obs(obs_list), rewards, terminated, truncated, infos

    def privileged_states(self) -> list[dict[str, Any]]:
        for r in self._remotes:
            r.send(("priv", None))
        return [r.recv() for r in self._remotes]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for r in self._remotes:
                try:
                    r.send(("close", None))
                except Exception:
                    pass
            for p in self._procs:
                p.join(timeout=5)
                if p.is_alive():
                    p.terminate()


def make_vector_env(
    specs: list[EnvSlotSpec],
    *,
    async_workers: bool = False,
    render_buffers: bool = False,
    reward_shaper_fn: Callable[[], RewardShaperProtocol] | None = None,
    map_sampler: Callable[[int], EnvSlotSpec] | None = None,
):
    """Create either `SubprocVectorDoomEnv` (async) or `SyncVectorDoomEnv`."""
    cls = SubprocVectorDoomEnv if async_workers else SyncVectorDoomEnv
    return cls(
        specs,
        render_buffers=render_buffers,
        reward_shaper_fn=reward_shaper_fn,
        map_sampler=map_sampler,
    )


def benchmark_vector_env(
    wad: str = "maps/two_rooms.wad",
    map_name: str = "MAP01",
    num_envs: int = 2,
    steps: int = 200,
    *,
    async_workers: bool = False,
    render_buffers: bool = False,
) -> dict[str, float]:
    """Measure environment throughput (env-steps per second) for tuning worker counts."""
    specs = [EnvSlotSpec(wad=wad, map_name=map_name, seed=i) for i in range(num_envs)]
    vec = make_vector_env(specs, async_workers=async_workers, render_buffers=render_buffers)
    rng = np.random.default_rng(0)
    try:
        vec.reset()
        t0 = time.perf_counter()
        for _ in range(steps):
            actions = rng.integers(0, 2, size=(num_envs, 9), dtype=np.int8)
            vec.step(actions)
        elapsed = time.perf_counter() - t0
    finally:
        vec.close()
    total_steps = num_envs * steps
    return {
        "num_envs": float(num_envs),
        "steps_per_env": float(steps),
        "total_env_steps": float(total_steps),
        "elapsed_s": elapsed,
        "steps_per_second": total_steps / max(elapsed, 1e-9),
    }
