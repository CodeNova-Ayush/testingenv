"""Observation inspection, schema validation, and shared preprocessing utilities.

All preprocessing here uses ONLY the official observation dictionary defined in
`docs/CONTRACT.md` and `env/doom_env/spaces.py`. Both training and
`submission/agent.py` call `preprocess_observation` to guarantee identical inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from doom_env import spaces as S

NUM_RAY_HIT_TYPES = len(S.RAY_HIT_TYPES)
NUM_ENTITY_TYPES = len(S.ENTITY_TYPES)
VITALS_DIM = len(S.VITALS_FIELDS)
NUM_RAYS = S.NUM_RAYS
MAX_ENTITIES = S.MAX_ENTITIES
ENTITY_FEATURE_DIM = len(S.ENTITY_FEATURES)


def validate_observation(
    obs: dict[str, Any],
    observation_space=None,
    *,
    strict_space: bool = True,
) -> list[str]:
    """Check an observation dictionary against the official contract.

    Returns a list of human-readable error strings (empty if valid).
    """
    errors: list[str] = []
    expected_keys = {"rgb", "depth", "vitals", "rays", "visible_entities"}
    if not isinstance(obs, dict):
        return [f"Observation must be dict, got {type(obs).__name__}"]

    missing = expected_keys - set(obs.keys())
    if missing:
        errors.append(f"Missing top-level keys: {sorted(missing)}")
        return errors

    # Shapes & dtypes
    checks = [
        ("rgb", (S.SCREEN_HEIGHT, S.SCREEN_WIDTH, 3), np.uint8),
        ("depth", (S.SCREEN_HEIGHT, S.SCREEN_WIDTH), np.uint8),
        ("vitals", (VITALS_DIM,), np.float32),
    ]
    for key, shape, dtype in checks:
        arr = obs[key]
        if not isinstance(arr, np.ndarray):
            errors.append(f"{key} must be np.ndarray, got {type(arr).__name__}")
            continue
        if arr.shape != shape:
            errors.append(f"{key} shape {arr.shape} != {shape}")
        if arr.dtype != dtype:
            errors.append(f"{key} dtype {arr.dtype} != {dtype}")
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            errors.append(f"{key} contains NaN or Inf")

    # Rays
    rays = obs.get("rays")
    if not isinstance(rays, dict) or set(rays.keys()) < {"distance", "hit_type"}:
        errors.append("rays must contain 'distance' and 'hit_type'")
    else:
        rdist = rays["distance"]
        rhit = rays["hit_type"]
        if rdist.shape != (NUM_RAYS,) or rdist.dtype != np.float32:
            errors.append(f"rays.distance invalid shape/dtype: {rdist.shape}/{rdist.dtype}")
        elif not np.all(np.isfinite(rdist)) or np.any(rdist < 0.0) or np.any(rdist > 1.0):
            errors.append(f"rays.distance out of [0, 1] or non-finite: [{rdist.min()}, {rdist.max()}]")
        if rhit.shape != (NUM_RAYS,):
            errors.append(f"rays.hit_type invalid shape: {rhit.shape}")
        elif np.any(rhit < 0) or np.any(rhit >= NUM_RAY_HIT_TYPES):
            errors.append(f"rays.hit_type out of [0, {NUM_RAY_HIT_TYPES - 1}]")

    # Visible entities
    ents = obs.get("visible_entities")
    if not isinstance(ents, dict) or set(ents.keys()) < {"features", "entity_type", "mask"}:
        errors.append("visible_entities must contain 'features', 'entity_type', 'mask'")
    else:
        efeat = ents["features"]
        etype = ents["entity_type"]
        emask = ents["mask"]
        if efeat.shape != (MAX_ENTITIES, ENTITY_FEATURE_DIM) or efeat.dtype != np.float32:
            errors.append(f"visible_entities.features invalid shape/dtype: {efeat.shape}/{efeat.dtype}")
        elif not np.all(np.isfinite(efeat)):
            errors.append("visible_entities.features contains NaN or Inf")
        if etype.shape != (MAX_ENTITIES,):
            errors.append(f"visible_entities.entity_type invalid shape: {etype.shape}")
        elif np.any(etype < 0) or np.any(etype >= NUM_ENTITY_TYPES):
            errors.append(f"visible_entities.entity_type out of [0, {NUM_ENTITY_TYPES - 1}]")
        if emask.shape != (MAX_ENTITIES,):
            errors.append(f"visible_entities.mask invalid shape: {emask.shape}")
        elif not np.all((emask == 0) | (emask == 1)):
            errors.append("visible_entities.mask must contain only 0 and 1")
        else:
            # Verify masked-out entries are clean zero-padded
            inactive = emask == 0
            if np.any(etype[inactive] != 0):
                errors.append("visible_entities.entity_type non-zero for masked-out slot")
            if np.any(efeat[inactive] != 0.0):
                errors.append("visible_entities.features non-zero for masked-out slot")

    if strict_space and observation_space is not None and not observation_space.contains(obs):
        errors.append("gymnasium observation_space.contains(obs) returned False")

    return errors


def inspect_observation(obs: dict[str, Any], action_space=None) -> dict[str, Any]:
    """Extract structured summary statistics for an observation and optional action space."""

    def _stats(arr: np.ndarray) -> dict[str, Any]:
        finite = np.isfinite(arr) if np.issubdtype(arr.dtype, np.floating) else np.ones(arr.shape, dtype=bool)
        return {
            "shape": tuple(arr.shape),
            "dtype": str(arr.dtype),
            "min": float(arr[finite].min()) if finite.any() else None,
            "max": float(arr[finite].max()) if finite.any() else None,
            "non_finite": int((~finite).sum()),
        }

    mask = obs["visible_entities"]["mask"].astype(bool)
    active_types = [S.ENTITY_TYPES[int(t)] for t in obs["visible_entities"]["entity_type"][mask]]
    ray_counts = {
        name: int((obs["rays"]["hit_type"] == idx).sum())
        for idx, name in enumerate(S.RAY_HIT_TYPES)
    }
    vitals_map = {
        name: float(obs["vitals"][idx]) for name, idx in S.VITALS_INDEX.items()
    }

    summary: dict[str, Any] = {
        "fields": {
            "rgb": _stats(obs["rgb"]),
            "depth": _stats(obs["depth"]),
            "vitals": _stats(obs["vitals"]),
            "rays.distance": _stats(obs["rays"]["distance"]),
            "rays.hit_type": _stats(obs["rays"]["hit_type"]),
            "visible_entities.features": _stats(obs["visible_entities"]["features"]),
            "visible_entities.entity_type": _stats(obs["visible_entities"]["entity_type"]),
            "visible_entities.mask": _stats(obs["visible_entities"]["mask"]),
        },
        "ray_hit_counts": ray_counts,
        "visible_entity_count": int(mask.sum()),
        "visible_entity_types": active_types,
        "vitals_named": vitals_map,
        "validation_errors": validate_observation(obs),
    }
    if action_space is not None:
        summary["action_space"] = {
            "type": type(action_space).__name__,
            "shape": tuple(action_space.shape),
            "dtype": str(action_space.dtype),
            "buttons": list(S.BUTTONS),
        }
    return summary


def format_observation_report(obs: dict[str, Any], action_space=None) -> str:
    """Format a human-readable observation and action-space inspection report."""
    info = inspect_observation(obs, action_space=action_space)
    lines = ["=== DOOM-MIND Observation Inspection ==="]
    for name, st in info["fields"].items():
        lines.append(
            f"  {name:<30} shape={str(st['shape']):<16} dtype={st['dtype']:<8} "
            f"min={st['min']} max={st['max']} non_finite={st['non_finite']}"
        )
    lines.append(f"  Ray hit types: {info['ray_hit_counts']}")
    lines.append(
        f"  Visible entities: {info['visible_entity_count']}/{MAX_ENTITIES} -> {info['visible_entity_types']}"
    )
    v = info["vitals_named"]
    keys = [k for k in S.VITALS_FIELDS[8:14] if v[k] > 0.5]
    lines.append(
        f"  Vitals: HP={v['health']:.0f}, Armor={v['armor']:.0f}, "
        f"Wpn={int(v['selected_weapon'])} (ammo={v['selected_weapon_ammo']:.0f}), "
        f"Vel=({v['vel_forward']:.2f}, {v['vel_right']:.2f}, {v['vel_up']:.2f}), Keys={keys}"
    )
    if "action_space" in info:
        asp = info["action_space"]
        lines.append(f"  Action space: {asp['type']} shape={asp['shape']} buttons={asp['buttons']}")
    if info["validation_errors"]:
        lines.append(f"  ERRORS: {info['validation_errors']}")
    else:
        lines.append("  Schema status: VALID")
    return "\n".join(lines)


def preprocess_observation(
    obs: dict[str, Any],
    *,
    include_pixels: bool = False,
) -> dict[str, np.ndarray]:
    """Convert raw `doom_env` observation into normalized, finite NumPy arrays.

    Safe for both single-step inference and batched collation:
      - `ray_distance`: (64,) float32 in [0, 1]
      - `ray_hit_type`: (64,) int64 in [0, 5]
      - `entity_features`: (32, 5) float32 (velocities scaled by 1/20 and clipped)
      - `entity_type`: (32,) int64 in [0, 11]
      - `entity_mask`: (32,) float32 in {0.0, 1.0}
      - `vitals`: (17,) float32 normalized and clipped to [-10, 10]
      - optional `rgb`: (3, 120, 160) float32 in [0, 1]
      - optional `depth`: (1, 120, 160) float32 in [0, 1]
    """
    ray_dist = np.nan_to_num(
        np.asarray(obs["rays"]["distance"], dtype=np.float32),
        nan=1.0,
        posinf=1.0,
        neginf=0.0,
    )
    ray_dist = np.clip(ray_dist, 0.0, 1.0)
    ray_hit = np.clip(
        np.asarray(obs["rays"]["hit_type"], dtype=np.int64),
        0,
        NUM_RAY_HIT_TYPES - 1,
    )

    ent_mask = (np.asarray(obs["visible_entities"]["mask"], dtype=np.float32) > 0.5).astype(np.float32)
    ent_type = np.clip(
        np.asarray(obs["visible_entities"]["entity_type"], dtype=np.int64),
        0,
        NUM_ENTITY_TYPES - 1,
    )
    ent_type = np.where(ent_mask > 0.5, ent_type, 0)

    raw_ent_feat = np.nan_to_num(
        np.asarray(obs["visible_entities"]["features"], dtype=np.float32),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )
    ent_feat = raw_ent_feat.copy()
    ent_feat[:, 0] = np.clip(ent_feat[:, 0], 0.0, 4.0)  # distance / 1024 (max 4096 -> 4.0)
    ent_feat[:, 1:3] = np.clip(ent_feat[:, 1:3], -1.0, 1.0)  # sin, cos
    ent_feat[:, 3:5] = np.clip(ent_feat[:, 3:5] / 20.0, -5.0, 5.0)  # rel velocities
    ent_feat *= ent_mask[:, None]

    raw_vitals = np.nan_to_num(
        np.asarray(obs["vitals"], dtype=np.float32),
        nan=0.0,
        posinf=200.0,
        neginf=-200.0,
    )
    vitals = np.empty(VITALS_DIM, dtype=np.float32)
    vitals[0] = np.clip(raw_vitals[0] / 100.0, 0.0, 2.0)  # health
    vitals[1] = np.clip(raw_vitals[1] / 100.0, 0.0, 2.0)  # armor
    vitals[2] = np.clip(raw_vitals[2] / 7.0, 0.0, 1.5)  # selected_weapon
    vitals[3] = np.clip(raw_vitals[3] / 100.0, 0.0, 6.0)  # selected_weapon_ammo
    vitals[4:8] = np.clip(raw_vitals[4:8] / 100.0, 0.0, 6.0)  # ammo reserves
    vitals[8:14] = np.clip(raw_vitals[8:14], 0.0, 1.0)  # key flags
    vitals[14:17] = np.clip(raw_vitals[14:17] / 20.0, -5.0, 5.0)  # ego velocities

    out: dict[str, np.ndarray] = {
        "ray_distance": np.ascontiguousarray(ray_dist, dtype=np.float32),
        "ray_hit_type": np.ascontiguousarray(ray_hit, dtype=np.int64),
        "entity_features": np.ascontiguousarray(ent_feat, dtype=np.float32),
        "entity_type": np.ascontiguousarray(ent_type, dtype=np.int64),
        "entity_mask": np.ascontiguousarray(ent_mask, dtype=np.float32),
        "vitals": np.ascontiguousarray(vitals, dtype=np.float32),
    }
    if include_pixels:
        rgb = np.asarray(obs["rgb"], dtype=np.float32) / 255.0
        out["rgb"] = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.float32)
        depth = np.asarray(obs["depth"], dtype=np.float32) / 255.0
        out["depth"] = np.ascontiguousarray(depth[None, ...], dtype=np.float32)
    return out
