"""Observation preprocessing adapter for Developer 1 neural encoders.

Strictly implements the official `doom_env` schema (`docs/CONTRACT.md` &
`env/doom_env/spaces.py`) and matches `environments.observation_utils` /
`submission.model.preprocess_obs_for_inference` scaling.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
from doom_env import spaces as S

NUM_RAYS = S.NUM_RAYS  # 64
NUM_RAY_HIT_TYPES = len(S.RAY_HIT_TYPES)  # 6
MAX_ENTITIES = S.MAX_ENTITIES  # 32
ENTITY_FEATURE_DIM = len(S.ENTITY_FEATURES)  # 5
NUM_ENTITY_TYPES = len(S.ENTITY_TYPES)  # 12
VITALS_DIM = len(S.VITALS_FIELDS)  # 17


class ObservationPreprocessor:
    """Validates and converts single or batched `doom_env` observations to PyTorch tensors."""

    def __init__(self, *, include_rgb: bool = False, include_depth: bool = False, strict: bool = False):
        self.include_rgb = bool(include_rgb)
        self.include_depth = bool(include_depth)
        self.strict = bool(strict)

    def _validate_keys(self, obs: dict[str, Any]) -> None:
        if not isinstance(obs, dict):
            raise TypeError(f"Expected observation dict, got {type(obs).__name__}")
        for req in ("vitals", "rays", "visible_entities"):
            if req not in obs:
                raise KeyError(f"Observation missing required key {req!r}")
        if "distance" not in obs["rays"] or "hit_type" not in obs["rays"]:
            raise KeyError("Observation 'rays' must contain 'distance' and 'hit_type'")
        for ek in ("features", "entity_type", "mask"):
            if ek not in obs["visible_entities"]:
                raise KeyError(f"Observation 'visible_entities' must contain {ek!r}")
        if self.include_rgb and "rgb" not in obs:
            raise KeyError("include_rgb=True requires 'rgb' in observation")
        if self.include_depth and "depth" not in obs:
            raise KeyError("include_depth=True requires 'depth' in observation")

    @staticmethod
    def _sanitize_array(arr: np.ndarray, name: str, nan: float, posinf: float, neginf: float, strict: bool) -> np.ndarray:
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            if strict:
                raise ValueError(f"Observation field {name!r} contains NaN or Inf")
            warnings.warn(f"Observation field {name!r} contained non-finite values; sanitized.", RuntimeWarning, stacklevel=3)
            return np.nan_to_num(arr, nan=nan, posinf=posinf, neginf=neginf)
        return arr

    def encode_numpy(self, obs: dict[str, Any], *, batched: bool = False) -> dict[str, np.ndarray]:
        """Convert single or batched raw `doom_env` dict into normalized batched NumPy arrays."""
        self._validate_keys(obs)

        r_dist = np.asarray(obs["rays"]["distance"], dtype=np.float32)
        r_hit = np.asarray(obs["rays"]["hit_type"], dtype=np.int64)
        e_feat = np.asarray(obs["visible_entities"]["features"], dtype=np.float32)
        e_type = np.asarray(obs["visible_entities"]["entity_type"], dtype=np.int64)
        e_mask = np.asarray(obs["visible_entities"]["mask"], dtype=np.float32)
        vitals_raw = np.asarray(obs["vitals"], dtype=np.float32)

        if not batched:
            r_dist = r_dist[None, ...]
            r_hit = r_hit[None, ...]
            e_feat = e_feat[None, ...]
            e_type = e_type[None, ...]
            e_mask = e_mask[None, ...]
            vitals_raw = vitals_raw[None, ...]

        if r_dist.ndim != 2 or r_dist.shape[1] != NUM_RAYS:
            raise ValueError(f"Expected rays.distance shape (B, {NUM_RAYS}), got {r_dist.shape}")
        if e_feat.ndim != 3 or e_feat.shape[1:] != (MAX_ENTITIES, ENTITY_FEATURE_DIM):
            raise ValueError(
                f"Expected visible_entities.features shape (B, {MAX_ENTITIES}, {ENTITY_FEATURE_DIM}), got {e_feat.shape}"
            )
        if vitals_raw.ndim != 2 or vitals_raw.shape[1] != VITALS_DIM:
            raise ValueError(f"Expected vitals shape (B, {VITALS_DIM}), got {vitals_raw.shape}")

        r_dist = np.clip(self._sanitize_array(r_dist, "rays.distance", 1.0, 1.0, 0.0, self.strict), 0.0, 1.0)
        r_hit = np.clip(r_hit, 0, NUM_RAY_HIT_TYPES - 1)

        e_mask_bin = (e_mask > 0.5).astype(np.float32)
        e_type = np.where(e_mask_bin > 0.5, np.clip(e_type, 0, NUM_ENTITY_TYPES - 1), 0)

        e_feat_clean = self._sanitize_array(e_feat, "visible_entities.features", 0.0, 10.0, -10.0, self.strict).copy()
        e_feat_clean[..., 0] = np.clip(e_feat_clean[..., 0], 0.0, 4.0)
        e_feat_clean[..., 1:3] = np.clip(e_feat_clean[..., 1:3], -1.0, 1.0)
        e_feat_clean[..., 3:5] = np.clip(e_feat_clean[..., 3:5] / 20.0, -5.0, 5.0)
        e_feat_clean *= e_mask_bin[..., None]

        v_clean = self._sanitize_array(vitals_raw, "vitals", 0.0, 200.0, -200.0, self.strict)
        vitals = np.empty_like(v_clean, dtype=np.float32)
        vitals[:, 0] = np.clip(v_clean[:, 0] / 100.0, 0.0, 2.0)
        vitals[:, 1] = np.clip(v_clean[:, 1] / 100.0, 0.0, 2.0)
        vitals[:, 2] = np.clip(v_clean[:, 2] / 7.0, 0.0, 1.5)
        vitals[:, 3] = np.clip(v_clean[:, 3] / 100.0, 0.0, 6.0)
        vitals[:, 4:8] = np.clip(v_clean[:, 4:8] / 100.0, 0.0, 6.0)
        vitals[:, 8:14] = np.clip(v_clean[:, 8:14], 0.0, 1.0)
        vitals[:, 14:17] = np.clip(v_clean[:, 14:17] / 20.0, -5.0, 5.0)

        out: dict[str, np.ndarray] = {
            "ray_distance": np.ascontiguousarray(r_dist, dtype=np.float32),
            "ray_hit_type": np.ascontiguousarray(r_hit, dtype=np.int64),
            "entity_features": np.ascontiguousarray(e_feat_clean, dtype=np.float32),
            "entity_type": np.ascontiguousarray(e_type, dtype=np.int64),
            "entity_mask": np.ascontiguousarray(e_mask_bin, dtype=np.float32),
            "vitals": np.ascontiguousarray(vitals, dtype=np.float32),
        }

        if self.include_rgb:
            rgb = np.asarray(obs["rgb"], dtype=np.uint8)
            if not batched:
                rgb = rgb[None, ...]
            # Channel-last (B, H, W, 3) -> channel-first (B, 3, H, W) float32 in [0, 1]
            out["rgb"] = np.ascontiguousarray(np.transpose(rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0)

        if self.include_depth:
            depth = np.asarray(obs["depth"], dtype=np.uint8)
            if not batched:
                depth = depth[None, ...]
            out["depth"] = np.ascontiguousarray(depth[:, None, ...].astype(np.float32) / 255.0)

        return out

    def to_tensors(
        self,
        obs: dict[str, Any],
        device: torch.device | str,
        *,
        batched: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Convert raw `doom_env` dict (or already-preprocessed dict) into PyTorch tensors."""
        # Fast path when caller already passes preprocessed numpy/tensor keys (e.g. submission/agent.py)
        if "ray_distance" in obs and "entity_features" in obs and "vitals" in obs:
            out: dict[str, torch.Tensor] = {}
            for k, v in obs.items():
                t = torch.as_tensor(v, device=device)
                if k in ("ray_hit_type", "entity_type"):
                    t = t.long()
                else:
                    t = t.float()
                if t.ndim == 1 and k in ("ray_distance", "ray_hit_type", "entity_type", "entity_mask", "vitals"):
                    t = t.unsqueeze(0)
                elif t.ndim == 2 and k == "entity_features":
                    t = t.unsqueeze(0)
                elif t.ndim == 3 and k in ("rgb", "depth"):
                    t = t.unsqueeze(0)
                out[k] = t
            return out

        np_batch = self.encode_numpy(obs, batched=batched)
        return {k: torch.as_tensor(v, device=device) for k, v in np_batch.items()}
