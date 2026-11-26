"""Developer 2 environment integration package for DOOM-MIND.

Provides official `doom_env` factory utilities, observation validation and
preprocessing, vectorized environment runners, map registry/validation, and
procedural UDMF map generation.
"""

from .env_factory import EnvConfig, make_doom_env, resolve_wad_path
from .interfaces import (
    PolicyOutput,
    RecurrentPolicyProtocol,
    RewardBreakdown,
    RewardShaperProtocol,
)
from .observation_utils import (
    NUM_ENTITY_TYPES,
    NUM_RAY_HIT_TYPES,
    format_observation_report,
    inspect_observation,
    preprocess_observation,
    validate_observation,
)
from .vector_env import SubprocVectorDoomEnv, SyncVectorDoomEnv, make_vector_env

__all__ = [
    "EnvConfig",
    "NUM_ENTITY_TYPES",
    "NUM_RAY_HIT_TYPES",
    "PolicyOutput",
    "RecurrentPolicyProtocol",
    "RewardBreakdown",
    "RewardShaperProtocol",
    "SubprocVectorDoomEnv",
    "SyncVectorDoomEnv",
    "format_observation_report",
    "inspect_observation",
    "make_doom_env",
    "make_vector_env",
    "preprocess_observation",
    "resolve_wad_path",
    "validate_observation",
]
