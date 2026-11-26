"""Developer 2 training infrastructure package for DOOM-MIND.

Includes configurable training-only reward shaping (`rewards.py`),
metric-driven 6-stage curriculum scheduling (`curriculum.py`),
resumable checkpoint management (`checkpoints.py`), a temporary baseline
policy for pipeline verification (`baseline_policy.py`), and the modular
training runner (`train.py`) with clean integration hooks for Developer 1.
"""

from .checkpoints import CheckpointManager, CheckpointMetadata
from .curriculum import CurriculumConfig, CurriculumScheduler, StageSpec
from .rewards import DoomRewardShaper, RewardConfig

__all__ = [
    "CheckpointManager",
    "CheckpointMetadata",
    "CurriculumConfig",
    "CurriculumScheduler",
    "DoomRewardShaper",
    "RewardConfig",
    "StageSpec",
]
