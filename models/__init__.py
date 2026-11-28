"""Developer 1 custom neural architecture package for DOOM-MIND."""

from .actor_critic import ActorCriticConfig, DoomMindActorCritic, build_inference_model
from .sac_networks import (
    DiscreteSACActor,
    DiscreteSACQNetwork,
    SACModelConfig,
    build_inference_model as build_sac_inference_model,
)
from .entity_encoder import EntityAttentionEncoder
from .fusion import MultimodalFusion
from .observation_preprocessor import ObservationPreprocessor
from .ray_encoder import CircularRayEncoder
from .spatial_memory import SpatialMemoryCore, SpatialMemoryState
from .visual_encoder import VisualEncoder
from .vitals_encoder import VitalsEncoder

__all__ = [
    "ActorCriticConfig",
    "CircularRayEncoder",
    "DoomMindActorCritic",
    "EntityAttentionEncoder",
    "MultimodalFusion",
    "ObservationPreprocessor",
    "SpatialMemoryCore",
    "SpatialMemoryState",
    "VisualEncoder",
    "VitalsEncoder",
    "build_inference_model",
]
