"""SCSP toolkit; the scout_embedding import path remains backward compatible."""

from .config import ExperimentConfig, HTPConfig, ModelConfig, ScoutConfig

__all__ = ["ExperimentConfig", "HTPConfig", "ModelConfig", "ScoutConfig"]
__version__ = "0.2.0"
