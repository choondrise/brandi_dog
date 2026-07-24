"""PPO fine-tuning for the existing partial-information ranking policy.

The package is intentionally isolated from the engine and the existing agents.
Its actor is checkpoint-compatible with :class:`DeepLearningAgent`; the value
network and centralized training features are used only while training.
"""

from .config import OpponentMix, PPOTrainingConfig
from .trainer import PPORankingTrainer

__all__ = ["OpponentMix", "PPOTrainingConfig", "PPORankingTrainer"]
