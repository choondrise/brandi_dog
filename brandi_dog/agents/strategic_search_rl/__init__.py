"""Strategic belief-search distillation and PPO training.

This package is intentionally isolated from the engine and historical agents.
"""

from .agent import StrategicSearchRLAgent
from .config import (
    DistillationConfig,
    SearchConfig,
    StrategicPPOConfig,
    TeacherDatasetConfig,
)
from .dataset import TeacherDatasetBuilder
from .distill import StrategicDistiller
from .evaluation import StrategicEvaluator
from .search import StrategicBeliefSearch
from .trainer import StrategicPPOTrainer

__all__ = [
    "DistillationConfig",
    "SearchConfig",
    "StrategicBeliefSearch",
    "StrategicDistiller",
    "StrategicEvaluator",
    "StrategicPPOConfig",
    "StrategicPPOTrainer",
    "StrategicSearchRLAgent",
    "TeacherDatasetBuilder",
    "TeacherDatasetConfig",
]
