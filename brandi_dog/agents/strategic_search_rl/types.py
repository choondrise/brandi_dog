from __future__ import annotations

from dataclasses import dataclass, field

from brandi_dog.agents.ppo_ranking.types import DecisionRecord, GameTrajectory


@dataclass
class StrategicDecisionRecord(DecisionRecord):
    shaping_components: dict[str, float] = field(default_factory=dict)


@dataclass
class StrategicGameTrajectory(GameTrajectory):
    reward_components: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StrategicPPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    teacher_loss: float
    teacher_kl: float
    teacher_top1_agreement: float
    entropy: float
    approx_kl: float
    anchor_kl: float
    clip_fraction: float
    actor_grad_norm: float
    critic_grad_norm: float
    explained_variance: float
    epochs_completed: int
    minibatches: int
    early_stopped: bool
