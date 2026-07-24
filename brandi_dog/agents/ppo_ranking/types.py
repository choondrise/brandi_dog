from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DecisionRecord:
    candidate_features: list[list[float]]
    selected_index: int
    old_log_prob: float
    critic_features: list[float]
    reward: float = 0.0
    terminal_reward: float = 0.0
    shaping_reward: float = 0.0


@dataclass
class GameTrajectory:
    game_number: int
    seed: int
    rl_team: str
    opponent_kind: str
    phase: str
    winner: str | None
    game_length: int
    capped: bool
    decisions: list[DecisionRecord] = field(default_factory=list)
    rl_captures: int = 0
    opponent_captures: int = 0
    rl_discards: int = 0
    opponent_discards: int = 0
    average_rl_safe_pawns: float = 0.0
    average_opponent_safe_pawns: float = 0.0
    final_rl_safe_pawns: int = 0
    final_opponent_safe_pawns: int = 0

    @property
    def won(self) -> bool:
        return self.winner == self.rl_team

    @property
    def total_reward(self) -> float:
        return sum(decision.reward for decision in self.decisions)


@dataclass(frozen=True)
class OpponentSpec:
    kind: str
    style: str = "balanced"
    weights_path: str | None = None


@dataclass(frozen=True)
class GameSpec:
    game_number: int
    seed: int
    rl_team: str
    phase: str
    opponent: OpponentSpec
    greedy: bool = False
    collect_decisions: bool = True


@dataclass
class TrainingSample:
    candidate_features: list[list[float]]
    selected_index: int
    old_log_prob: float
    critic_features: list[float]
    old_value: float
    advantage: float
    return_value: float


@dataclass(frozen=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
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
