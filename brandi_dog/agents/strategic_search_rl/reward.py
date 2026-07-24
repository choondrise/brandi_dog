from __future__ import annotations

from dataclasses import dataclass

from brandi_dog.engine.state import GameState, Team

from .evaluation import StrategicEvaluator


@dataclass(frozen=True)
class StrategicDecisionReward:
    total: float
    terminal: float
    shaping: float
    component_deltas: dict[str, float]


class StrategicPotentialReward:
    """Terminal team result plus fixed lexicographic potential shaping."""

    def __init__(
        self,
        gamma: float,
        shaping_scale: float,
        win_reward: float,
        loss_reward: float,
        capped_reward: float,
    ) -> None:
        self.gamma = gamma
        self.shaping_scale = shaping_scale
        self.win_reward = win_reward
        self.loss_reward = loss_reward
        self.capped_reward = capped_reward
        self.evaluator = StrategicEvaluator()

    def score_transition(
        self,
        before: GameState,
        after: GameState,
        team: Team,
        terminal: bool,
        capped: bool = False,
    ) -> StrategicDecisionReward:
        before_score = self.evaluator.score(before, team)
        after_score = self.evaluator.score(after, team)
        before_potential = before_score.potential
        after_potential = 0.0 if terminal else after_score.potential
        shaping = self.shaping_scale * (self.gamma * after_potential - before_potential)
        terminal_reward = 0.0
        if terminal:
            if capped or after.winner is None:
                terminal_reward = self.capped_reward
            elif after.winner == team:
                terminal_reward = self.win_reward
            else:
                terminal_reward = self.loss_reward
        before_board = before_score.board
        after_board = after_score.board
        return StrategicDecisionReward(
            total=terminal_reward + shaping,
            terminal=terminal_reward,
            shaping=shaping,
            component_deltas={
                "safe_pawns": float(after_board.safe_pawn_difference - before_board.safe_pawn_difference),
                "active_pawns": float(after_board.active_pawn_difference - before_board.active_pawn_difference),
                "safe_depth": float(after_board.safe_depth_difference - before_board.safe_depth_difference),
                "safe_ready": float(after_board.safe_ready_difference - before_board.safe_ready_difference),
                "track_quality": after_board.track_quality_difference - before_board.track_quality_difference,
            },
        )
