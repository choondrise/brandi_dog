from __future__ import annotations

from dataclasses import dataclass

from brandi_dog.engine.board import MAIN_TRACK_LENGTH, entry_index
from brandi_dog.engine.state import (
    TEAM_PLAYERS,
    GameState,
    PlayerId,
    PositionKind,
    Team,
    get_pawn_position,
    pawn_safe_entry_ready,
    player_pawns,
)


@dataclass(frozen=True)
class DecisionReward:
    total: float
    terminal: float
    shaping: float


class WinRateReward:
    """Terminal team outcome plus bounded potential-based shaping."""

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

    def score_decision_transition(
        self,
        before: GameState,
        after: GameState,
        team: Team,
        terminal: bool,
        capped: bool = False,
    ) -> DecisionReward:
        before_potential = self.potential(before, team)
        after_potential = 0.0 if terminal else self.potential(after, team)
        shaping = self.shaping_scale * (self.gamma * after_potential - before_potential)
        terminal_reward = 0.0
        if terminal:
            if capped or after.winner is None:
                terminal_reward = self.capped_reward
            elif after.winner == team:
                terminal_reward = self.win_reward
            else:
                terminal_reward = self.loss_reward
        return DecisionReward(
            total=terminal_reward + shaping,
            terminal=terminal_reward,
            shaping=shaping,
        )

    def potential(self, state: GameState, team: Team) -> float:
        enemy = Team.B if team == Team.A else Team.A
        own = self._team_components(state, team)
        other = self._team_components(state, enemy)
        safe_diff = own[0] - other[0]
        safe_depth_diff = own[1] - other[1]
        track_diff = own[2] - other[2]
        ready_diff = own[3] - other[3]
        progress_diff = own[4] - other[4]
        return (
            0.60 * safe_diff
            + 0.15 * safe_depth_diff
            + 0.10 * track_diff
            + 0.10 * ready_diff
            + 0.05 * progress_diff
        )

    def _team_components(self, state: GameState, team: Team) -> tuple[float, float, float, float, float]:
        safe_count = 0.0
        safe_depth = 0.0
        track_count = 0.0
        ready_count = 0.0
        track_progress = 0.0
        for player in TEAM_PLAYERS[team]:
            for pawn in player_pawns(player):
                position = get_pawn_position(state, pawn)
                if position.kind == PositionKind.SAFE:
                    safe_count += 1.0
                    safe_depth += float((position.index or 0) + 1) / 4.0
                elif position.kind == PositionKind.TRACK:
                    track_count += 1.0
                    if position.index is not None:
                        progress = 1 + ((position.index - entry_index(player)) % MAIN_TRACK_LENGTH)
                        if pawn_safe_entry_ready(state, pawn):
                            progress += MAIN_TRACK_LENGTH
                        track_progress += float(progress) / float(2 * MAIN_TRACK_LENGTH)
                    if pawn_safe_entry_ready(state, pawn):
                        ready_count += 1.0
        divisor = 8.0
        return (
            safe_count / divisor,
            safe_depth / divisor,
            track_count / divisor,
            ready_count / divisor,
            track_progress / divisor,
        )
