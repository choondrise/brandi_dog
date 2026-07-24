from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from brandi_dog.agents import action_evaluation
from brandi_dog.engine.actions import (
    Action,
    DiscardHandAction,
    MoveDirection,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
    SkipTurnAction,
)
from brandi_dog.engine.board import MAIN_TRACK_LENGTH, entry_index, simulate_step_move
from brandi_dog.engine.cards import Rank
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    TEAM_PLAYERS,
    GameState,
    PawnRef,
    PlayerId,
    PositionKind,
    RoundStage,
    Team,
    get_pawn_position,
    hand_of,
    pawn_safe_entry_ready,
    player_pawns,
    team_of,
)

from .transitions import apply_known_legal_action


@dataclass(frozen=True)
class BoardComponents:
    outcome: int
    safe_pawn_difference: int
    active_pawn_difference: int
    safe_depth_difference: int
    safe_ready_difference: int
    track_quality_difference: float


@dataclass(frozen=True)
class BeliefComponents:
    mobility_pressure: float = 0.0
    seven_safety: float = 0.0


@dataclass(frozen=True)
class StrategicScore:
    board: BoardComponents
    belief: BeliefComponents = BeliefComponents()

    @property
    def lexicographic_key(self) -> tuple[float, ...]:
        return (
            float(self.board.outcome),
            float(self.board.safe_pawn_difference),
            float(self.board.active_pawn_difference),
            float(self.board.safe_depth_difference),
            float(self.board.safe_ready_difference),
            self.board.track_quality_difference,
            self.belief.mobility_pressure,
            self.belief.seven_safety,
        )

    @property
    def scalar(self) -> float:
        """Mixed-radix score preserving the declared strategic priority.

        Component ranges are bounded by the 16-pawn board. The weight of one
        integer step at each strict tier is larger than every possible change
        in all lower tiers combined.
        """

        board = self.board
        positional = (
            float(board.safe_pawn_difference)
            + (0.04 * float(board.active_pawn_difference))
            + (0.0004 * float(board.safe_depth_difference))
            + (0.000015 * float(board.safe_ready_difference))
            + (0.0000005 * board.track_quality_difference)
            + (0.000002 * self.belief.mobility_pressure)
            + (0.000001 * self.belief.seven_safety)
        )
        return (100.0 * float(board.outcome)) + positional

    @property
    def potential(self) -> float:
        # Exclude terminal outcome; potential shaping handles terminal states by
        # assigning their successor potential to zero.
        return (self.scalar - (100.0 * float(self.board.outcome))) / 8.35


class StrategicEvaluator:
    """Fixed team-level evaluator for the strategic-search experiment only."""

    def score(
        self,
        state: GameState,
        team: Team,
        belief: BeliefComponents | None = None,
    ) -> StrategicScore:
        opponent = _opponent(team)
        own = _team_board_values(state, team)
        enemy = _team_board_values(state, opponent)
        outcome = 0
        if state.winner == team:
            outcome = 1
        elif state.winner == opponent:
            outcome = -1
        return StrategicScore(
            board=BoardComponents(
                outcome=outcome,
                safe_pawn_difference=own[0] - enemy[0],
                active_pawn_difference=own[1] - enemy[1],
                safe_depth_difference=own[2] - enemy[2],
                safe_ready_difference=own[3] - enemy[3],
                track_quality_difference=own[4] - enemy[4],
            ),
            belief=belief or BeliefComponents(),
        )

    def potential(self, state: GameState, team: Team) -> float:
        return self.score(state, team).potential


class BeliefMetricEstimator:
    """Measure mobility and 7 danger on one determinized information state.

    Search averages these values over determinizations. The estimator uses only
    engine-generated legal actions, so protected fields, safe paths, teammate
    control, and pass captures follow the existing rules exactly.
    """

    def __init__(self, engine: GameEngine):
        self.engine = engine

    def estimate(self, state: GameState, team: Team) -> BeliefComponents:
        opponent = _opponent(team)
        own_mobility = self._team_mobility(state, team)
        enemy_mobility = self._team_mobility(state, opponent)
        if all(not hand for hand in state.hands):
            own_exposure = self.geometric_seven_exposure(state, victim_team=team)
            enemy_exposure = self.geometric_seven_exposure(state, victim_team=opponent)
        else:
            own_exposure = self._seven_exposure(state, victim_team=team)
            enemy_exposure = self._seven_exposure(state, victim_team=opponent)
        mobility_pressure = _clamp(
            (
                own_mobility.playable_ratio
                - enemy_mobility.playable_ratio
                + enemy_mobility.discard_probability
                - own_mobility.discard_probability
                + enemy_mobility.forced_entry_probability
                - own_mobility.forced_entry_probability
            )
            / 3.0,
            -1.0,
            1.0,
        )
        return BeliefComponents(
            mobility_pressure=mobility_pressure,
            seven_safety=_clamp(enemy_exposure - own_exposure, -1.0, 1.0),
        )

    def geometric_seven_exposure(self, state: GameState, victim_team: Team) -> float:
        """Fraction of team pawns lying on a legal seven-step attack path."""

        attacking_team = _opponent(victim_team)
        exposed: set[PawnRef] = set()
        for attacker_player in TEAM_PLAYERS[attacking_team]:
            for attacker in player_pawns(attacker_player):
                if get_pawn_position(state, attacker).kind != PositionKind.TRACK:
                    continue
                for prefer_safe_entry in (True, False):
                    path = simulate_step_move(
                        state,
                        attacker,
                        direction=MoveDirection.FORWARD,
                        steps=7,
                        prefer_safe_entry=prefer_safe_entry,
                    )
                    if path is None:
                        continue
                    threatened_indices = set(path.traversed_open_track_indices)
                    if path.end.kind == PositionKind.TRACK and path.end.index is not None:
                        threatened_indices.add(path.end.index)
                    for victim_player in TEAM_PLAYERS[victim_team]:
                        for victim in player_pawns(victim_player):
                            position = get_pawn_position(state, victim)
                            if position.kind == PositionKind.TRACK and position.index in threatened_indices:
                                exposed.add(victim)
        return len(exposed) / 8.0

    @lru_cache(maxsize=16_384)
    def _legal_for_player(self, state: GameState, player: PlayerId) -> tuple[Action, ...]:
        if state.winner is not None:
            return ()
        probe = replace(state, round_stage=RoundStage.PLAY_LOOP, play_current=player)
        return self.engine.legal_actions(probe)

    def _team_mobility(self, state: GameState, team: Team) -> "_Mobility":
        values = [self._player_mobility(state, player) for player in TEAM_PLAYERS[team]]
        return _Mobility(
            playable_ratio=sum(value.playable_ratio for value in values) / len(values),
            discard_probability=sum(value.discard_probability for value in values) / len(values),
            forced_entry_probability=sum(value.forced_entry_probability for value in values) / len(values),
        )

    def _player_mobility(self, state: GameState, player: PlayerId) -> "_Mobility":
        actions = self._legal_for_player(state, player)
        playable = tuple(
            action
            for action in actions
            if not isinstance(action, (DiscardHandAction, SkipTurnAction))
        )
        hand_size = len(hand_of(state, player))
        playable_cards = {getattr(action, "card_id", None) for action in playable}
        playable_cards.discard(None)
        return _Mobility(
            playable_ratio=len(playable_cards) / max(1, hand_size),
            discard_probability=1.0 if hand_size and not playable else 0.0,
            forced_entry_probability=(
                1.0 if playable and all(moves_entry_pawn(state, action) for action in playable) else 0.0
            ),
        )

    def _seven_exposure(self, state: GameState, victim_team: Team) -> float:
        attacking_team = _opponent(victim_team)
        maximum_captures = 0
        for player in TEAM_PLAYERS[attacking_team]:
            probe = replace(state, round_stage=RoundStage.PLAY_LOOP, play_current=player)
            for action in self._legal_for_player(state, player):
                if not isinstance(action, PlaySevenSplitAction) or action.represented_rank != Rank.SEVEN:
                    continue
                next_state = apply_known_legal_action(probe, action, self.engine.cards_by_id)
                if next_state is None:
                    continue
                maximum_captures = max(
                    maximum_captures,
                    _team_pawns_sent_to_base(probe, next_state, victim_team),
                )
        return maximum_captures / 8.0


@dataclass(frozen=True)
class _Mobility:
    playable_ratio: float
    discard_probability: float
    forced_entry_probability: float


def allied_pawns_sent_to_base(before: GameState, after: GameState, team: Team) -> int:
    return _team_pawns_sent_to_base(before, after, team)


def _team_board_values(state: GameState, team: Team) -> tuple[int, int, int, int, float]:
    safe_count = 0
    active_count = 0
    safe_depth = 0
    safe_ready_count = 0
    track_quality = 0.0
    for player in TEAM_PLAYERS[team]:
        for pawn in player_pawns(player):
            position = get_pawn_position(state, pawn)
            if position.kind == PositionKind.SAFE and position.index is not None:
                safe_count += 1
                safe_depth += position.index + 1
            elif position.kind == PositionKind.TRACK and position.index is not None:
                active_count += 1
                ready = pawn_safe_entry_ready(state, pawn)
                safe_ready_count += int(ready)
                track_quality += _track_quality(state, pawn, ready)
    return safe_count, active_count, safe_depth, safe_ready_count, track_quality


def _track_quality(state: GameState, pawn: PawnRef, ready: bool) -> float:
    position = get_pawn_position(state, pawn)
    if position.kind != PositionKind.TRACK or position.index is None:
        return 0.0
    entry = entry_index(pawn.owner)
    if ready:
        distance_to_entry = (entry - position.index) % MAIN_TRACK_LENGTH
        return 0.5 + (0.5 * (MAIN_TRACK_LENGTH - distance_to_entry) / MAIN_TRACK_LENGTH)

    progress = 1 + ((position.index - entry) % MAIN_TRACK_LENGTH)
    distance_to_entry = (entry - position.index) % MAIN_TRACK_LENGTH
    if 0 < distance_to_entry <= 7:
        return 0.05 * (distance_to_entry / 7.0)
    return 0.5 * (progress / MAIN_TRACK_LENGTH)


def moves_entry_pawn(state: GameState, action: Action) -> bool:
    pawns: tuple[PawnRef, ...]
    if isinstance(action, (PlayEnterAction, PlayStepCardAction)):
        pawns = (action.pawn,)
    elif isinstance(action, PlaySevenSplitAction):
        pawns = tuple(move.pawn for move in action.moves)
    elif isinstance(action, PlayJackSwapAction):
        pawns = (action.source,)
    else:
        return False
    return any(
        (position := get_pawn_position(state, pawn)).kind == PositionKind.TRACK
        and position.index == entry_index(pawn.owner)
        for pawn in pawns
    )


def _team_pawns_sent_to_base(before: GameState, after: GameState, team: Team) -> int:
    count = 0
    for player in TEAM_PLAYERS[team]:
        for pawn in player_pawns(player):
            before_position = get_pawn_position(before, pawn)
            after_position = get_pawn_position(after, pawn)
            if before_position.kind != PositionKind.BASE and after_position.kind == PositionKind.BASE:
                count += 1
    return count


def _opponent(team: Team) -> Team:
    return Team.B if team == Team.A else Team.A


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
