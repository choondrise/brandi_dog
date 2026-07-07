from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from brandi_dog.agents import action_evaluation
from brandi_dog.engine.actions import (
    Action,
    MoveDirection,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
)
from brandi_dog.engine.board import MAIN_TRACK_LENGTH, entry_index, simulate_step_move
from brandi_dog.engine.cards import Rank
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    TEAM_PLAYERS,
    GameState,
    PawnRef,
    PositionKind,
    Team,
    get_pawn_position,
    pawn_safe_entry_ready,
    player_pawns,
    team_of,
)


SAFE_PAWN_WEIGHT = 120_000.0
SAFE_DEPTH_WEIGHT = 7_500.0
TRACK_PAWN_WEIGHT = 8_000.0
SAFE_READY_WEIGHT = 11_000.0
SAFE_READY_CLOSENESS_WEIGHT = 1_350.0
BAD_PRE_ENTRY_WEIGHT = 9_000.0
ENTRY_BLOCK_WEIGHT = 5_250.0
FORCED_ENTRY_WEIGHT = 2_250.0
TRACK_PROGRESS_WEIGHT = 18.0
BASE_PAWN_PENALTY = 12_000.0
SAFE_PROGRESS_BONUS = 35_000.0
CAPTURE_BONUS = 9_000.0
SEVEN_CAPTURE_BONUS = 7_500.0
SEVEN_WASTE_PENALTY = 2_500.0
SEVEN_ENTRY_DRIFT_PENALTY = 8_000.0
JACK_POSITION_BONUS = 4_000.0
ACE_ENTRY_BONUS = 75_000.0
ACE_SAFE_STEP_WHEN_ENTRY_EXISTS_PENALTY = 95_000.0
TEAM_SELF_CAPTURE_PENALTY = 500_000.0


@dataclass(frozen=True)
class StrategicActionContext:
    ace_entry_card_ids: frozenset[int]


def rank_actions(engine: GameEngine, state: GameState, actions: Iterable[Action], team: Team) -> list[Action]:
    action_list = list(actions)
    context = _build_action_context(action_list, team)
    return sorted(
        action_list,
        key=lambda action: score_action_immediate(engine, state, action, team, context=context),
        reverse=True,
    )


def score_action_immediate(
    engine: GameEngine,
    state: GameState,
    action: Action,
    team: Team,
    context: Optional[StrategicActionContext] = None,
) -> tuple[float, int, int]:
    next_state = apply_action_for_simulation(engine, state, action)
    if next_state is None:
        return (-1_000_000.0, -action_evaluation.action_card_id(action), 0)

    before_score = score_state_for_team(state, team)
    after_score = score_state_for_team(next_state, team)
    safe_gain = _team_safe_progress_gain(state, next_state, team)
    captures = _capture_count_for_team(state, next_state, team)
    self_captures = _team_self_capture_count(state, next_state, team)
    score = after_score - before_score
    score += safe_gain * SAFE_PROGRESS_BONUS
    score += captures * CAPTURE_BONUS
    score -= self_captures * TEAM_SELF_CAPTURE_PENALTY
    score += _ace_entry_preference_bonus(state, action, team, context)
    score += _seven_action_bonus(state, next_state, action, team, captures)
    score += _jack_action_bonus(state, next_state, action, team)

    rank = action_evaluation.action_rank(action, engine.cards_by_id)
    return (score, -action_evaluation.action_card_id(action), -action_evaluation.CARD_ORDER.get(rank, 0))


def score_state_for_team(state: GameState, team: Team) -> float:
    if state.winner == team:
        return 5_000_000.0
    if state.winner is not None and state.winner != team:
        return -5_000_000.0

    opponent = _opponent_team(team)
    return _raw_team_score(state, team) - _raw_team_score(state, opponent)


def apply_action_for_simulation(engine: GameEngine, state: GameState, action: Action) -> Optional[GameState]:
    return action_evaluation.apply_action_for_simulation(engine, state, action)


def is_end_of_current_round(state: GameState) -> bool:
    return action_evaluation.is_end_of_current_round(state)


def _build_action_context(actions: list[Action], team: Team) -> StrategicActionContext:
    ace_entry_card_ids = {
        action.card_id
        for action in actions
        if isinstance(action, PlayEnterAction)
        and action.represented_rank == Rank.ACE
        and team_of(action.pawn.owner) == team
    }
    return StrategicActionContext(ace_entry_card_ids=frozenset(ace_entry_card_ids))


def _ace_entry_preference_bonus(
    state: GameState,
    action: Action,
    team: Team,
    context: Optional[StrategicActionContext],
) -> float:
    if context is None or not context.ace_entry_card_ids:
        return 0.0
    if isinstance(action, PlayEnterAction) and action.represented_rank == Rank.ACE and team_of(action.pawn.owner) == team:
        return ACE_ENTRY_BONUS
    if not isinstance(action, PlayStepCardAction):
        return 0.0
    if action.represented_rank != Rank.ACE or action.card_id not in context.ace_entry_card_ids:
        return 0.0
    if action.steps != 1 or team_of(action.pawn.owner) != team:
        return 0.0
    start = get_pawn_position(state, action.pawn)
    if start.kind == PositionKind.SAFE:
        return -ACE_SAFE_STEP_WHEN_ENTRY_EXISTS_PENALTY
    return 0.0


def _raw_team_score(state: GameState, team: Team) -> float:
    score = 0.0
    safe_count = 0
    track_count = 0
    safe_ready_count = 0
    entry_block_count = 0

    for player in TEAM_PLAYERS[team]:
        for pawn in player_pawns(player):
            position = get_pawn_position(state, pawn)
            if position.kind == PositionKind.SAFE and position.index is not None:
                safe_count += 1
                score += SAFE_DEPTH_WEIGHT * (position.index + 1)
                continue
            if position.kind == PositionKind.TRACK and position.index is not None:
                track_count += 1
                score += _track_position_score(state, pawn)
                if pawn_safe_entry_ready(state, pawn):
                    safe_ready_count += 1
                if position.index == entry_index(pawn.owner):
                    entry_block_count += 1
                continue
            if position.kind == PositionKind.BASE:
                score -= BASE_PAWN_PENALTY

    score += safe_count * SAFE_PAWN_WEIGHT
    score += track_count * TRACK_PAWN_WEIGHT
    score += safe_ready_count * SAFE_READY_WEIGHT
    score += entry_block_count * ENTRY_BLOCK_WEIGHT
    if entry_block_count and track_count <= entry_block_count + 1:
        score += entry_block_count * FORCED_ENTRY_WEIGHT
    return score


def _track_position_score(state: GameState, pawn: PawnRef) -> float:
    position = get_pawn_position(state, pawn)
    if position.kind != PositionKind.TRACK or position.index is None:
        return 0.0

    progress = _pawn_lap_progress(state, pawn)
    score = progress * TRACK_PROGRESS_WEIGHT
    distance_to_entry = _forward_distance(position.index, entry_index(pawn.owner))

    if pawn_safe_entry_ready(state, pawn):
        closeness = max(0, 14 - min(distance_to_entry, 14))
        score += closeness * SAFE_READY_CLOSENESS_WEIGHT
        return score

    if 0 < distance_to_entry <= 7:
        score -= (8 - distance_to_entry) * BAD_PRE_ENTRY_WEIGHT
    return score


def _pawn_lap_progress(state: GameState, pawn: PawnRef) -> int:
    position = get_pawn_position(state, pawn)
    if position.kind != PositionKind.TRACK or position.index is None:
        return 0
    progress = 1 + ((position.index - entry_index(pawn.owner)) % MAIN_TRACK_LENGTH)
    if pawn_safe_entry_ready(state, pawn):
        progress += MAIN_TRACK_LENGTH
    return progress


def _forward_distance(from_index: int, to_index: int) -> int:
    return (to_index - from_index) % MAIN_TRACK_LENGTH


def _team_safe_progress_gain(before: GameState, after: GameState, team: Team) -> int:
    gain = 0
    for pawn in _team_pawns(team):
        before_pos = get_pawn_position(before, pawn)
        after_pos = get_pawn_position(after, pawn)
        if after_pos.kind != PositionKind.SAFE or after_pos.index is None:
            continue
        if before_pos.kind != PositionKind.SAFE:
            gain += after_pos.index + 1
        elif before_pos.index is not None and after_pos.index > before_pos.index:
            gain += after_pos.index - before_pos.index
    return gain


def _capture_count_for_team(before: GameState, after: GameState, team: Team) -> int:
    captures = 0
    for player in TEAM_PLAYERS[_opponent_team(team)]:
        for pawn in player_pawns(player):
            before_pos = get_pawn_position(before, pawn)
            after_pos = get_pawn_position(after, pawn)
            if before_pos.kind != PositionKind.BASE and after_pos.kind == PositionKind.BASE:
                captures += 1
    return captures


def _team_self_capture_count(before: GameState, after: GameState, team: Team) -> int:
    captures = 0
    for pawn in _team_pawns(team):
        before_pos = get_pawn_position(before, pawn)
        after_pos = get_pawn_position(after, pawn)
        if before_pos.kind != PositionKind.BASE and after_pos.kind == PositionKind.BASE:
            captures += 1
    return captures


def _seven_action_bonus(before: GameState, after: GameState, action: Action, team: Team, captures: int) -> float:
    if not isinstance(action, PlaySevenSplitAction):
        return 0.0

    safe_gain = _team_safe_progress_gain(before, after, team)
    score = 0.0
    if captures:
        score += captures * SEVEN_CAPTURE_BONUS
    if not captures and safe_gain == 0:
        score -= SEVEN_WASTE_PENALTY

    for move in action.moves:
        if team_of(move.pawn.owner) != team:
            continue
        start = get_pawn_position(before, move.pawn)
        if start.kind != PositionKind.TRACK or start.index != entry_index(move.pawn.owner):
            continue
        if _move_enters_safe(before, move.pawn, move.steps, move.prefer_safe_entry):
            continue
        score -= SEVEN_ENTRY_DRIFT_PENALTY
    return score


def _jack_action_bonus(before: GameState, after: GameState, action: Action, team: Team) -> float:
    if not isinstance(action, PlayJackSwapAction):
        return 0.0
    before_team = _team_pawn_position_quality(before, action.source, team) + _team_pawn_position_quality(before, action.target, team)
    after_team = _team_pawn_position_quality(after, action.source, team) + _team_pawn_position_quality(after, action.target, team)
    return (after_team - before_team) * JACK_POSITION_BONUS


def _team_pawn_position_quality(state: GameState, pawn: PawnRef, team: Team) -> float:
    multiplier = 1.0 if team_of(pawn.owner) == team else -1.0
    position = get_pawn_position(state, pawn)
    if position.kind == PositionKind.SAFE:
        return multiplier * 3.0
    if position.kind != PositionKind.TRACK or position.index is None:
        return 0.0
    distance = _forward_distance(position.index, entry_index(pawn.owner))
    ready = pawn_safe_entry_ready(state, pawn)
    if ready and distance <= 10:
        return multiplier * (2.0 + ((10 - distance) / 10.0))
    if not ready and 0 < distance <= 6:
        return multiplier * -1.5
    return multiplier * 0.25


def _move_enters_safe(state: GameState, pawn: PawnRef, steps: int, prefer_safe_entry: bool) -> bool:
    path = simulate_step_move(state, pawn, MoveDirection.FORWARD, steps, prefer_safe_entry=prefer_safe_entry)
    return path is not None and path.entered_safe_from_track


def _team_pawns(team: Team) -> tuple[PawnRef, ...]:
    return tuple(pawn for player in TEAM_PLAYERS[team] for pawn in player_pawns(player))


def _opponent_team(team: Team) -> Team:
    return Team.B if team == Team.A else Team.A
