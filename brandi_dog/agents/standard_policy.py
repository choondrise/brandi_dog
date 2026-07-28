from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from brandi_dog.engine import rules as engine_rules
from brandi_dog.engine.actions import (
    Action,
    MoveDirection,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
    SwapCardAction,
)
from brandi_dog.engine.board import MAIN_TRACK_LENGTH, entry_index, simulate_step_move
from brandi_dog.engine.cards import Card, Rank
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


ENTRY_RANKS = {Rank.ACE, Rank.KING, Rank.JOKER}

CARD_VALUE: dict[Rank, int] = {
    Rank.TWO: 2,
    Rank.THREE: 3,
    Rank.FOUR: 4,
    Rank.FIVE: 5,
    Rank.SIX: 6,
    Rank.SEVEN: 7,
    Rank.EIGHT: 8,
    Rank.NINE: 9,
    Rank.TEN: 10,
    Rank.JACK: 11,
    Rank.QUEEN: 12,
    Rank.KING: 13,
    Rank.ACE: 14,
    Rank.JOKER: 15,
}

NO_ENTRY_SWAP_STRENGTH: dict[Rank, int] = {
    Rank.SEVEN: 11,
    Rank.FOUR: 10,
    Rank.JACK: 9,
    Rank.QUEEN: 8,
    Rank.TEN: 7,
    Rank.NINE: 6,
    Rank.EIGHT: 5,
    Rank.SIX: 4,
    Rank.FIVE: 3,
    Rank.THREE: 2,
    Rank.TWO: 1,
}

ENTRY_SWAP_GIVE_PRIORITY: dict[Rank, int] = {
    Rank.JOKER: 1,
    Rank.KING: 2,
    Rank.ACE: 3,
}

FALLBACK_KEEP_STRENGTH: dict[Rank, int] = {
    Rank.JOKER: 100,
    Rank.ACE: 95,
    Rank.KING: 90,
    Rank.SEVEN: 80,
    Rank.FOUR: 70,
    Rank.JACK: 60,
    Rank.QUEEN: 50,
    Rank.TEN: 45,
    Rank.NINE: 40,
    Rank.EIGHT: 35,
    Rank.SIX: 30,
    Rank.FIVE: 25,
    Rank.THREE: 20,
    Rank.TWO: 10,
}


@dataclass(frozen=True)
class HeuristicWeights:
    safe_entry: float
    enter_base: float
    capture: float
    progress: float
    avoid_new_circle: float
    preserve_joker: float


STYLE_WEIGHTS: dict[str, HeuristicWeights] = {
    "balanced": HeuristicWeights(
        safe_entry=1000.0,
        enter_base=450.0,
        capture=650.0,
        progress=8.0,
        avoid_new_circle=150.0,
        preserve_joker=15.0,
    ),
    "aggressive": HeuristicWeights(
        safe_entry=900.0,
        enter_base=350.0,
        capture=1000.0,
        progress=10.0,
        avoid_new_circle=80.0,
        preserve_joker=5.0,
    ),
    "defensive": HeuristicWeights(
        safe_entry=1300.0,
        enter_base=600.0,
        capture=400.0,
        progress=5.0,
        avoid_new_circle=300.0,
        preserve_joker=30.0,
    ),
}


@dataclass(frozen=True)
class CandidateReduction:
    actions: tuple[Action, ...]
    simplified_seven: bool = False
    removed_seven_actions: int = 0


def select_standard_swap_action(
    options: tuple[Action, ...],
    state: GameState,
    actor: PlayerId,
    cards_by_id: dict[int, Card],
) -> Action:
    swaps = [action for action in options if isinstance(action, SwapCardAction)]
    if not swaps:
        return min(options, key=lambda action: deterministic_action_key(action, cards_by_id))

    hand = hand_of(state, actor)
    entry_card_ids = [card_id for card_id in hand if cards_by_id[card_id].rank in ENTRY_RANKS]

    if len(entry_card_ids) >= 2:
        entry_swaps = [action for action in swaps if cards_by_id[action.card_id].rank in ENTRY_RANKS]
        if entry_swaps:
            return max(
                entry_swaps,
                key=lambda action: (
                    ENTRY_SWAP_GIVE_PRIORITY.get(cards_by_id[action.card_id].rank, 0),
                    -action.card_id,
                ),
            )

    has_pawn_in_play = any(
        get_pawn_position(state, pawn).kind != PositionKind.BASE for pawn in player_pawns(actor)
    )
    if not entry_card_ids and not has_pawn_in_play:
        return max(
            swaps,
            key=lambda action: (
                NO_ENTRY_SWAP_STRENGTH.get(cards_by_id[action.card_id].rank, 0),
                -action.card_id,
            ),
        )

    return min(
        swaps,
        key=lambda action: (
            FALLBACK_KEEP_STRENGTH.get(cards_by_id[action.card_id].rank, 0),
            action.card_id,
        ),
    )


def reduce_standard_candidates(
    engine: GameEngine,
    state: GameState,
    options: tuple[Action, ...],
    simplify_seven_pawn_threshold: int,
) -> CandidateReduction:
    if state.round_stage != RoundStage.PLAY_LOOP:
        return CandidateReduction(actions=options)

    seven_actions = [action for action in options if isinstance(action, PlaySevenSplitAction)]
    if not seven_actions:
        return CandidateReduction(actions=options)

    team = team_of(state.play_current)
    movable_pawns = tuple(
        pawn
        for player in TEAM_PLAYERS[team]
        for pawn in player_pawns(player)
        if get_pawn_position(state, pawn).kind != PositionKind.BASE
    )
    if len(movable_pawns) <= simplify_seven_pawn_threshold:
        return CandidateReduction(actions=options)

    movable = set(movable_pawns)
    selected: dict[tuple[int, Rank, PlayerId, PawnRef, bool], PlaySevenSplitAction] = {}
    for action in seven_actions:
        if len(action.moves) != 1:
            continue
        move = action.moves[0]
        if move.pawn not in movable or move.steps != 7:
            continue
        key = (action.card_id, action.represented_rank, action.player, move.pawn, move.prefer_safe_entry)
        selected[key] = action

    if not selected:
        return CandidateReduction(actions=options)

    non_seven = [action for action in options if not isinstance(action, PlaySevenSplitAction)]
    simplified = sorted(
        selected.values(),
        key=lambda action: deterministic_action_key(action, engine.cards_by_id),
    )
    return CandidateReduction(
        actions=tuple(non_seven + simplified),
        simplified_seven=True,
        removed_seven_actions=max(0, len(seven_actions) - len(simplified)),
    )


def heuristic_state_value(
    state: GameState,
    team: Team,
    weights: HeuristicWeights = STYLE_WEIGHTS["balanced"],
) -> float:
    """Return the shared public-information utility U(H) for ``team``.

    The utility is antisymmetric between the two teams. It deliberately uses
    only public board information, so it can be used consistently by the
    heuristic policy, imperfect-information search, and learned policies.
    """

    if state.winner == team:
        return 1_000_000.0
    if state.winner is not None:
        return -1_000_000.0

    opponent = Team.B if team == Team.A else Team.A
    active_weight = 0.5 * (weights.enter_base + weights.capture)
    return (
        weights.safe_entry * (team_safe_depth(state, team) - team_safe_depth(state, opponent))
        + active_weight * (team_active_count(state, team) - team_active_count(state, opponent))
        + weights.progress * (team_progress(state, team) - team_progress(state, opponent))
    )


def heuristic_transition_score(
    engine: GameEngine,
    state: GameState,
    action: Action,
    team: Team,
    weights: HeuristicWeights = STYLE_WEIGHTS["balanced"],
) -> float:
    next_state = apply_action_for_evaluation(engine, state, action)
    if next_state is None:
        return -1_000_000.0

    active_weight = 0.5 * (weights.enter_base + weights.capture)
    score = heuristic_state_value(next_state, team, weights) - heuristic_state_value(state, team, weights)
    score += (weights.enter_base - active_weight) * entry_gain(action, team)
    score += (weights.capture - active_weight) * capture_count(state, next_state, team)
    if not starts_new_circle(state, action):
        score += weights.avoid_new_circle
    if action_card_rank(action, engine.cards_by_id) == Rank.JOKER:
        score -= weights.preserve_joker
    return score


def rank_actions_by_heuristic(
    engine: GameEngine,
    state: GameState,
    actions: Iterable[Action],
    team: Team,
    weights: HeuristicWeights = STYLE_WEIGHTS["balanced"],
) -> list[Action]:
    return sorted(
        actions,
        key=lambda action: (
            -heuristic_transition_score(engine, state, action, team, weights),
            deterministic_action_key(action, engine.cards_by_id),
        ),
    )


def deterministic_action_key(action: Action, cards_by_id: dict[int, Card]) -> tuple[int, int, str]:
    rank = action_card_rank(action, cards_by_id)
    return (
        CARD_VALUE.get(rank, 10_000) if rank is not None else 10_000,
        action_card_id(action),
        repr(action),
    )


def apply_action_for_evaluation(
    engine: GameEngine,
    state: GameState,
    action: Action,
) -> Optional[GameState]:
    try:
        return engine_rules.apply_action(state, action, engine.cards_by_id)
    except ValueError:
        return None


def safe_entry_gain(before: GameState, after: GameState, team: Team) -> int:
    gain = 0
    for player in TEAM_PLAYERS[team]:
        for pawn in player_pawns(player):
            before_pos = get_pawn_position(before, pawn)
            after_pos = get_pawn_position(after, pawn)
            if before_pos.kind != PositionKind.SAFE and after_pos.kind == PositionKind.SAFE:
                gain += 1
            elif (
                before_pos.kind == PositionKind.SAFE
                and after_pos.kind == PositionKind.SAFE
                and before_pos.index is not None
                and after_pos.index is not None
                and after_pos.index > before_pos.index
            ):
                gain += 1
    return gain


def entry_gain(action: Action, team: Team) -> int:
    if isinstance(action, PlayEnterAction) and team_of(action.pawn.owner) == team:
        return 1
    return 0


def capture_count(before: GameState, after: GameState, team: Team) -> int:
    captures = 0
    for player in PlayerId:
        if team_of(player) == team:
            continue
        for pawn in player_pawns(player):
            before_pos = get_pawn_position(before, pawn)
            after_pos = get_pawn_position(after, pawn)
            if before_pos.kind != PositionKind.BASE and after_pos.kind == PositionKind.BASE:
                captures += 1
    return captures


def pawn_progress(state: GameState, pawn: PawnRef) -> int:
    position = get_pawn_position(state, pawn)
    if position.kind == PositionKind.BASE:
        return 0
    if position.kind == PositionKind.SAFE and position.index is not None:
        return 1000 + position.index
    if position.kind == PositionKind.TRACK and position.index is not None:
        progress = 1 + ((position.index - entry_index(pawn.owner)) % MAIN_TRACK_LENGTH)
        if pawn_safe_entry_ready(state, pawn):
            progress += MAIN_TRACK_LENGTH
        return progress
    return 0


def team_progress(state: GameState, team: Team) -> int:
    return sum(pawn_progress(state, pawn) for player in TEAM_PLAYERS[team] for pawn in player_pawns(player))


def team_track_progress(state: GameState, team: Team) -> int:
    return sum(
        pawn_progress(state, pawn)
        for player in TEAM_PLAYERS[team]
        for pawn in player_pawns(player)
        if get_pawn_position(state, pawn).kind == PositionKind.TRACK
    )


def team_safe_depth(state: GameState, team: Team) -> int:
    return sum(
        (get_pawn_position(state, pawn).index or 0) + 1
        for player in TEAM_PLAYERS[team]
        for pawn in player_pawns(player)
        if get_pawn_position(state, pawn).kind == PositionKind.SAFE
    )


def team_active_count(state: GameState, team: Team) -> int:
    return sum(
        1
        for player in TEAM_PLAYERS[team]
        for pawn in player_pawns(player)
        if get_pawn_position(state, pawn).kind != PositionKind.BASE
    )


def starts_new_circle(state: GameState, action: Action) -> bool:
    if isinstance(action, PlayStepCardAction):
        if action.direction != MoveDirection.FORWARD or not pawn_safe_entry_ready(state, action.pawn):
            return False
        path = simulate_step_move(
            state,
            action.pawn,
            direction=action.direction,
            steps=action.steps,
            prefer_safe_entry=action.prefer_safe_entry,
        )
        return path is not None and path.crossed_own_entry_from_behind and path.end.kind == PositionKind.TRACK
    if isinstance(action, PlaySevenSplitAction):
        return any((not move.prefer_safe_entry) and pawn_safe_entry_ready(state, move.pawn) for move in action.moves)
    return False


def action_card_id(action: Action) -> int:
    if isinstance(
        action,
        (SwapCardAction, PlayEnterAction, PlayStepCardAction, PlaySevenSplitAction, PlayJackSwapAction),
    ):
        return action.card_id
    return 10_000


def action_card_rank(action: Action, cards_by_id: dict[int, Card]) -> Optional[Rank]:
    card_id = action_card_id(action)
    if card_id in cards_by_id:
        return cards_by_id[card_id].rank
    return None
