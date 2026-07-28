from __future__ import annotations

from typing import Iterable, Optional

from brandi_dog.engine import rules as engine_rules
from brandi_dog.engine.actions import (
    Action,
    DiscardHandAction,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
    SkipTurnAction,
    SwapCardAction,
)
from brandi_dog.engine.cards import Card, Rank
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    GameState,
    PawnRef,
    PlayerId,
    RoundStage,
    Team,
    active_swap_player,
    hand_of,
)
from brandi_dog.agents.standard_policy import (
    CARD_VALUE as CARD_ORDER,
    STYLE_WEIGHTS,
    action_card_id as standard_action_card_id,
    apply_action_for_evaluation,
    deterministic_action_key,
    heuristic_state_value,
    heuristic_transition_score,
    pawn_progress as standard_pawn_progress,
    rank_actions_by_heuristic,
    reduce_standard_candidates,
    starts_new_circle as standard_starts_new_circle,
)

JOKER_ACTION_TYPES = (PlayEnterAction, PlayStepCardAction, PlaySevenSplitAction, PlayJackSwapAction)


def active_player_for_state(state: GameState) -> PlayerId:
    if state.round_stage == RoundStage.TEAM_SWAPS:
        return active_swap_player(state)
    return state.play_current


def candidate_actions(engine: GameEngine, state: GameState) -> tuple[Action, ...]:
    legal = engine.legal_actions(state)
    if not legal:
        return ()
    reduced = reduce_standard_candidates(
        engine,
        state,
        legal,
        simplify_seven_pawn_threshold=4,
    ).actions
    if reduced:
        return reduced
    fallback = [action for action in legal if isinstance(action, (DiscardHandAction, SkipTurnAction))]
    return tuple(fallback or legal)


def filter_redundant_joker_actions(
    state: GameState,
    actions: Iterable[Action],
    cards_by_id: dict[int, Card],
) -> list[Action]:
    if state.round_stage != RoundStage.PLAY_LOOP:
        return list(actions)
    player = state.play_current
    non_joker_ranks = {
        cards_by_id[card_id].rank
        for card_id in hand_of(state, player)
        if cards_by_id[card_id].rank != Rank.JOKER
    }
    filtered: list[Action] = []
    for action in actions:
        if not isinstance(action, JOKER_ACTION_TYPES):
            filtered.append(action)
            continue
        if cards_by_id[action.card_id].rank == Rank.JOKER and action.represented_rank in non_joker_ranks:
            continue
        filtered.append(action)
    return filtered


def filter_duplicate_base_entries(actions: Iterable[Action]) -> list[Action]:
    seen: set[tuple[PlayerId, int, Rank]] = set()
    filtered: list[Action] = []
    for action in actions:
        if not isinstance(action, PlayEnterAction):
            filtered.append(action)
            continue
        key = (action.player, action.card_id, action.represented_rank)
        if key in seen:
            continue
        seen.add(key)
        filtered.append(action)
    return filtered


def simplify_seven_actions(actions: Iterable[Action]) -> list[Action]:
    filtered: list[Action] = []
    for action in actions:
        if not isinstance(action, PlaySevenSplitAction):
            filtered.append(action)
            continue
        if len(action.moves) == 1 and action.moves[0].steps == 7:
            filtered.append(action)
    return filtered


def rank_actions(
    engine: GameEngine,
    state: GameState,
    actions: Iterable[Action],
    team: Team,
) -> list[Action]:
    return rank_actions_by_heuristic(engine, state, actions, team, STYLE_WEIGHTS["balanced"])


def score_action_immediate(engine: GameEngine, state: GameState, action: Action, team: Team) -> tuple[float, int, int]:
    score = heuristic_transition_score(engine, state, action, team, STYLE_WEIGHTS["balanced"])
    card_value, card_id, _ = deterministic_action_key(action, engine.cards_by_id)
    return (score, -card_value, -card_id)


def score_state_for_team(state: GameState, team: Team) -> float:
    return heuristic_state_value(state, team, STYLE_WEIGHTS["balanced"])


def apply_action_for_simulation(engine: GameEngine, state: GameState, action: Action) -> Optional[GameState]:
    # Avoid GameEngine.step: limited-horizon rollouts stop before a new deal.
    return apply_action_for_evaluation(engine, state, action)


def is_end_of_current_round(state: GameState) -> bool:
    return state.round_stage == RoundStage.GAME_OVER or engine_rules.all_hands_empty(state)


def dedupe_actions(actions: Iterable[Action], cards_by_id: dict[int, Card]) -> list[Action]:
    deduped: dict[tuple, Action] = {}
    for action in actions:
        key = action_key(action, cards_by_id)
        current = deduped.get(key)
        if current is None or action_card_id(action) < action_card_id(current):
            deduped[key] = action
    return list(deduped.values())


def action_key(action: Action, cards_by_id: dict[int, Card]) -> tuple:
    if isinstance(action, SwapCardAction):
        return ("swap", action.player, cards_by_id[action.card_id].rank)
    if isinstance(action, PlayEnterAction):
        return ("enter", action.player, cards_by_id[action.card_id].rank, action.represented_rank)
    if isinstance(action, PlayStepCardAction):
        return (
            "step",
            action.player,
            cards_by_id[action.card_id].rank,
            action.represented_rank,
            action.pawn,
            action.steps,
            action.direction,
            action.prefer_safe_entry,
        )
    if isinstance(action, PlaySevenSplitAction):
        return (
            "seven",
            action.player,
            cards_by_id[action.card_id].rank,
            action.represented_rank,
            tuple((move.pawn, move.steps, move.prefer_safe_entry) for move in action.moves),
        )
    if isinstance(action, PlayJackSwapAction):
        return (
            "jack",
            action.player,
            cards_by_id[action.card_id].rank,
            action.represented_rank,
            action.source,
            action.target,
        )
    if isinstance(action, DiscardHandAction):
        return ("discard", action.player)
    if isinstance(action, SkipTurnAction):
        return ("skip", action.player)
    return ("raw", repr(action))


def action_card_id(action: Action) -> int:
    return standard_action_card_id(action)


def action_rank(action: Action, cards_by_id: dict[int, Card]) -> Rank:
    card_id = action_card_id(action)
    if card_id in cards_by_id:
        return cards_by_id[card_id].rank
    return Rank.TWO


def moved_pawns(action: Action) -> tuple[PawnRef, ...]:
    if isinstance(action, PlayEnterAction):
        return (action.pawn,)
    if isinstance(action, PlayStepCardAction):
        return (action.pawn,)
    if isinstance(action, PlaySevenSplitAction):
        return tuple(move.pawn for move in action.moves)
    if isinstance(action, PlayJackSwapAction):
        return (action.source, action.target)
    return ()


def starts_new_circle(state: GameState, action: Action) -> bool:
    return standard_starts_new_circle(state, action)


def pawn_progress(state: GameState, pawn: PawnRef) -> int:
    return standard_pawn_progress(state, pawn)
