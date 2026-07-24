from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from brandi_dog.agents import action_evaluation
from brandi_dog.engine.actions import (
    Action,
    DiscardHandAction,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
    SkipTurnAction,
)
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import GameState, PlayerId, PositionKind, Team, get_pawn_position, team_of

from .config import SearchConfig
from .evaluation import StrategicEvaluator, StrategicScore, allied_pawns_sent_to_base
from .transitions import apply_known_legal_action


@dataclass(frozen=True)
class EvaluatedCandidate:
    action: Action
    next_state: GameState
    strategic_score: StrategicScore
    model_score: float
    original_index: int
    categories: frozenset[str]

    @property
    def sort_key(self) -> tuple:
        return self.strategic_score.lexicographic_key + (self.model_score, -self.original_index)


@dataclass(frozen=True)
class FrontierSelection:
    candidates: tuple[EvaluatedCandidate, ...]
    legal_count: int
    valid_count: int
    allied_capture_suppressed: int
    equivalent_results_removed: int
    beam_width: int


def evaluate_legal_actions(
    engine: GameEngine,
    state: GameState,
    team: Team,
    evaluator: StrategicEvaluator,
    model_scores: Iterable[float] | None = None,
) -> tuple[list[EvaluatedCandidate], int, int]:
    """Apply and cheaply score every engine-legal action.

    Returns the admitted candidates, number of legal actions, and number of
    allied-capture actions conditionally suppressed. Invalid transitions are
    ignored defensively; engine-generated actions should normally all apply.
    """

    legal = engine.legal_actions(state)
    supplied_scores = list(model_scores) if model_scores is not None else [0.0] * len(legal)
    if len(supplied_scores) != len(legal):
        raise ValueError("model_scores must match the legal-action count")

    evaluated: list[EvaluatedCandidate] = []
    for index, (action, model_score) in enumerate(zip(legal, supplied_scores)):
        next_state = apply_known_legal_action(state, action, engine.cards_by_id)
        if next_state is None:
            continue
        evaluated.append(
            EvaluatedCandidate(
                action=action,
                next_state=next_state,
                strategic_score=evaluator.score(next_state, team),
                model_score=float(model_score),
                original_index=index,
                categories=_action_categories(state, next_state, action, team),
            )
        )

    non_capturing = [
        candidate
        for candidate in evaluated
        if allied_pawns_sent_to_base(state, candidate.next_state, team) == 0
    ]
    suppressed = 0
    if non_capturing:
        suppressed = len(evaluated) - len(non_capturing)
        evaluated = non_capturing
    return evaluated, len(legal), suppressed


def suppress_allied_capture_actions(
    engine: GameEngine,
    state: GameState,
    actions: Iterable[Action],
    team: Team,
) -> tuple[Action, ...]:
    """Suppress allied captures only when another legal action is available."""

    action_list = tuple(actions)
    non_capturing: list[Action] = []
    for action in action_list:
        next_state = apply_known_legal_action(state, action, engine.cards_by_id)
        if next_state is not None and allied_pawns_sent_to_base(state, next_state, team) == 0:
            non_capturing.append(action)
    return tuple(non_capturing) if non_capturing else action_list


def admit_policy_actions(
    engine: GameEngine,
    state: GameState,
    actions: Iterable[Action],
    team: Team,
) -> tuple[Action, ...]:
    """Inspect every legal action, then collapse strategically identical results.

    Full 7 generation can contain many card-id or split representations that
    produce the same observable successor. Keeping one deterministic
    representative preserves every distinct outcome while avoiding duplicate
    neural encodings during live inference and PPO collection.
    """

    evaluated: list[tuple[Action, GameState, bool]] = []
    for action in actions:
        next_state = apply_known_legal_action(state, action, engine.cards_by_id)
        if next_state is None:
            continue
        allied_capture = allied_pawns_sent_to_base(state, next_state, team) > 0
        evaluated.append((action, next_state, allied_capture))
    if not evaluated:
        return tuple(actions)
    if any(not item[2] for item in evaluated):
        evaluated = [item for item in evaluated if not item[2]]

    representatives: dict[tuple, tuple[Action, int]] = {}
    for action, next_state, _ in evaluated:
        key = _result_key(engine, next_state)
        tie_breaker = action_evaluation.action_card_id(action)
        current = representatives.get(key)
        if current is None or tie_breaker < current[1]:
            representatives[key] = (action, tie_breaker)
    return tuple(item[0] for item in representatives.values())


def select_search_frontier(
    engine: GameEngine,
    evaluated: Iterable[EvaluatedCandidate],
    config: SearchConfig,
) -> FrontierSelection:
    all_candidates = list(evaluated)
    if not all_candidates:
        return FrontierSelection((), 0, 0, 0, 0, 0)

    unique = _dedupe_result_states(engine, all_candidates)
    equivalent_removed = len(all_candidates) - len(unique)
    seven_candidates = [candidate for candidate in unique if isinstance(candidate.action, PlaySevenSplitAction)]
    non_seven = [candidate for candidate in unique if not isinstance(candidate.action, PlaySevenSplitAction)]
    beam_width = 0
    if seven_candidates:
        beam_width = max(
            config.beam_min_width,
            min(config.beam_max_width, int(math.ceil(math.sqrt(len(seven_candidates))))),
        )
        seven_candidates = _adaptive_seven_beam(seven_candidates, beam_width)

    searchable = non_seven + seven_candidates
    ranked = sorted(searchable, key=lambda candidate: candidate.sort_key, reverse=True)
    selected: list[EvaluatedCandidate] = []

    # Reserve category coverage before filling by global rank. This prevents a
    # strong but one-note immediate score from excluding a qualitatively
    # different capture, entry, safe-entry, Jack, or 7 family.
    category_best: dict[str, EvaluatedCandidate] = {}
    for candidate in ranked:
        for category in candidate.categories:
            category_best.setdefault(category, candidate)
    for candidate in sorted(set(category_best.values()), key=lambda item: item.sort_key, reverse=True):
        if len(selected) >= config.frontier_size:
            break
        selected.append(candidate)

    for candidate in ranked:
        if len(selected) >= config.frontier_size:
            break
        if candidate not in selected:
            selected.append(candidate)

    return FrontierSelection(
        candidates=tuple(selected),
        legal_count=len(all_candidates),
        valid_count=len(unique),
        allied_capture_suppressed=0,
        equivalent_results_removed=equivalent_removed,
        beam_width=beam_width,
    )


def _adaptive_seven_beam(
    candidates: list[EvaluatedCandidate],
    beam_width: int,
) -> list[EvaluatedCandidate]:
    """Prune complete engine-validated 7 actions by ordered split prefixes."""

    pool = list(candidates)
    maximum_depth = max(len(candidate.action.moves) for candidate in pool if isinstance(candidate.action, PlaySevenSplitAction))
    for depth in range(1, maximum_depth + 1):
        groups: dict[tuple, list[EvaluatedCandidate]] = {}
        for candidate in pool:
            action = candidate.action
            assert isinstance(action, PlaySevenSplitAction)
            prefix = tuple(
                (move.pawn, move.steps, move.prefer_safe_entry)
                for move in action.moves[:depth]
            )
            if len(action.moves) < depth:
                prefix += (("complete", len(action.moves)),)
            groups.setdefault(prefix, []).append(candidate)
        kept_prefixes = sorted(
            groups,
            key=lambda prefix: max(item.sort_key for item in groups[prefix]),
            reverse=True,
        )[:beam_width]
        pool = [candidate for prefix in kept_prefixes for candidate in groups[prefix]]
    return sorted(pool, key=lambda candidate: candidate.sort_key, reverse=True)


def _dedupe_result_states(
    engine: GameEngine,
    candidates: list[EvaluatedCandidate],
) -> list[EvaluatedCandidate]:
    selected: dict[tuple, EvaluatedCandidate] = {}
    for candidate in candidates:
        key = _result_key(engine, candidate.next_state)
        current = selected.get(key)
        if current is None or candidate.sort_key > current.sort_key:
            selected[key] = candidate
    return list(selected.values())


def _result_key(engine: GameEngine, state: GameState) -> tuple:
    return (
        state.round_stage,
        state.play_current,
        state.winner,
        state.pawn_positions,
        state.pawn_safe_entry_ready,
        tuple(_rank_histogram(engine, hand) for hand in state.hands),
    )


def _rank_histogram(engine: GameEngine, card_ids: Iterable[int]) -> tuple[int, ...]:
    ranks = tuple(card.rank.value for card in engine.cards_by_id.values())
    order = tuple(dict.fromkeys(ranks))
    counts = {rank: 0 for rank in order}
    for card_id in card_ids:
        counts[engine.cards_by_id[card_id].rank.value] += 1
    return tuple(counts[rank] for rank in order)


def _action_categories(
    before: GameState,
    after: GameState,
    action: Action,
    team: Team,
) -> frozenset[str]:
    categories: set[str] = set()
    if isinstance(action, PlaySevenSplitAction):
        categories.add("seven")
    elif isinstance(action, PlayEnterAction):
        categories.add("entry")
    elif isinstance(action, PlayJackSwapAction):
        categories.add("jack")
    elif isinstance(action, PlayStepCardAction):
        categories.add("step")
    elif isinstance(action, DiscardHandAction):
        categories.add("discard")
    elif isinstance(action, SkipTurnAction):
        categories.add("skip")

    if _enemy_capture_count(before, after, team):
        categories.add("capture")
    moved = action_evaluation.moved_pawns(action)
    if any(
        get_pawn_position(before, pawn).kind != PositionKind.SAFE
        and get_pawn_position(after, pawn).kind == PositionKind.SAFE
        for pawn in moved
        if team_of(pawn.owner) == team
    ):
        categories.add("safe_entry")
    return frozenset(categories or {"other"})


def _enemy_capture_count(before: GameState, after: GameState, team: Team) -> int:
    return sum(
        before_position.kind != PositionKind.BASE and after_position.kind == PositionKind.BASE
        for index, (before_position, after_position) in enumerate(zip(before.pawn_positions, after.pawn_positions))
        if team_of(PlayerId(index // 4)) != team
    )
