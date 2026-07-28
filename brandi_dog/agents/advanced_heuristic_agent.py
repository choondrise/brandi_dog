from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from brandi_dog.engine.actions import (
    Action,
    MoveDirection,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
)
from brandi_dog.engine.board import MAIN_TRACK_LENGTH, simulate_step_move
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
    active_swap_player,
    get_pawn_position,
    player_pawns,
    team_of,
)
from brandi_dog.agents.standard_policy import (
    STYLE_WEIGHTS,
    action_card_id,
    action_card_rank,
    apply_action_for_evaluation,
    capture_count,
    deterministic_action_key,
    entry_gain,
    heuristic_state_value,
    heuristic_transition_score,
    pawn_progress,
    rank_actions_by_heuristic,
    reduce_standard_candidates,
    safe_entry_gain,
    select_standard_swap_action,
    starts_new_circle,
    team_progress,
)


@dataclass
class AdvancedHeuristicStats:
    total_play_decisions: int = 0
    intention_matched_decisions: int = 0
    fallback_decisions: int = 0
    matched_safe_entry: int = 0
    matched_enter_base: int = 0
    matched_capture: int = 0
    matched_progress: int = 0
    matched_any_safe_entry: int = 0
    matched_any_enter_base: int = 0
    matched_any_capture: int = 0
    matched_any_progress: int = 0
    seven_simplified_decisions: int = 0
    seven_actions_removed: int = 0


@dataclass(frozen=True)
class _Intention:
    kind: str
    score: float
    pawn: Optional[PawnRef] = None
    target: Optional[PawnRef] = None
    min_steps: Optional[int] = None
    max_steps: Optional[int] = None


class AdvancedHeuristicAgent:
    def __init__(
        self,
        seed: Optional[int] = None,
        rng: Optional[random.Random] = None,
        style: str = "balanced",
        top_n_intentions: int = 3,
        simplify_seven_pawn_threshold: int = 4,
    ):
        if rng is not None and seed is not None:
            raise ValueError("Provide either seed or rng, not both")
        if style not in STYLE_WEIGHTS:
            raise ValueError("style must be one of: balanced, aggressive, defensive")
        if top_n_intentions <= 0:
            raise ValueError("top_n_intentions must be greater than zero")
        if simplify_seven_pawn_threshold < 0:
            raise ValueError("simplify_seven_pawn_threshold must be non-negative")
        self.rng = rng if rng is not None else random.Random(seed)
        self.style = style
        self.weights = STYLE_WEIGHTS[style]
        self.top_n_intentions = top_n_intentions
        self.simplify_seven_pawn_threshold = simplify_seven_pawn_threshold
        self.stats = AdvancedHeuristicStats()

    def select_action(self, engine: GameEngine, state: GameState) -> Action:
        options = self.candidate_actions(engine, state)
        if not options:
            raise RuntimeError("No legal actions available")
        actor = active_swap_player(state) if state.round_stage == RoundStage.TEAM_SWAPS else state.play_current
        if state.round_stage == RoundStage.TEAM_SWAPS:
            return self._select_swap_action(options, state, actor, engine.cards_by_id)
        return self._select_play_action(engine, state, options, actor)

    def candidate_actions(self, engine: GameEngine, state: GameState) -> tuple[Action, ...]:
        options = engine.legal_actions(state)
        reduction = reduce_standard_candidates(
            engine,
            state,
            options,
            simplify_seven_pawn_threshold=self.simplify_seven_pawn_threshold,
        )
        if reduction.simplified_seven:
            self.stats.seven_simplified_decisions += 1
            self.stats.seven_actions_removed += reduction.removed_seven_actions
        return reduction.actions

    def rank_actions(self, engine: GameEngine, state: GameState, actions: tuple[Action, ...]) -> list[Action]:
        """Return actions ordered from best to worst by this agent's immediate heuristic score."""

        if state.round_stage == RoundStage.TEAM_SWAPS:
            actor = active_swap_player(state)
        else:
            actor = state.play_current
        team = team_of(actor)
        return rank_actions_by_heuristic(engine, state, actions, team, self.weights)

    def state_value(self, state: GameState, team: Team) -> float:
        return heuristic_state_value(state, team, self.weights)

    def action_tie_break_key(self, engine: GameEngine, action: Action) -> tuple[int, int, str]:
        return deterministic_action_key(action, engine.cards_by_id)

    def reset_stats(self) -> None:
        self.stats = AdvancedHeuristicStats()

    def report_stats(self) -> dict[str, object]:
        total = self.stats.total_play_decisions
        fallback_rate = self.stats.fallback_decisions / total if total else 0.0
        intention_rate = self.stats.intention_matched_decisions / total if total else 0.0
        return {
            "style": self.style,
            "top_n_intentions": self.top_n_intentions,
            "total_play_decisions": total,
            "intention_matched_decisions": self.stats.intention_matched_decisions,
            "fallback_decisions": self.stats.fallback_decisions,
            "intention_match_rate": intention_rate,
            "fallback_rate": fallback_rate,
            "seven_simplified_decisions": self.stats.seven_simplified_decisions,
            "seven_actions_removed": self.stats.seven_actions_removed,
            "matched_by_kind": {
                "safe_entry": self.stats.matched_safe_entry,
                "enter_base": self.stats.matched_enter_base,
                "capture": self.stats.matched_capture,
                "progress": self.stats.matched_progress,
                "any_safe_entry": self.stats.matched_any_safe_entry,
                "any_enter_base": self.stats.matched_any_enter_base,
                "any_capture": self.stats.matched_any_capture,
                "any_progress": self.stats.matched_any_progress,
            },
        }

    def _select_swap_action(
        self,
        options: tuple[Action, ...],
        state: GameState,
        actor: PlayerId,
        cards_by_id: dict[int, Card],
    ) -> Action:
        return select_standard_swap_action(options, state, actor, cards_by_id)

    def _select_play_action(
        self,
        engine: GameEngine,
        state: GameState,
        options: tuple[Action, ...],
        actor: PlayerId,
    ) -> Action:
        self.stats.total_play_decisions += 1
        team = team_of(actor)
        intentions = self._top_intentions(state, team)
        for intention in intentions:
            matches = [action for action in options if self._matches_intention(engine, state, action, intention, team)]
            if matches:
                self.stats.intention_matched_decisions += 1
                self._record_intention_match(intention.kind)
                return self._best_action_by_score(engine, state, matches, team)

        for intention in self._broad_intentions():
            matches = [action for action in options if self._matches_intention(engine, state, action, intention, team)]
            if matches:
                self.stats.intention_matched_decisions += 1
                self._record_intention_match(intention.kind)
                return self._best_action_by_score(engine, state, matches, team)

        self.stats.fallback_decisions += 1
        return self._best_action_by_score(engine, state, list(options), team)

    def _record_intention_match(self, kind: str) -> None:
        if kind == "safe_entry":
            self.stats.matched_safe_entry += 1
        elif kind == "enter_base":
            self.stats.matched_enter_base += 1
        elif kind == "capture":
            self.stats.matched_capture += 1
        elif kind == "progress":
            self.stats.matched_progress += 1
        elif kind == "any_safe_entry":
            self.stats.matched_any_safe_entry += 1
        elif kind == "any_enter_base":
            self.stats.matched_any_enter_base += 1
        elif kind == "any_capture":
            self.stats.matched_any_capture += 1
        elif kind == "any_progress":
            self.stats.matched_any_progress += 1

    def _broad_intentions(self) -> tuple[_Intention, ...]:
        return (
            _Intention(kind="any_safe_entry", score=self.weights.safe_entry),
            _Intention(kind="any_enter_base", score=self.weights.enter_base),
            _Intention(kind="any_capture", score=self.weights.capture),
            _Intention(kind="any_progress", score=self.weights.progress),
        )

    def _top_intentions(self, state: GameState, team: Team) -> list[_Intention]:
        intentions: list[_Intention] = []
        team_pawns = tuple(pawn for player in TEAM_PLAYERS[team] for pawn in player_pawns(player))
        enemy_pawns = tuple(pawn for player in PlayerId if team_of(player) != team for pawn in player_pawns(player))

        for pawn in team_pawns:
            position = get_pawn_position(state, pawn)
            if position.kind == PositionKind.BASE:
                intentions.append(_Intention(kind="enter_base", score=self.weights.enter_base, pawn=pawn))
                continue

            safe_steps = self._safe_entry_steps(state, pawn)
            if safe_steps is not None:
                intentions.append(
                    _Intention(
                        kind="safe_entry",
                        score=self.weights.safe_entry + self._pawn_progress(state, pawn),
                        pawn=pawn,
                        min_steps=safe_steps,
                        max_steps=13,
                    )
                )

            capture_steps, target = self._nearest_capture(state, pawn, enemy_pawns)
            if capture_steps is not None:
                intentions.append(
                    _Intention(
                        kind="capture",
                        score=self.weights.capture + self._pawn_progress(state, target),
                        pawn=pawn,
                        target=target,
                        min_steps=capture_steps,
                        max_steps=capture_steps,
                    )
                )

            intentions.append(
                _Intention(
                    kind="progress",
                    score=self.weights.progress * self._pawn_progress(state, pawn),
                    pawn=pawn,
                    min_steps=1,
                    max_steps=13,
                )
            )

        intentions.sort(key=lambda intention: intention.score, reverse=True)
        return intentions[: self.top_n_intentions]

    def _matches_intention(
        self,
        engine: GameEngine,
        state: GameState,
        action: Action,
        intention: _Intention,
        team: Team,
    ) -> bool:
        if intention.kind == "enter_base":
            return isinstance(action, PlayEnterAction) and team_of(action.pawn.owner) == team
        if intention.kind == "any_enter_base":
            return isinstance(action, PlayEnterAction) and team_of(action.pawn.owner) == team

        if intention.pawn is not None and intention.pawn not in self._moved_pawns(action):
            return False

        if intention.min_steps is not None and not self._action_can_cover_steps(action, intention.pawn, intention.min_steps, intention.max_steps):
            return False

        next_state = self._try_apply_action(engine, state, action)
        if next_state is None:
            return False

        if intention.kind == "safe_entry":
            assert intention.pawn is not None
            before = get_pawn_position(state, intention.pawn)
            after = get_pawn_position(next_state, intention.pawn)
            return before.kind != PositionKind.SAFE and after.kind == PositionKind.SAFE

        if intention.kind == "any_safe_entry":
            return self._safe_entry_gain(state, next_state, team) > 0

        if intention.kind == "capture":
            if intention.target is None:
                return False
            before = get_pawn_position(state, intention.target)
            after = get_pawn_position(next_state, intention.target)
            return before.kind != PositionKind.BASE and after.kind == PositionKind.BASE

        if intention.kind == "any_capture":
            return self._capture_count(state, next_state, team) > 0

        if intention.kind == "progress":
            assert intention.pawn is not None
            return self._pawn_progress(next_state, intention.pawn) > self._pawn_progress(state, intention.pawn)

        if intention.kind == "any_progress":
            return self._team_progress(next_state, team) > self._team_progress(state, team)

        return False

    def _best_action_by_score(self, engine: GameEngine, state: GameState, actions: list[Action], team: Team) -> Action:
        scored = [(self._score_action(engine, state, action, team), action) for action in actions]
        best_score = max(score for score, _ in scored)
        best = [action for score, action in scored if score == best_score]
        return min(best, key=lambda action: self.action_tie_break_key(engine, action))

    def _score_action(self, engine: GameEngine, state: GameState, action: Action, team: Team) -> float:
        return heuristic_transition_score(engine, state, action, team, self.weights)

    def _safe_entry_steps(self, state: GameState, pawn: PawnRef) -> Optional[int]:
        for steps in range(1, 14):
            path = simulate_step_move(state, pawn, direction=MoveDirection.FORWARD, steps=steps, prefer_safe_entry=True)
            if path is not None and path.end.kind == PositionKind.SAFE:
                return steps
        return None

    def _nearest_capture(self, state: GameState, pawn: PawnRef, enemy_pawns: tuple[PawnRef, ...]) -> tuple[Optional[int], Optional[PawnRef]]:
        position = get_pawn_position(state, pawn)
        if position.kind != PositionKind.TRACK or position.index is None:
            return None, None
        best_steps: Optional[int] = None
        best_target: Optional[PawnRef] = None
        for target in enemy_pawns:
            target_position = get_pawn_position(state, target)
            if target_position.kind != PositionKind.TRACK or target_position.index is None:
                continue
            distance = (target_position.index - position.index) % MAIN_TRACK_LENGTH
            if distance <= 0 or distance > 13:
                continue
            if best_steps is None or distance < best_steps:
                best_steps = distance
                best_target = target
        return best_steps, best_target

    def _action_can_cover_steps(
        self,
        action: Action,
        pawn: Optional[PawnRef],
        min_steps: int,
        max_steps: Optional[int],
    ) -> bool:
        if pawn is None:
            return True
        if isinstance(action, PlayStepCardAction):
            return action.pawn == pawn and min_steps <= action.steps <= (max_steps or min_steps)
        if isinstance(action, PlaySevenSplitAction):
            return any(move.pawn == pawn and min_steps <= move.steps <= (max_steps or min_steps) for move in action.moves)
        return min_steps == 0

    def _try_apply_action(self, engine: GameEngine, state: GameState, action: Action) -> Optional[GameState]:
        return apply_action_for_evaluation(engine, state, action)

    def _moved_pawns(self, action: Action) -> tuple[PawnRef, ...]:
        if isinstance(action, PlayEnterAction):
            return (action.pawn,)
        if isinstance(action, PlayStepCardAction):
            return (action.pawn,)
        if isinstance(action, PlaySevenSplitAction):
            return tuple(move.pawn for move in action.moves)
        if isinstance(action, PlayJackSwapAction):
            return (action.source, action.target)
        return ()

    def _safe_entry_gain(self, before: GameState, after: GameState, team: Team) -> int:
        return safe_entry_gain(before, after, team)

    def _entry_gain(self, action: Action, team: Team) -> int:
        return entry_gain(action, team)

    def _capture_count(self, before: GameState, after: GameState, team: Team) -> int:
        return capture_count(before, after, team)

    def _team_progress(self, state: GameState, team: Team) -> int:
        return team_progress(state, team)

    def _pawn_progress(self, state: GameState, pawn: PawnRef) -> int:
        return pawn_progress(state, pawn)

    def _starts_new_circle(self, state: GameState, action: Action) -> bool:
        return starts_new_circle(state, action)

    def _action_card_id(self, action: Action) -> int:
        return action_card_id(action)

    def _action_card_rank(self, engine: GameEngine, action: Action) -> Optional[Rank]:
        return action_card_rank(action, engine.cards_by_id)

    def _action_card_value(self, engine: GameEngine, action: Action) -> int:
        return self.action_tie_break_key(engine, action)[0]
