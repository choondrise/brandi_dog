from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Iterable

from brandi_dog.agents import AdvancedHeuristicAgent, action_evaluation
from brandi_dog.agents.card_beliefs import KnownCard, determinize_hidden_hands_with_known_cards
from brandi_dog.agents.deep_learning_agent import DeepLearningAgent
from brandi_dog.engine.actions import Action
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import GameState, PlayerId, Team, team_of

from .agent import StrategicSearchRLAgent
from .candidates import EvaluatedCandidate, evaluate_legal_actions, select_search_frontier
from .config import SearchConfig
from .evaluation import BeliefComponents, BeliefMetricEstimator, StrategicEvaluator, StrategicScore, moves_entry_pawn
from .transitions import apply_known_legal_action


@dataclass(frozen=True)
class CandidateSearchScore:
    action: Action
    mean: float
    standard_error: float
    samples: int
    immediate_score: float
    model_score: float


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[CandidateSearchScore, ...]
    probabilities: tuple[float, ...]
    legal_action_count: int
    admitted_action_count: int
    allied_capture_suppressed: int
    equivalent_results_removed: int
    beam_width: int
    expanded_determinizations: bool

    @property
    def best_index(self) -> int:
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)


class StrategicBeliefSearch:
    """End-of-round determinized search used as an offline policy teacher."""

    def __init__(
        self,
        initial_model_path: str,
        config: SearchConfig | None = None,
        seed: int = 1,
        device: str = "auto",
        snapshot_paths: Iterable[str] = (),
    ) -> None:
        self.config = config or SearchConfig()
        self.config.validate()
        self.seed = seed
        self.search_index = 0
        self.evaluator = StrategicEvaluator()
        self.cheap_policy = StrategicSearchRLAgent(
            seed=seed,
            weights_path=initial_model_path,
            device=device,
            encoder="v2",
        )
        self.policy_pool = _RolloutPolicyPool(
            initial_model_path=initial_model_path,
            snapshot_paths=tuple(snapshot_paths),
            mix=self.config.rollout_mix,
        )

    def search(
        self,
        engine: GameEngine,
        state: GameState,
        known_cards: Iterable[KnownCard] = (),
    ) -> SearchResult:
        observer = action_evaluation.active_player_for_state(state)
        team = team_of(observer)
        legal = engine.legal_actions(state)
        if not legal:
            raise RuntimeError("Cannot search a state without legal actions")
        evaluated, legal_count, suppressed = evaluate_legal_actions(
            engine,
            state,
            team,
            self.evaluator,
        )
        frontier = select_search_frontier(engine, evaluated, self.config)
        if not frontier.candidates:
            raise RuntimeError("No valid candidates remained after strategic admission")
        frontier_model_scores = self.cheap_policy.score_actions(
            engine,
            state,
            tuple(candidate.action for candidate in frontier.candidates),
        )
        frontier_candidates = tuple(
            EvaluatedCandidate(
                action=candidate.action,
                next_state=candidate.next_state,
                strategic_score=candidate.strategic_score,
                model_score=model_score,
                original_index=candidate.original_index,
                categories=candidate.categories,
            )
            for candidate, model_score in zip(frontier.candidates, frontier_model_scores)
        )

        decision_seed = self.seed + self.search_index * 10_000_019
        self.search_index += 1
        known = tuple(known_cards)
        values: list[list[float]] = [[] for _ in frontier_candidates]
        for rollout_index in range(self.config.initial_determinizations):
            self._score_determinization(
                state,
                observer,
                team,
                frontier_candidates,
                rollout_index,
                decision_seed,
                known,
                values,
            )

        expanded = False
        if self._needs_more_samples(values):
            expanded = True
            for rollout_index in range(
                self.config.initial_determinizations,
                self.config.maximum_determinizations,
            ):
                self._score_determinization(
                    state,
                    observer,
                    team,
                    frontier_candidates,
                    rollout_index,
                    decision_seed,
                    known,
                    values,
                )

        scored = tuple(
            CandidateSearchScore(
                action=candidate.action,
                mean=fmean(candidate_values),
                standard_error=_standard_error(candidate_values),
                samples=len(candidate_values),
                immediate_score=candidate.strategic_score.scalar,
                model_score=candidate.model_score,
            )
            for candidate, candidate_values in zip(frontier_candidates, values)
        )
        probabilities = _softmax(
            [candidate.mean for candidate in scored],
            temperature=self.config.score_temperature,
        )
        return SearchResult(
            candidates=scored,
            probabilities=probabilities,
            legal_action_count=legal_count,
            admitted_action_count=len(evaluated),
            allied_capture_suppressed=suppressed,
            equivalent_results_removed=frontier.equivalent_results_removed,
            beam_width=frontier.beam_width,
            expanded_determinizations=expanded,
        )

    def _score_determinization(
        self,
        state: GameState,
        observer: PlayerId,
        team: Team,
        candidates: tuple[EvaluatedCandidate, ...],
        rollout_index: int,
        decision_seed: int,
        known_cards: tuple[KnownCard, ...],
        values: list[list[float]],
    ) -> None:
        determinized = determinize_hidden_hands_with_known_cards(
            state,
            observer,
            random.Random(decision_seed + rollout_index * 1_000_003 + 91_337),
            known_cards=known_cards,
        )
        rollout_scores: list[StrategicScore | None] = []
        for candidate_index, candidate in enumerate(candidates):
            rollout_scores.append(
                self._rollout_candidate(
                    determinized,
                    candidate.action,
                    observer,
                    team,
                    decision_seed,
                    rollout_index,
                )
            )
        utilities = _lexicographic_utilities(rollout_scores)
        for candidate_index, utility in enumerate(utilities):
            values[candidate_index].append(utility)

    def _rollout_candidate(
        self,
        determinized_state: GameState,
        initial_action: Action,
        observer: PlayerId,
        team: Team,
        decision_seed: int,
        rollout_index: int,
    ) -> StrategicScore | None:
        local_engine = GameEngine(seed=decision_seed + rollout_index * 65_537)
        rollout_state = apply_known_legal_action(
            determinized_state,
            initial_action,
            local_engine.cards_by_id,
        )
        if rollout_state is None:
            return None

        mobility_pressure = self._action_consequence_pressure(
            determinized_state,
            initial_action,
            team,
            local_engine,
        )

        maximum_turns = (
            sum(len(hand) for hand in rollout_state.hands)
            + self.config.max_rollout_turn_padding
        )
        turn = 0
        while not action_evaluation.is_end_of_current_round(rollout_state) and turn < maximum_turns:
            actor = action_evaluation.active_player_for_state(rollout_state)
            action = self.policy_pool.select_action(
                local_engine,
                rollout_state,
                actor,
                decision_seed=decision_seed,
                rollout_index=rollout_index,
                turn_index=turn,
            )
            mobility_pressure += self._action_consequence_pressure(
                rollout_state,
                action,
                team,
                local_engine,
            )
            next_state = apply_known_legal_action(rollout_state, action, local_engine.cards_by_id)
            if next_state is None:
                break
            rollout_state = next_state
            turn += 1

        measured = BeliefMetricEstimator(local_engine).estimate(rollout_state, team)
        belief = BeliefComponents(
            mobility_pressure=max(-1.0, min(1.0, measured.mobility_pressure + mobility_pressure / 4.0)),
            seven_safety=measured.seven_safety,
        )
        return self.evaluator.score(rollout_state, team, belief=belief)

    def _action_consequence_pressure(
        self,
        state: GameState,
        action: Action,
        team: Team,
        engine: GameEngine,
    ) -> float:
        actor = getattr(action, "player", None)
        if actor is None:
            return 0.0
        sign = 1.0 if team_of(actor) != team else -1.0
        from brandi_dog.engine.actions import DiscardHandAction, SkipTurnAction

        if isinstance(action, DiscardHandAction):
            return sign
        if isinstance(action, SkipTurnAction) or not moves_entry_pawn(state, action):
            return 0.0
        legal = engine.legal_actions(state)
        playable = [
            candidate
            for candidate in legal
            if not isinstance(candidate, (DiscardHandAction, SkipTurnAction))
        ]
        if playable and all(moves_entry_pawn(state, candidate) for candidate in playable):
            return 0.5 * sign
        return 0.0

    def _needs_more_samples(self, values: list[list[float]]) -> bool:
        if self.config.maximum_determinizations <= self.config.initial_determinizations:
            return False
        if len(values) < 2:
            return False
        order = sorted(range(len(values)), key=lambda index: fmean(values[index]), reverse=True)
        best, second = order[:2]
        margin = fmean(values[best]) - fmean(values[second])
        uncertainty = self.config.uncertainty_multiplier * (
            _standard_error(values[best]) + _standard_error(values[second])
        )
        return margin <= uncertainty


class _RolloutPolicyPool:
    def __init__(self, initial_model_path: str, snapshot_paths: tuple[str, ...], mix) -> None:
        self.initial_model_path = initial_model_path
        self.snapshot_paths = tuple(path for path in snapshot_paths if Path(path).is_file())
        self.mix = mix
        self.models: dict[str, DeepLearningAgent] = {}

    def select_action(
        self,
        engine: GameEngine,
        state: GameState,
        actor: PlayerId,
        decision_seed: int,
        rollout_index: int,
        turn_index: int,
    ) -> Action:
        seat_seed = decision_seed + rollout_index * 1_000_003 + int(actor) * 65_537
        policy_rng = random.Random(seat_seed)
        policy_kind = self._sample_kind(policy_rng.random())
        action_seed = seat_seed + turn_index * 97
        if policy_kind == "advanced":
            return AdvancedHeuristicAgent(seed=action_seed, style="balanced").select_action(engine, state)

        path = self.initial_model_path
        if policy_kind == "snapshot" and self.snapshot_paths:
            path = self.snapshot_paths[policy_rng.randrange(len(self.snapshot_paths))]
        agent = self.models.get(path)
        if agent is None:
            agent = DeepLearningAgent(
                seed=action_seed,
                weights_path=path,
                device="cpu",
                encoder="v2",
            )
            self.models[path] = agent
        _reset_agent_rng(agent, action_seed)
        return agent.select_action(engine, state)

    def _sample_kind(self, draw: float) -> str:
        advanced = self.mix.advanced
        ranking = self.mix.ranking
        snapshots = self.mix.snapshots
        if not self.snapshot_paths:
            ranking += snapshots
            snapshots = 0.0
        if draw < advanced:
            return "advanced"
        if draw < advanced + ranking:
            return "ranking"
        return "snapshot"


def _reset_agent_rng(agent: object, seed: int) -> None:
    for offset, target in enumerate(
        (
            agent,
            getattr(agent, "fallback_agent", None),
            getattr(agent, "candidate_agent", None),
        )
    ):
        if target is not None and hasattr(target, "rng"):
            target.rng = random.Random(seed + offset)


def _standard_error(values: list[float]) -> float:
    if len(values) < 2:
        return math.inf
    return stdev(values) / math.sqrt(len(values))


def _softmax(values: list[float], temperature: float) -> tuple[float, ...]:
    maximum = max(values)
    exponentials = [math.exp(max(-60.0, min(60.0, (value - maximum) / temperature))) for value in values]
    total = sum(exponentials)
    return tuple(value / total for value in exponentials)


def _lexicographic_utilities(scores: list[StrategicScore | None]) -> tuple[float, ...]:
    keys = [
        score.lexicographic_key if score is not None else (-math.inf,) * 8
        for score in scores
    ]
    ordered_unique = sorted(set(keys))
    if len(ordered_unique) == 1:
        return tuple(0.5 for _ in keys)
    utility_by_key = {
        key: index / (len(ordered_unique) - 1)
        for index, key in enumerate(ordered_unique)
    }
    return tuple(utility_by_key[key] for key in keys)
