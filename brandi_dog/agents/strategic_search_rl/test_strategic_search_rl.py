from __future__ import annotations

import math

from tests.helpers import (
    blank_state,
    make_engine,
    place_safe,
    place_track,
    rank_card_id,
    with_player_hand,
)

from brandi_dog.engine.actions import PlayEnterAction
from brandi_dog.engine.cards import Rank
from brandi_dog.engine.state import PawnRef, PlayerId, Team

from .candidates import admit_policy_actions, evaluate_legal_actions
from .config import SearchConfig, TeacherDatasetConfig
from .dataset import TeacherSample, TeacherShardWriter, iter_teacher_samples
from .evaluation import (
    BeliefMetricEstimator,
    BoardComponents,
    StrategicEvaluator,
    StrategicScore,
    allied_pawns_sent_to_base,
)
from .search import StrategicBeliefSearch, _lexicographic_utilities
from .scenarios import build_target_scenario
from .transitions import apply_known_legal_action


MODEL_PATH = "data/datasets/imitation_v2/ranking_model_v2.pt"


def test_safe_pawn_count_dominates_all_active_pawns() -> None:
    engine = make_engine()
    evaluator = StrategicEvaluator()
    safe_state = place_safe(blank_state(engine), PawnRef(PlayerId.A1, 0), 0)
    active_state = blank_state(engine)
    for owner, start in ((PlayerId.A1, 4), (PlayerId.A2, 36)):
        for number in range(4):
            active_state = place_track(active_state, PawnRef(owner, number), start + number * 3)

    assert evaluator.score(safe_state, Team.A).lexicographic_key > evaluator.score(active_state, Team.A).lexicographic_key
    assert evaluator.score(safe_state, Team.A).scalar > evaluator.score(active_state, Team.A).scalar


def test_active_pawn_dominates_one_step_of_safe_depth() -> None:
    engine = make_engine()
    evaluator = StrategicEvaluator()
    with_active = place_safe(blank_state(engine), PawnRef(PlayerId.A1, 0), 0)
    with_active = place_track(with_active, PawnRef(PlayerId.A1, 1), 12)
    deeper_safe = place_safe(blank_state(engine), PawnRef(PlayerId.A1, 0), 1)

    assert evaluator.score(with_active, Team.A).lexicographic_key > evaluator.score(deeper_safe, Team.A).lexicographic_key
    assert evaluator.score(with_active, Team.A).scalar > evaluator.score(deeper_safe, Team.A).scalar


def test_evaluator_potential_is_antisymmetric() -> None:
    engine = make_engine()
    state = place_track(blank_state(engine), PawnRef(PlayerId.A1, 0), 20)
    state = place_safe(state, PawnRef(PlayerId.B1, 0), 2)
    evaluator = StrategicEvaluator()
    assert abs(evaluator.potential(state, Team.A) + evaluator.potential(state, Team.B)) < 1e-12


def test_ace_entry_beats_safe_depth_in_immediate_evaluation() -> None:
    engine = make_engine()
    ace = rank_card_id(engine, Rank.ACE)
    state = with_player_hand(blank_state(engine), PlayerId.A1, (ace,))
    state = place_safe(state, PawnRef(PlayerId.A1, 1), 0)
    evaluated, _, _ = evaluate_legal_actions(
        engine,
        state,
        Team.A,
        StrategicEvaluator(),
    )

    best = max(evaluated, key=lambda candidate: candidate.sort_key)
    assert isinstance(best.action, PlayEnterAction)


def test_allied_capture_is_suppressed_when_an_alternative_exists() -> None:
    engine = make_engine()
    seven = rank_card_id(engine, Rank.SEVEN)
    ace = rank_card_id(engine, Rank.ACE)
    state = with_player_hand(blank_state(engine), PlayerId.A1, (seven, ace))
    state = place_track(state, PawnRef(PlayerId.A1, 0), 10)
    state = place_track(state, PawnRef(PlayerId.A2, 0), 12)
    admitted = admit_policy_actions(engine, state, engine.legal_actions(state), Team.A)

    assert admitted
    for action in admitted:
        next_state = apply_known_legal_action(state, action, engine.cards_by_id)
        assert next_state is not None
        assert allied_pawns_sent_to_base(state, next_state, Team.A) == 0


def test_lexicographic_rollout_utilities_preserve_ties() -> None:
    low = StrategicScore(BoardComponents(0, 0, 0, 0, 0, 0.0))
    high = StrategicScore(BoardComponents(0, 1, -8, -32, -8, -8.0))
    utilities = _lexicographic_utilities([low, high, low])
    assert utilities == (0.0, 1.0, 0.0)


def test_end_of_round_seven_exposure_uses_board_geometry() -> None:
    engine = make_engine()
    state = blank_state(engine)
    state = place_track(state, PawnRef(PlayerId.B1, 0), 10)
    state = place_track(state, PawnRef(PlayerId.A1, 0), 15)

    estimator = BeliefMetricEstimator(engine)
    assert estimator.geometric_seven_exposure(state, Team.A) > 0.0
    assert estimator.estimate(state, Team.A).seven_safety < 0.0


def test_teacher_shards_round_trip(tmp_path) -> None:
    config = TeacherDatasetConfig(
        initial_model_path=MODEL_PATH,
        output_dir=str(tmp_path),
        target_states=1,
        shard_size=1,
        search=SearchConfig(initial_determinizations=1, maximum_determinizations=1),
    )
    writer = TeacherShardWriter(config)
    writer.append(
        TeacherSample(
            candidate_features=[[0.0] * 270, [1.0] * 270],
            target_probabilities=[0.25, 0.75],
            search_scores=[0.0, 1.0],
            metadata={"source": "natural"},
        )
    )
    samples = list(iter_teacher_samples(tmp_path))
    assert len(samples) == 1
    assert tuple(samples[0]["candidate_features"].shape) == (2, 270)
    assert math.isclose(float(samples[0]["target_probabilities"].sum()), 1.0)


def test_curated_scenarios_are_playable_decisions() -> None:
    for scenario_index in range(10):
        engine = make_engine(seed=100 + scenario_index)
        scenario = build_target_scenario(engine, seed=1, scenario_index=scenario_index)
        assert len(engine.legal_actions(scenario.state)) >= 2


def test_small_belief_search_prefers_ace_entry() -> None:
    engine = make_engine()
    ace = rank_card_id(engine, Rank.ACE)
    state = with_player_hand(blank_state(engine), PlayerId.A1, (ace,))
    state = place_safe(state, PawnRef(PlayerId.A1, 1), 0)
    search = StrategicBeliefSearch(
        initial_model_path=MODEL_PATH,
        config=SearchConfig(
            frontier_size=6,
            initial_determinizations=1,
            maximum_determinizations=1,
        ),
        seed=1,
        device="cpu",
    )
    result = search.search(engine, state)

    assert isinstance(result.candidates[result.best_index].action, PlayEnterAction)
    assert abs(sum(result.probabilities) - 1.0) < 1e-12
