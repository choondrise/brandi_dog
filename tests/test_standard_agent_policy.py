from __future__ import annotations

from dataclasses import replace

from brandi_dog.agents.advanced_heuristic_agent import AdvancedHeuristicAgent
from brandi_dog.agents.deep_learning_agent import DeepLearningAgent
from brandi_dog.agents.heuristic_agent import HeuristicAgent
from brandi_dog.agents.monte_carlo_imperfect import ImperfectInformationMonteCarloAgent
from brandi_dog.agents.standard_policy import (
    STYLE_WEIGHTS,
    deterministic_action_key,
    heuristic_state_value,
)
from brandi_dog.agents.supervised_learning.encoders import PartialInfoPerspectiveEncoderV2
from brandi_dog.agents.supervised_learning.serializers import serialize_card_map, serialize_state
from brandi_dog.engine.board import entry_index
from brandi_dog.engine.actions import PlaySevenSplitAction
from brandi_dog.engine.cards import Rank
from brandi_dog.engine.state import (
    PawnRef,
    PlayerId,
    RoundStage,
    Team,
    set_pawn_safe_entry_ready,
)

from .helpers import blank_state, make_engine, place_safe, place_track, rank_card_id, with_player_hand


def test_shared_swap_policy_uses_board_state_for_all_agent_adapters() -> None:
    engine = make_engine()
    two = rank_card_id(engine, Rank.TWO)
    queen = rank_card_id(engine, Rank.QUEEN)
    seven = rank_card_id(engine, Rank.SEVEN)
    state = blank_state(engine, stage=RoundStage.TEAM_SWAPS)
    state = with_player_hand(state, PlayerId.A1, (two, queen, seven))

    agents = (
        HeuristicAgent(seed=1),
        AdvancedHeuristicAgent(seed=1),
        ImperfectInformationMonteCarloAgent(seed=1),
    )
    without_active_pawn = [agent.select_action(engine, state).card_id for agent in agents]

    state = place_track(state, PawnRef(PlayerId.A1, 0), 3)
    with_active_pawn = [agent.select_action(engine, state).card_id for agent in agents]

    assert without_active_pawn == [seven, seven, seven]
    assert with_active_pawn == [two, two, two]


def test_ppo_non_play_adapter_uses_the_shared_swap_policy() -> None:
    engine = make_engine()
    two = rank_card_id(engine, Rank.TWO)
    seven = rank_card_id(engine, Rank.SEVEN)
    state = blank_state(engine, stage=RoundStage.TEAM_SWAPS)
    state = with_player_hand(state, PlayerId.A1, (two, seven))

    agent = DeepLearningAgent.__new__(DeepLearningAgent)
    agent.fallback_agent = HeuristicAgent(seed=1)

    assert agent.select_action(engine, state).card_id == seven


def test_shared_swap_policy_has_one_entry_card_priority() -> None:
    engine = make_engine()
    ace = rank_card_id(engine, Rank.ACE)
    king = rank_card_id(engine, Rank.KING)
    seven = rank_card_id(engine, Rank.SEVEN)
    state = blank_state(engine, stage=RoundStage.TEAM_SWAPS)
    state = with_player_hand(state, PlayerId.A1, (king, seven, ace))

    choices = [
        agent.select_action(engine, state).card_id
        for agent in (
            HeuristicAgent(seed=2),
            AdvancedHeuristicAgent(seed=2),
            ImperfectInformationMonteCarloAgent(seed=2),
        )
    ]

    assert choices == [ace, ace, ace]


def test_monte_carlo_uses_advanced_heuristic_candidate_reduction_and_order() -> None:
    engine = make_engine()
    seven = rank_card_id(engine, Rank.SEVEN)
    state = blank_state(engine)
    state = with_player_hand(state, PlayerId.A1, (seven,))
    for index, pawn in enumerate(
        (
            PawnRef(PlayerId.A1, 0),
            PawnRef(PlayerId.A1, 1),
            PawnRef(PlayerId.A1, 2),
            PawnRef(PlayerId.A1, 3),
        )
    ):
        state = place_track(state, pawn, 5 + (index * 5))

    advanced = AdvancedHeuristicAgent(seed=3, simplify_seven_pawn_threshold=3)
    monte_carlo = ImperfectInformationMonteCarloAgent(
        seed=3,
        top_k=100,
        rollouts_per_action=1,
        simplify_seven_pawn_threshold=3,
    )
    reduced = advanced.candidate_actions(engine, state)
    expected = tuple(advanced.rank_actions(engine, state, reduced))

    actual = monte_carlo.candidate_actions(engine, state)

    assert actual == expected
    seven_actions = [action for action in actual if isinstance(action, PlaySevenSplitAction)]
    assert seven_actions
    assert all(len(action.moves) == 1 and action.moves[0].steps == 7 for action in seven_actions)


def test_ppo_and_monte_carlo_receive_the_same_reduced_action_set() -> None:
    engine = make_engine()
    seven = rank_card_id(engine, Rank.SEVEN)
    state = blank_state(engine)
    state = with_player_hand(state, PlayerId.A1, (seven,))
    for number in range(4):
        state = place_track(state, PawnRef(PlayerId.A1, number), 5 + (number * 5))

    candidate_agent = AdvancedHeuristicAgent(seed=3, simplify_seven_pawn_threshold=3)
    ppo = DeepLearningAgent.__new__(DeepLearningAgent)
    ppo.candidate_agent = candidate_agent
    monte_carlo = ImperfectInformationMonteCarloAgent(
        seed=3,
        top_k=100,
        rollouts_per_action=1,
        simplify_seven_pawn_threshold=3,
    )

    ppo_actions = ppo._candidate_actions(engine, state)
    monte_carlo_actions = monte_carlo.candidate_actions(engine, state)

    assert set(ppo_actions) == set(monte_carlo_actions)


def test_advanced_heuristic_and_rollout_leaf_share_state_value() -> None:
    engine = make_engine()
    state = blank_state(engine)
    state = place_track(state, PawnRef(PlayerId.A1, 0), 20)
    state = place_track(state, PawnRef(PlayerId.B1, 0), 40)
    agent = AdvancedHeuristicAgent(seed=4)

    assert agent.state_value(state, Team.A) == heuristic_state_value(
        state,
        Team.A,
        STYLE_WEIGHTS["balanced"],
    )


def test_shared_state_value_is_antisymmetric_and_prioritizes_safe_positions() -> None:
    engine = make_engine()
    pawn = PawnRef(PlayerId.A1, 0)
    track_state = blank_state(engine)
    track_state = place_track(track_state, pawn, (entry_index(PlayerId.A1) - 1) % 64)
    track_state = set_pawn_safe_entry_ready(track_state, pawn, True)
    safe_state = place_safe(track_state, pawn, 0)

    assert heuristic_state_value(track_state, Team.A) == -heuristic_state_value(track_state, Team.B)
    assert heuristic_state_value(safe_state, Team.A) > heuristic_state_value(track_state, Team.A)


def test_root_decisions_do_not_depend_on_hidden_hand_assignment() -> None:
    engine = make_engine()
    ace = rank_card_id(engine, Rank.ACE)
    three = rank_card_id(engine, Rank.THREE)
    four = rank_card_id(engine, Rank.FOUR)
    five = rank_card_id(engine, Rank.FIVE)
    state = blank_state(engine)
    state = with_player_hand(state, PlayerId.A1, (ace,))
    state = with_player_hand(state, PlayerId.B1, (three,))
    state = with_player_hand(state, PlayerId.A2, (four,))
    state = with_player_hand(state, PlayerId.B2, (five,))
    reassigned = replace(
        state,
        hands=(
            state.hands[int(PlayerId.A1)],
            state.hands[int(PlayerId.B2)],
            state.hands[int(PlayerId.B1)],
            state.hands[int(PlayerId.A2)],
        ),
    )

    advanced = AdvancedHeuristicAgent(seed=5)
    monte_carlo = ImperfectInformationMonteCarloAgent(seed=5, top_k=3, rollouts_per_action=1)

    assert advanced.select_action(engine, state) == advanced.select_action(engine, reassigned)
    assert monte_carlo.candidate_actions(engine, state) == monte_carlo.candidate_actions(engine, reassigned)


def test_ppo_observation_does_not_encode_hidden_card_assignments() -> None:
    engine = make_engine()
    state = blank_state(engine)
    cards = (
        rank_card_id(engine, Rank.ACE),
        rank_card_id(engine, Rank.THREE),
        rank_card_id(engine, Rank.FOUR),
        rank_card_id(engine, Rank.FIVE),
    )
    for player, card_id in zip(PlayerId, cards):
        state = with_player_hand(state, player, (card_id,))
    reassigned = replace(
        state,
        hands=(
            state.hands[int(PlayerId.A1)],
            state.hands[int(PlayerId.B2)],
            state.hands[int(PlayerId.B1)],
            state.hands[int(PlayerId.A2)],
        ),
    )
    encoder = PartialInfoPerspectiveEncoderV2()
    cards_by_id = serialize_card_map(engine.cards_by_id)

    original = encoder.encode_state(
        serialize_state(state),
        active_player=int(PlayerId.A1),
        cards_by_id=cards_by_id,
    )
    hidden_reassignment = encoder.encode_state(
        serialize_state(reassigned),
        active_player=int(PlayerId.A1),
        cards_by_id=cards_by_id,
    )

    assert original == hidden_reassignment


def test_deterministic_tie_break_prefers_lower_rank_then_card_id() -> None:
    engine = make_engine()
    two_0 = rank_card_id(engine, Rank.TWO, occurrence=0)
    two_1 = rank_card_id(engine, Rank.TWO, occurrence=1)
    three = rank_card_id(engine, Rank.THREE)
    state = blank_state(engine, stage=RoundStage.TEAM_SWAPS)
    state = with_player_hand(state, PlayerId.A1, (three, two_1, two_0))
    actions = engine.legal_actions(state)

    ordered = sorted(actions, key=lambda action: deterministic_action_key(action, engine.cards_by_id))

    assert [action.card_id for action in ordered] == [two_0, two_1, three]
