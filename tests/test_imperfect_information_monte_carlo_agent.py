from __future__ import annotations

from dataclasses import replace

import pytest

from brandi_dog.agents import monte_carlo_imperfect
from brandi_dog.agents.monte_carlo_imperfect import ImperfectInformationMonteCarloAgent
from brandi_dog.engine.actions import PlayEnterAction, SwapCardAction
from brandi_dog.engine.cards import Rank
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import PlayerId, RoundStage, SWAP_SELECTION_ORDER, active_swap_player

from .helpers import blank_state, rank_card_id, with_player_hand


def test_swap_phase_never_runs_hidden_hand_determinization(monkeypatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Monte Carlo rollouts must not evaluate unresolved team swaps")

    monkeypatch.setattr(monte_carlo_imperfect, "_determinize_hidden_hands", fail_if_called)

    engine = GameEngine(seed=40_000_001)
    state = engine.reset()
    for offset, expected_player in enumerate(SWAP_SELECTION_ORDER):
        assert active_swap_player(state) == expected_player
        agent = ImperfectInformationMonteCarloAgent(seed=100 + offset)
        legal = engine.legal_actions(state)

        action = agent.select_action(engine, state)

        assert action in legal
        assert isinstance(action, SwapCardAction)
        assert action.player == expected_player
        state = engine.step(state, action)

    assert state.round_stage == RoundStage.PLAY_LOOP


def test_play_phase_still_uses_monte_carlo_action_selection() -> None:
    engine = GameEngine(seed=1)
    ace = rank_card_id(engine, Rank.ACE)
    state = blank_state(engine)
    state = with_player_hand(state, PlayerId.A1, (ace,))
    agent = ImperfectInformationMonteCarloAgent(
        seed=5,
        top_k=2,
        rollouts_per_action=2,
        rollout_policy="advanced_heuristic",
    )

    action = agent.select_action(engine, state)

    assert action in engine.legal_actions(state)
    assert isinstance(action, PlayEnterAction)


def test_second_seat_swap_does_not_depend_on_pending_teammate_card() -> None:
    engine = GameEngine(seed=1)
    ace = rank_card_id(engine, Rank.ACE)
    joker = rank_card_id(engine, Rank.JOKER)
    two = rank_card_id(engine, Rank.TWO)
    king = rank_card_id(engine, Rank.KING)
    state = blank_state(engine, stage=RoundStage.TEAM_SWAPS)
    state = with_player_hand(state, PlayerId.A1, (ace, joker))
    state = with_player_hand(state, PlayerId.A2, (two, king))
    agent = ImperfectInformationMonteCarloAgent(seed=5)

    with_ace_pending = replace(
        state,
        swap_cursor=1,
        swap_selections=(ace, None, None, None),
    )
    with_joker_pending = replace(
        state,
        swap_cursor=1,
        swap_selections=(joker, None, None, None),
    )

    ace_action = agent.select_action(engine, with_ace_pending)
    joker_action = agent.select_action(engine, with_joker_pending)

    assert ace_action.card_id == two
    assert joker_action.card_id == two


def test_swap_policy_is_explicit_and_validated() -> None:
    advanced = ImperfectInformationMonteCarloAgent(seed=1)
    heuristic = ImperfectInformationMonteCarloAgent(seed=1, swap_policy="heuristic")

    assert advanced.swap_policy == "advanced_heuristic"
    assert heuristic.swap_policy == "heuristic"
    with pytest.raises(ValueError, match="swap_policy"):
        ImperfectInformationMonteCarloAgent(seed=1, swap_policy="unknown")
