from __future__ import annotations

from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.board import entry_index
from brandi_dog.engine.state import (
    PawnRef,
    PlayerId,
    Team,
    set_pawn_position,
    set_pawn_safe_entry_ready,
    track_position,
)

from .logging import wilson_interval
from .reward import WinRateReward
from .value_encoding import CentralValueEncoder


def test_central_value_encoder_dimension_is_stable() -> None:
    engine = GameEngine(seed=1)
    state = engine.reset()
    encoder = CentralValueEncoder()
    assert encoder.feature_dim(engine, state) == 306


def test_team_potential_is_antisymmetric() -> None:
    engine = GameEngine(seed=2)
    state = engine.reset()
    reward = WinRateReward(gamma=0.997, shaping_scale=0.15, win_reward=1.0, loss_reward=-1.0, capped_reward=0.0)
    assert abs(reward.potential(state, Team.A) + reward.potential(state, Team.B)) < 1e-12


def test_completed_lap_increases_potential_at_same_track_index() -> None:
    engine = GameEngine(seed=3)
    state = engine.reset()
    pawn = PawnRef(PlayerId.A1, 0)
    at_entry = set_pawn_position(state, pawn, track_position(entry_index(PlayerId.A1)))
    ready = set_pawn_safe_entry_ready(at_entry, pawn, True)
    reward = WinRateReward(gamma=0.997, shaping_scale=0.15, win_reward=1.0, loss_reward=-1.0, capped_reward=0.0)
    assert reward.potential(ready, Team.A) > reward.potential(at_entry, Team.A)


def test_wilson_interval_contains_observed_rate() -> None:
    low, high = wilson_interval(650, 1_000)
    assert low < 0.65 < high
    assert 0.61 < low < 0.64
    assert 0.67 < high < 0.69
